package llama

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ServerConfig is everything llama-server's command line is built from:
// the host settings (config.Llama, §12.4) and the active model profile
// (model_profiles, §10).
type ServerConfig struct {
	Bin  string
	Host string // always loopback (config checks it)
	Port int

	ModelPath    string
	Ctx          int
	ThreadsGen   int
	ThreadsBatch int
	KVTypeK      string
	KVTypeV      string
	FlashAttn    bool
	UBatch       int
	SwaFull      bool
	// CtxCheckpoints is --ctx-checkpoints; 0 is §4.1's 2.
	CtxCheckpoints int
	SlotSavePath   string
	SpecType       string // none, ngram-simple, ngram-mod or draft-simple
	// SpecNgramModNMin and -NMax are ngram-mod's draft lengths; 0 keeps the
	// build's default.
	SpecNgramModNMin int
	SpecNgramModNMax int
	DraftPath        string // only with draft-simple
}

// SpecTypes are the --spec-type values §4.1 allows.
var SpecTypes = []string{"none", "ngram-simple", "ngram-mod", "draft-simple"}

// Args returns llama-server's arguments, in §4.1's order.
func (c ServerConfig) Args() ([]string, error) {
	var bad []string
	need := func(ok bool, format string, a ...any) {
		if !ok {
			bad = append(bad, fmt.Sprintf(format, a...))
		}
	}
	need(c.Host != "", "no host")
	need(c.Port > 0 && c.Port < 65536, "port %d", c.Port)
	need(c.ModelPath != "", "no model")
	need(c.Ctx > 0, "ctx %d", c.Ctx)
	need(c.ThreadsGen > 0 && c.ThreadsBatch > 0, "threads %d/%d", c.ThreadsGen, c.ThreadsBatch)
	need(c.KVTypeK != "" && c.KVTypeV != "", "no KV cache types")
	need(c.FlashAttn || c.KVTypeV == "f16", "a quantized V cache (%s) needs flash attention", c.KVTypeV)
	need(c.UBatch > 0, "ubatch %d", c.UBatch)
	need(c.SlotSavePath != "", "no slot save path")
	switch c.SpecType {
	case "none", "ngram-simple":
	case "ngram-mod":
		need(c.SpecNgramModNMin >= 0 && c.SpecNgramModNMax >= c.SpecNgramModNMin,
			"ngram-mod draft lengths %d-%d", c.SpecNgramModNMin, c.SpecNgramModNMax)
	case "draft-simple":
		need(c.DraftPath != "", "draft-simple without a draft model")
	default:
		bad = append(bad, fmt.Sprintf("spec type %q, want one of %v", c.SpecType, SpecTypes))
	}
	need(c.SpecType == "ngram-mod" || c.SpecNgramModNMin == 0 && c.SpecNgramModNMax == 0,
		"ngram-mod draft lengths with spec type %q", c.SpecType)
	need(c.SpecType == "draft-simple" || c.DraftPath == "", "a draft model with spec type %q", c.SpecType)
	if len(bad) > 0 {
		return nil, fmt.Errorf("llama-server settings: %s", strings.Join(bad, "; "))
	}
	fa := "off"
	if c.FlashAttn {
		fa = "on"
	}
	itoa := strconv.Itoa
	args := []string{
		"--host", c.Host, "--port", itoa(c.Port), "-m", c.ModelPath, "-c", itoa(c.Ctx),
		"-t", itoa(c.ThreadsGen), "-tb", itoa(c.ThreadsBatch),
		"--parallel", "1",
		"--load-mode", "none",
		"--cache-type-k", c.KVTypeK, "--cache-type-v", c.KVTypeV, "--flash-attn", fa,
		"-ub", itoa(c.UBatch),
		"--cache-ram", "0",
		"--ctx-checkpoints", itoa(cmp.Or(c.CtxCheckpoints, 2)),
	}
	if c.SwaFull {
		args = append(args, "--swa-full")
	}
	args = append(args, "--slot-save-path", c.SlotSavePath, "--spec-type", c.SpecType)
	if c.SpecNgramModNMin > 0 || c.SpecNgramModNMax > 0 {
		args = append(args, "--spec-ngram-mod-n-min", itoa(c.SpecNgramModNMin), "--spec-ngram-mod-n-max", itoa(c.SpecNgramModNMax))
	}
	if c.DraftPath != "" {
		args = append(args, "--model-draft", c.DraftPath)
	}
	return args, nil
}

// URL is the server's base URL.
func (c ServerConfig) URL() string { return fmt.Sprintf("http://%s:%d", c.Host, c.Port) }

// versionRE finds the commit in `llama-server --version`, which prints
// "version: 1.2.0-dev (build 13400, commit e14727229)" at the pin.
var versionRE = regexp.MustCompile(`commit ([0-9a-f]{7,40})\b`)

// CheckBinary refuses a llama-server that was not built from the pinned
// commit (§4.1): flags and request fields were checked only there.
func CheckBinary(ctx context.Context, bin, pinned string) error {
	out, err := exec.CommandContext(ctx, bin, "--version").CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s --version: %v: %s", bin, err, strings.TrimSpace(string(out)))
	}
	m := versionRE.FindSubmatch(out)
	if m == nil {
		return fmt.Errorf("%s --version names no commit: %q", bin, strings.TrimSpace(string(out)))
	}
	if !strings.HasPrefix(pinned, string(m[1])) {
		return fmt.Errorf("%s is built from commit %s, not the pinned %s; moving the pin means repeating Layer 0", bin, m[1], pinned)
	}
	return nil
}

// SupervisorEvent is something the supervisor did.
type SupervisorEvent struct {
	Kind  string // "started", "ready", "crashed", "restarting", "paused", "stopped"
	At    time.Time
	PID   int
	Err   error         // crashed: why
	Delay time.Duration // restarting: the wait before the next start
}

// Supervisor runs llama-server in its cgroup, waits for it to load,
// restarts it with growing delays when it dies, and pauses the queue at
// the third crash within CrashWindow (§8.4).
type Supervisor struct {
	Config       ServerConfig
	PinnedCommit string
	// Cgroup is the llama/ cgroup directory (§9.3); "" starts the server in
	// the caller's own cgroup.
	Cgroup string
	Log    io.Writer // llama-server's output; nil discards it
	// Pause is called once when the crashes in CrashWindow reach CrashLimit,
	// with a description; it sets queue_pause:llama_crash.
	Pause  func(ctx context.Context, detail string) error
	Events func(SupervisorEvent) // optional

	LoadTimeout time.Duration // default 10 min: loading 13 GB from NVMe
	StopTimeout time.Duration // SIGTERM to SIGKILL; default 30 s
	MinBackoff  time.Duration // default 2 s
	MaxBackoff  time.Duration // default 2 min
	CrashWindow time.Duration // default 10 min
	CrashLimit  int           // default 3

	mu      sync.Mutex
	ready   chan struct{} // closed while a healthy server runs
	pid     int
	crashes []time.Time
	paused  bool
}

func (s *Supervisor) defaults() {
	set := func(d *time.Duration, v time.Duration) {
		if *d == 0 {
			*d = v
		}
	}
	set(&s.LoadTimeout, 10*time.Minute)
	set(&s.StopTimeout, 30*time.Second)
	set(&s.MinBackoff, 2*time.Second)
	set(&s.MaxBackoff, 2*time.Minute)
	set(&s.CrashWindow, 10*time.Minute)
	if s.CrashLimit == 0 {
		s.CrashLimit = 3
	}
	if s.Log == nil {
		s.Log = io.Discard
	}
}

func (s *Supervisor) emit(e SupervisorEvent) {
	e.At = time.Now()
	if s.Events != nil {
		s.Events(e)
	}
}

// readyCh returns the channel closed while a healthy server runs.
func (s *Supervisor) readyCh() chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ready == nil {
		s.ready = make(chan struct{})
	}
	return s.ready
}

// WaitReady blocks until a server is loaded and healthy.
func (s *Supervisor) WaitReady(ctx context.Context) error {
	select {
	case <-s.readyCh():
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// PID is the running server's process ID, or 0.
func (s *Supervisor) PID() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.pid
}

// ErrNotPinned wraps CheckBinary's refusal.
var ErrNotPinned = errors.New("llama-server is not the pinned build")

// Run supervises until ctx ends, then stops the server and returns
// ctx.Err(). It returns early only if the binary is not the pinned build
// or the settings are invalid. Run it in its own goroutine: a model load
// takes minutes and must not hold up the scheduler.
func (s *Supervisor) Run(ctx context.Context) error {
	s.defaults()
	args, err := s.Config.Args()
	if err != nil {
		return err
	}
	if err := CheckBinary(ctx, s.Config.Bin, s.PinnedCommit); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("%w: %v", ErrNotPinned, err)
	}
	client := NewClient(s.Config.URL(), nil)
	for {
		err := s.runOnce(ctx, args, client)
		if ctx.Err() != nil {
			s.emit(SupervisorEvent{Kind: "stopped"})
			return ctx.Err()
		}
		delay := s.crashed(ctx, err)
		s.emit(SupervisorEvent{Kind: "restarting", Delay: delay})
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			s.emit(SupervisorEvent{Kind: "stopped"})
			return ctx.Err()
		}
	}
}

// crashed records a crash, pauses the queue at the limit, and returns the
// delay before the next start: MinBackoff doubled for each other crash in
// the window, at most MaxBackoff.
func (s *Supervisor) crashed(ctx context.Context, err error) time.Duration {
	now := time.Now()
	s.mu.Lock()
	recent := s.crashes[:0]
	for _, t := range s.crashes {
		if now.Sub(t) < s.CrashWindow {
			recent = append(recent, t)
		}
	}
	s.crashes = append(recent, now)
	n := len(s.crashes)
	if n < s.CrashLimit {
		s.paused = false
	}
	pause := n >= s.CrashLimit && !s.paused
	if pause {
		s.paused = true
	}
	s.mu.Unlock()
	s.emit(SupervisorEvent{Kind: "crashed", Err: err})
	if pause && s.Pause != nil {
		detail := fmt.Sprintf("llama-server crashed %d times in %s; last: %v", n, s.CrashWindow, err)
		if perr := s.Pause(ctx, detail); perr != nil {
			s.emit(SupervisorEvent{Kind: "crashed", Err: fmt.Errorf("pausing the queue: %w", perr)})
		} else {
			s.emit(SupervisorEvent{Kind: "paused", Err: err})
		}
	}
	delay := s.MinBackoff
	for i := 1; i < n && delay < s.MaxBackoff; i++ {
		delay *= 2
	}
	return min(delay, s.MaxBackoff)
}

// runOnce starts one server, waits for it to load, and returns when it
// exits (an error, since it should not) or ctx ends (after stopping it).
func (s *Supervisor) runOnce(ctx context.Context, args []string, client *Client) error {
	cmd := exec.Command(s.Config.Bin, args...)
	cmd.Stdout, cmd.Stderr = s.Log, s.Log
	// If lightraild dies without stopping it, the kernel kills it.
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	if s.Cgroup != "" {
		fd, err := syscall.Open(s.Cgroup, syscall.O_RDONLY|syscall.O_DIRECTORY|syscall.O_CLOEXEC, 0)
		if err != nil {
			return fmt.Errorf("opening the llama cgroup: %w", err)
		}
		defer syscall.Close(fd)
		cmd.SysProcAttr.UseCgroupFD, cmd.SysProcAttr.CgroupFD = true, fd
	}
	fmt.Fprintf(s.Log, "lightraild: starting %s %s\n", s.Config.Bin, strings.Join(args, " "))
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("starting llama-server: %w", err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	s.mu.Lock()
	s.pid = cmd.Process.Pid
	s.mu.Unlock()
	s.emit(SupervisorEvent{Kind: "started", PID: cmd.Process.Pid})
	defer func() {
		s.mu.Lock()
		s.pid = 0
		if s.ready != nil {
			select {
			case <-s.ready:
				s.ready = nil // closed: the next server gets a fresh one
			default:
			}
		}
		s.mu.Unlock()
	}()

	stop := func() {
		_ = cmd.Process.Signal(syscall.SIGTERM)
		select {
		case <-done:
		case <-time.After(s.StopTimeout):
			_ = cmd.Process.Kill()
			<-done
		}
	}

	// Wait for the model to load.
	deadline := time.Now().Add(s.LoadTimeout)
	tick := time.NewTicker(250 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case err := <-done:
			return fmt.Errorf("llama-server exited while loading: %v", exitError(err))
		case <-ctx.Done():
			stop()
			return ctx.Err()
		case <-tick.C:
		}
		hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		err := client.Health(hctx)
		cancel()
		if err == nil {
			break
		}
		if time.Now().After(deadline) {
			stop()
			return fmt.Errorf("llama-server not healthy after %s: %v", s.LoadTimeout, err)
		}
	}
	close(s.readyCh())
	s.emit(SupervisorEvent{Kind: "ready", PID: cmd.Process.Pid})

	select {
	case err := <-done:
		return fmt.Errorf("llama-server exited: %v", exitError(err))
	case <-ctx.Done():
		stop()
		return ctx.Err()
	}
}

func exitError(err error) error {
	if err == nil {
		return errors.New("exit status 0")
	}
	return err
}
