package tuner

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
	"github.com/coltonBelfils/lightrail/internal/sandbox"
)

// Timings of the real probe. Variables, so host tests can shorten them.
var (
	ProbeLoadTimeout = 10 * time.Minute
	ProbeFillTimeout = 3 * time.Hour // 24,576 tokens at a few tok/s
	ProbeHold        = 60 * time.Second
	ProbeInterval    = 250 * time.Millisecond
)

// HelperEnv makes a binary act as the probe's memory-touching helper: a
// program that calls RunHelperIfAsked first thing in main (or TestMain)
// touches that many MiB, prints one line and holds the memory until its
// standard input closes.
const HelperEnv = "LIGHTRAIL_MEMHOLD_MIB"

// RunHelperIfAsked runs the helper and exits when HelperEnv is set, and
// returns otherwise.
func RunHelperIfAsked() {
	v := os.Getenv(HelperEnv)
	if v == "" {
		return
	}
	mib, err := strconv.Atoi(v)
	if err != nil || mib < 1 {
		fmt.Fprintf(os.Stderr, "%s=%q\n", HelperEnv, v)
		os.Exit(2)
	}
	if err := holdMemory(mib, os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "memory helper:", err)
		os.Exit(1)
	}
	os.Exit(0)
}

// holdMemory touches anonymous memory until its cgroup is within 4 MiB of
// limitMiB (the process itself takes a few), reports, and holds it. It
// raises its own OOM score as a sandboxed command does (§9.3).
func holdMemory(limitMiB int, stdin io.Reader, stdout io.Writer) error {
	_ = os.WriteFile("/proc/self/oom_score_adj", []byte("800"), 0)
	cg, err := sandbox.OwnCgroup()
	if err != nil {
		return err
	}
	size := limitMiB << 20
	mem, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return err
	}
	const page = 4096
	touched := 0
	target := int64(limitMiB-4) << 20
	for off := 0; off < size; off += page {
		mem[off] = byte(off>>12) | 1
		touched += page
		if touched%(1<<20) == 0 {
			if cur, err := readInt(filepath.Join(cg, "memory.current")); err == nil && cur >= target {
				break
			}
		}
	}
	cur, _ := readInt(filepath.Join(cg, "memory.current"))
	fmt.Fprintf(stdout, "holding %d MiB touched, cgroup %d MiB\n", touched>>20, cur>>20)
	_, _ = io.Copy(io.Discard, stdin)
	sum := 0 // read it all once more, so it is in use, not merely mapped
	for off := 0; off < touched; off += page {
		sum += int(mem[off])
	}
	_ = sum
	return nil
}

func readInt(path string) (int64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	return strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
}

func readKeyed(path string) map[string]int64 {
	m := map[string]int64{}
	b, err := os.ReadFile(path)
	if err != nil {
		return m
	}
	for _, line := range strings.Split(string(b), "\n") {
		k, v, ok := strings.Cut(line, " ")
		if ok {
			m[k], _ = strconv.ParseInt(strings.TrimSpace(v), 10, 64)
		}
	}
	return m
}

func delta(after, before map[string]int64) map[string]int64 {
	d := map[string]int64{}
	for k, v := range after {
		d[k] = v - before[k]
	}
	return d
}

func procMiB(pid int) (rss, hwm float64) {
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return 0, 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		for key, dst := range map[string]*float64{"VmRSS:": &rss, "VmHWM:": &hwm} {
			if v, ok := strings.CutPrefix(line, key); ok {
				kb, _ := strconv.ParseFloat(strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(v), "kB")), 64)
				*dst = kb / 1024
			}
		}
	}
	return rss, hwm
}

// tail keeps the last bytes written to it, for llama-server's output.
type tail struct {
	mu  sync.Mutex
	buf []byte
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.buf = append(t.buf, p...)
	if len(t.buf) > 8192 {
		t.buf = t.buf[len(t.buf)-8192:]
	}
	return len(p), nil
}

func (t *tail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	lines := strings.Split(strings.TrimSpace(string(t.buf)), "\n")
	return strings.Join(lines[max(0, len(lines)-5):], " | ")
}

// fillerText is code-like text with no repeats, so no cache or n-gram
// shortcut can make the fill cheaper than a real one.
func fillerText(from, n int) string {
	var b strings.Builder
	for i := from; i < from+n; i++ {
		fmt.Fprintf(&b, "func handler%d(w http.ResponseWriter, r *http.Request) {\n\tid := r.URL.Query().Get(\"id%d\")\n"+
			"\tif id == \"\" {\n\t\thttp.Error(w, \"missing id for route %d\", http.StatusBadRequest)\n\t\treturn\n\t}\n"+
			"\tfmt.Fprintf(w, \"%%s:%d:%%d\\n\", id, len(id)*%d)\n}\n\n", i, i, i, i, (i*7919)%10007)
	}
	return b.String()
}

// fillTokens returns exactly n tokens of filler.
func fillTokens(ctx context.Context, c *llama.Client, n int) ([]int, error) {
	var toks []int
	for i := 0; len(toks) < n; i += 40 {
		t, err := c.TokenizeTrusted(ctx, fillerText(i, 40))
		if err != nil {
			return nil, err
		}
		toks = append(toks, t...)
	}
	return toks[:n], nil
}

var probeSeq atomic.Int64

// measure is the real probe: llama-server in llama/, a full context, then
// the helper in sandbox/ while samples are taken.
func (p *Prober) measure(ctx context.Context, cfg llama.ServerConfig) Measurement {
	tree, err := sandbox.Setup()
	if err != nil {
		return Measurement{Err: fmt.Errorf("cgroup tree: %w", err), ErrMetric: "load"}
	}
	args, err := cfg.Args()
	if err != nil {
		return Measurement{Err: err, ErrMetric: "load"}
	}
	llamaEvents0 := readKeyed(filepath.Join(tree.Llama.Path, "memory.events"))
	unitEvents0 := readKeyed(filepath.Join(tree.Unit, "memory.events"))
	var m Measurement

	out := &tail{}
	cmd := exec.Command(cfg.Bin, args...)
	cmd.Stdout, cmd.Stderr = out, out
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	if err := tree.Llama.Start(cmd); err != nil {
		return Measurement{Err: fmt.Errorf("starting llama-server: %w", err), ErrMetric: "load"}
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	defer func() {
		_ = cmd.Process.Signal(syscall.SIGTERM)
		select {
		case <-exited:
		case <-time.After(30 * time.Second):
			_ = tree.Llama.Kill()
			<-exited
		}
	}()
	client := llama.NewClient(cfg.URL(), nil)

	// Load.
	deadline := time.Now().Add(ProbeLoadTimeout)
	for {
		select {
		case err := <-exited:
			exited <- err
			return Measurement{Err: fmt.Errorf("llama-server exited while loading (%v): %s", err, out), ErrMetric: "load"}
		case <-ctx.Done():
			return Measurement{Err: ctx.Err(), ErrMetric: "load"}
		case <-time.After(250 * time.Millisecond):
		}
		hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		err := client.Health(hctx)
		cancel()
		if err == nil {
			break
		}
		if time.Now().After(deadline) {
			return Measurement{Err: fmt.Errorf("not healthy after %s: %v", ProbeLoadTimeout, err), ErrMetric: "load"}
		}
	}

	// Fill, leaving room for the reply and the generation during the hold.
	const reply, holdGen = 16, 32
	fctx, cancel := context.WithTimeout(ctx, ProbeFillTimeout)
	defer cancel()
	toks, err := fillTokens(fctx, client, cfg.Ctx-reply-holdGen-64)
	if err != nil {
		return Measurement{Err: fmt.Errorf("tokenizing the filler: %w", err), ErrMetric: "fill"}
	}
	p.logf("filling %d tokens", len(toks))
	res, err := client.Complete(fctx, llama.Request{Prompt: toks, NPredict: reply}, nil)
	if err != nil {
		return Measurement{Err: fmt.Errorf("filling the context: %v (%s)", err, out), ErrMetric: "fill"}
	}
	m.FilledTokens, m.PromptTPS = len(toks)+len(res.Tokens), res.Timings.PromptPerSecond
	p.logf("filled %d tokens at %.1f tok/s prefill", m.FilledTokens, m.PromptTPS)

	time.Sleep(5 * time.Second) // let the context settle
	stat := readKeyed(filepath.Join(tree.Llama.Path, "memory.stat"))
	m.Full.AnonMiB, m.Full.FileMiB = float64(stat["anon"])/mib, float64(stat["file"])/mib
	m.Full.RSSMiB, m.Full.HWMMiB = procMiB(cmd.Process.Pid)

	// The helper.
	id := fmt.Sprintf("fitprobe-%d-%d", os.Getpid(), probeSeq.Add(1))
	cg, err := tree.NewSandbox(id, sandbox.Limits{MemMiB: int(p.Limits.SandboxMemMiB), PidsMax: 256})
	if err != nil {
		m.Err, m.ErrMetric = fmt.Errorf("sandbox cgroup: %w", err), "helper"
		return m
	}
	defer cg.Remove()
	self, err := os.Executable()
	if err != nil {
		m.Err, m.ErrMetric = err, "helper"
		return m
	}
	h := exec.Command(self)
	h.Env = []string{"PATH=/usr/bin:/bin", "GOMAXPROCS=2", HelperEnv + "=" + strconv.Itoa(int(p.Limits.SandboxMemMiB))}
	var herr bytes.Buffer
	h.Stderr = &herr
	stdin, _ := h.StdinPipe()
	stdout, _ := h.StdoutPipe()
	if err := cg.Start(h); err != nil {
		m.Err, m.ErrMetric = fmt.Errorf("starting the helper: %w", err), "helper"
		return m
	}
	hdone := make(chan error, 1)
	lines := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(stdout)
		if sc.Scan() {
			lines <- sc.Text()
		}
		io.Copy(io.Discard, stdout)
	}()
	go func() { hdone <- h.Wait() }()
	finishHelper := func() {
		stdin.Close()
		select {
		case <-hdone:
		case <-time.After(10 * time.Second):
			_ = cg.Kill()
			<-hdone
		}
		m.HelperPeakMiB, _ = cg.PeakMiB()
		ev, _ := cg.MemoryEvents()
		m.HelperOOMKills = ev["oom_kill"]
	}
	select {
	case line := <-lines:
		p.logf("helper: %s", line)
	case err := <-hdone:
		hdone <- err
		finishHelper()
		m.Err, m.ErrMetric = fmt.Errorf("the helper exited before holding its memory (%v, oom_kill %d): %s",
			err, m.HelperOOMKills, strings.TrimSpace(herr.String())), "helper"
		return m
	case <-time.After(2 * time.Minute):
		finishHelper()
		m.Err, m.ErrMetric = errors.New("the helper did not report within 2 minutes"), "helper"
		return m
	}

	// Hold: one generation at full context runs meanwhile, as a turn would.
	gen := make(chan error, 1)
	go func() {
		more, err := client.TokenizeTrusted(ctx, "\n// Summarize what the handlers above have in common.\n")
		if err != nil {
			gen <- err
			return
		}
		prompt := append(append(append([]int{}, toks...), res.Tokens...), more...)
		_, err = client.Complete(ctx, llama.Request{Prompt: prompt, NPredict: holdGen}, nil)
		gen <- err
	}()
	probe := llama.MemProbe{Proc: "/proc", Unit: tree.Unit, Llama: tree.Llama.Path}
	end := time.Now().Add(ProbeHold)
	for time.Now().Before(end) {
		s, err := probe.Read(time.Now())
		if err == nil {
			swap, _ := readInt(filepath.Join(tree.Llama.Path, "memory.swap.current"))
			m.Samples = append(m.Samples, ProbeSample{MemSample: s, LlamaSwapBytes: swap})
		}
		select {
		case <-ctx.Done():
			finishHelper()
			m.Err, m.ErrMetric = ctx.Err(), "helper"
			return m
		case <-time.After(ProbeInterval):
		}
	}
	if err := <-gen; err != nil {
		p.logf("generation during the hold failed: %v", err)
	}
	finishHelper()
	m.LlamaEvents = delta(readKeyed(filepath.Join(tree.Llama.Path, "memory.events")), llamaEvents0)
	m.UnitEvents = delta(readKeyed(filepath.Join(tree.Unit, "memory.events")), unitEvents0)
	return m
}

func timeSeconds(n int) time.Duration { return time.Duration(n) * time.Second }
