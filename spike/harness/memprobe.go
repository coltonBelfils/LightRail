package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// Memory mode (-memprobe): Question 4 (§13 item 0.4, §4.2, §9.3, §9.4).
// What is peak memory with a full context and a 768 MiB sandbox command,
// and does MemAvailable stay above 300 MiB?
//
// It must run as the main process of a unit laid out like §12.2's
// lightraild.service: in lightrail.slice, with Delegate=cpu memory pids,
// DelegateSubgroup=daemon and MemorySwapMax=0. It builds §9.3's tree under
// the unit's cgroup:
//
//	daemon/              this process
//	llama/               llama-server, memory.swap.max 0, memory.low
//	sandbox/<id>/        the helper: memory.max 768M, memory.swap.max 0,
//	                     memory.oom.group 1, pids.max 256, oom_score_adj 800
//
// Phases, sampled every 250 ms into <stem>.mem.jsonl:
//
//	loaded       the model loaded, nothing in the context
//	fill         -context parts appended until the context is nearly full
//	full         idle at full context: compare with §4.2's 1,172 MiB
//	helper       the helper fills its 768 MiB cgroup and holds it: compare
//	             with §4.2's 404 MiB; one generation runs meanwhile
//	save         POST /slots/0?action=save at full context (§8.3)
//	helper-save  the same save while the helper holds 768 MiB
//
// See spike/q4_memory.md.

// MemSample is one line of the .mem.jsonl log. MiB unless named otherwise.
type MemSample struct {
	T     float64 `json:"t"` // seconds since the probe started
	Phase string  `json:"phase"`

	MemAvailable int `json:"mem_available"`
	Dirty        int `json:"dirty"`
	Writeback    int `json:"writeback"`
	SwapUsed     int `json:"swap_used"` // host-wide; system.slice may page

	Unit        float64 `json:"unit"`         // the unit's memory.current
	UnitSwap    float64 `json:"unit_swap"`    // the unit's memory.swap.current
	Llama       float64 `json:"llama"`        // llama/ memory.current
	LlamaAnon   float64 `json:"llama_anon"`   // llama/ memory.stat anon
	LlamaFile   float64 `json:"llama_file"`   // llama/ memory.stat file
	LlamaDirty  float64 `json:"llama_dirty"`  // file_dirty + file_writeback
	LlamaMajflt int64   `json:"llama_majflt"` // llama/ memory.stat pgmajfault (count)
	LlamaSwap   float64 `json:"llama_swap"`
	RSS         int     `json:"rss"` // llama-server VmRSS
	HWM         int     `json:"hwm"` // llama-server VmHWM
	Sandbox     float64 `json:"sandbox"`

	PSISome10 float64 `json:"psi_some10"` // /proc/pressure/memory avg10
	PSIFull10 float64 `json:"psi_full10"`
}

// PhaseSummary condenses a phase's samples.
type PhaseSummary struct {
	Phase           string  `json:"phase"`
	Seconds         float64 `json:"seconds"`
	MinMemAvailable int     `json:"min_mem_available"`
	MaxLlama        float64 `json:"max_llama"`
	MaxHWM          int     `json:"max_hwm"`
	MaxSandbox      float64 `json:"max_sandbox"`
	MaxDirty        int     `json:"max_dirty"` // host Dirty + Writeback
	MaxLlamaDirty   float64 `json:"max_llama_dirty"`
	MajfltGrowth    int64   `json:"majflt_growth"`
	MaxUnitSwap     float64 `json:"max_unit_swap"`
	HostSwapGrowth  int     `json:"host_swap_growth"`
	MaxPSISome10    float64 `json:"max_psi_some10"`
	MaxPSIFull10    float64 `json:"max_psi_full10"`
}

// cgroupTree is §9.3's tree under the delegated unit.
type cgroupTree struct {
	unit, llama, sandbox string
}

const cgroupRoot = "/sys/fs/cgroup"

func ownCgroup() (string, error) {
	b, err := os.ReadFile("/proc/self/cgroup")
	if err != nil {
		return "", err
	}
	rel, ok := strings.CutPrefix(strings.TrimSpace(string(b)), "0::")
	if !ok {
		return "", fmt.Errorf("/proc/self/cgroup: not cgroup v2: %q", b)
	}
	return filepath.Join(cgroupRoot, rel), nil
}

func writeFile(path, v string) error {
	if err := os.WriteFile(path, []byte(v), 0); err != nil {
		return fmt.Errorf("write %q to %s: %w", v, path, err)
	}
	return nil
}

// setupCgroups builds llama/ and sandbox/ next to daemon/, which systemd's
// DelegateSubgroup=daemon has already put this process in.
func setupCgroups() (*cgroupTree, error) {
	self, err := ownCgroup()
	if err != nil {
		return nil, err
	}
	if filepath.Base(self) != "daemon" {
		return nil, fmt.Errorf("running in %s: start -memprobe in a unit with Delegate=cpu memory pids and DelegateSubgroup=daemon (see spike/q4_memory.md)", self)
	}
	t := &cgroupTree{unit: filepath.Dir(self)}
	t.llama, t.sandbox = filepath.Join(t.unit, "llama"), filepath.Join(t.unit, "sandbox")
	ctl, err := os.ReadFile(filepath.Join(t.unit, "cgroup.subtree_control"))
	if err != nil {
		return nil, err
	}
	for _, c := range []string{"cpu", "memory", "pids"} {
		if !strings.Contains(" "+string(ctl)+" ", " "+c+" ") {
			if err := writeFile(filepath.Join(t.unit, "cgroup.subtree_control"), "+"+c); err != nil {
				return nil, err
			}
		}
	}
	for _, d := range []string{t.llama, t.sandbox} {
		if err := os.Mkdir(d, 0o755); err != nil && !errors.Is(err, os.ErrExist) {
			return nil, err
		}
	}
	// llama/: no swap, protected up to the largest allowed model (§4.2).
	if err := writeFile(filepath.Join(t.llama, "memory.swap.max"), "0"); err != nil {
		return nil, err
	}
	if err := writeFile(filepath.Join(t.llama, "memory.low"), strconv.Itoa(13845<<20)); err != nil {
		return nil, err
	}
	if err := writeFile(filepath.Join(t.sandbox, "cgroup.subtree_control"), "+cpu +memory +pids"); err != nil {
		return nil, err
	}
	return t, nil
}

// sandboxCgroup makes sandbox/<id> with §9.3's limits.
func (t *cgroupTree) sandboxCgroup(id string, limitMiB int) (string, error) {
	d := filepath.Join(t.sandbox, id)
	if err := os.Mkdir(d, 0o755); err != nil {
		return "", err
	}
	for f, v := range map[string]string{
		"memory.max":       strconv.Itoa(limitMiB << 20),
		"memory.swap.max":  "0",
		"memory.oom.group": "1",
		"pids.max":         "256",
	} {
		if err := writeFile(filepath.Join(d, f), v); err != nil {
			return "", err
		}
	}
	return d, nil
}

// cgroupFile reads a one-number cgroup file in MiB.
func cgroupMiB(path string) float64 {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	n, _ := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
	return float64(n) / (1 << 20)
}

// keyed reads "key value" lines (memory.stat, memory.events).
func keyed(path string) map[string]int64 {
	m := map[string]int64{}
	b, err := os.ReadFile(path)
	if err != nil {
		return m
	}
	for _, line := range strings.Split(string(b), "\n") {
		k, v, ok := strings.Cut(line, " ")
		if ok {
			m[k], _ = strconv.ParseInt(v, 10, 64)
		}
	}
	return m
}

// meminfo reads /proc/meminfo in MiB.
func meminfo() map[string]int {
	m := map[string]int{}
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return m
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		kb, _ := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(v), " kB"))
		m[k] = kb / 1024
	}
	return m
}

// procStatus reads VmRSS and VmHWM of a process in MiB.
func procStatus(pid int) (rss, hwm int) {
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return 0, 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		for key, dst := range map[string]*int{"VmRSS:": &rss, "VmHWM:": &hwm} {
			if v, ok := strings.CutPrefix(line, key); ok {
				kb, _ := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(v), " kB"))
				*dst = kb / 1024
			}
		}
	}
	return rss, hwm
}

// psi reads the avg10 values of /proc/pressure/memory.
func psi() (some, full float64) {
	b, err := os.ReadFile("/proc/pressure/memory")
	if err != nil {
		return -1, -1
	}
	for _, line := range strings.Split(string(b), "\n") {
		f := strings.Fields(line)
		if len(f) < 2 {
			continue
		}
		v, _ := strconv.ParseFloat(strings.TrimPrefix(f[1], "avg10="), 64)
		switch f[0] {
		case "some":
			some = v
		case "full":
			full = v
		}
	}
	return some, full
}

// sampler records MemSamples until stopped.
type sampler struct {
	tree  *cgroupTree
	pid   func() int
	start time.Time
	log   io.Writer

	mu      sync.Mutex
	phase   string
	samples []MemSample
}

func (s *sampler) setPhase(p string) {
	s.mu.Lock()
	s.phase = p
	s.mu.Unlock()
	fmt.Printf("%7.1f s  phase %s\n", time.Since(s.start).Seconds(), p)
}

func (s *sampler) sample() MemSample {
	mi := meminfo()
	st := keyed(filepath.Join(s.tree.llama, "memory.stat"))
	m := MemSample{
		T:            time.Since(s.start).Seconds(),
		MemAvailable: mi["MemAvailable"],
		Dirty:        mi["Dirty"],
		Writeback:    mi["Writeback"],
		SwapUsed:     mi["SwapTotal"] - mi["SwapFree"],
		Unit:         cgroupMiB(filepath.Join(s.tree.unit, "memory.current")),
		UnitSwap:     cgroupMiB(filepath.Join(s.tree.unit, "memory.swap.current")),
		Llama:        cgroupMiB(filepath.Join(s.tree.llama, "memory.current")),
		LlamaAnon:    float64(st["anon"]) / (1 << 20),
		LlamaFile:    float64(st["file"]) / (1 << 20),
		LlamaDirty:   float64(st["file_dirty"]+st["file_writeback"]) / (1 << 20),
		LlamaMajflt:  st["pgmajfault"],
		LlamaSwap:    cgroupMiB(filepath.Join(s.tree.llama, "memory.swap.current")),
		Sandbox:      cgroupMiB(filepath.Join(s.tree.sandbox, "memory.current")),
	}
	if pid := s.pid(); pid > 0 {
		m.RSS, m.HWM = procStatus(pid)
	}
	m.PSISome10, m.PSIFull10 = psi()
	return m
}

func (s *sampler) run(ctx context.Context, every time.Duration) {
	tick := time.NewTicker(every)
	defer tick.Stop()
	for {
		m := s.sample()
		s.mu.Lock()
		m.Phase = s.phase
		s.samples = append(s.samples, m)
		s.mu.Unlock()
		if line, err := MarshalLine(m); err == nil {
			_, _ = s.log.Write(line)
		}
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}

// summarize condenses the samples per phase, in the order phases began.
func summarize(samples []MemSample) []PhaseSummary {
	var out []PhaseSummary
	idx := map[string]int{}
	first := map[string]MemSample{}
	for _, m := range samples {
		i, ok := idx[m.Phase]
		if !ok {
			i = len(out)
			idx[m.Phase] = i
			first[m.Phase] = m
			out = append(out, PhaseSummary{Phase: m.Phase, MinMemAvailable: m.MemAvailable})
		}
		p := &out[i]
		f := first[m.Phase]
		p.Seconds = m.T - f.T
		p.MinMemAvailable = min(p.MinMemAvailable, m.MemAvailable)
		p.MaxLlama = max(p.MaxLlama, m.Llama)
		p.MaxHWM = max(p.MaxHWM, m.HWM)
		p.MaxSandbox = max(p.MaxSandbox, m.Sandbox)
		p.MaxDirty = max(p.MaxDirty, m.Dirty+m.Writeback)
		p.MaxLlamaDirty = max(p.MaxLlamaDirty, m.LlamaDirty)
		p.MajfltGrowth = m.LlamaMajflt - f.LlamaMajflt
		p.MaxUnitSwap = max(p.MaxUnitSwap, m.UnitSwap)
		p.HostSwapGrowth = max(p.HostSwapGrowth, m.SwapUsed-f.SwapUsed)
		p.MaxPSISome10 = max(p.MaxPSISome10, m.PSISome10)
		p.MaxPSIFull10 = max(p.MaxPSIFull10, m.PSIFull10)
	}
	return out
}

// helper is a running -touch-mib process in its own sandbox cgroup.
type helper struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	cgroup string
	done   chan error
}

// startHelper runs this binary with -touch-mib in sandbox/<id> and waits
// until it reports that it holds its memory.
func (t *cgroupTree) startHelper(id string, limitMiB int) (*helper, string, error) {
	dir, err := t.sandboxCgroup(id, limitMiB)
	if err != nil {
		return nil, "", err
	}
	fd, err := syscall.Open(dir, syscall.O_RDONLY|syscall.O_DIRECTORY|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, "", err
	}
	defer syscall.Close(fd)
	self, err := os.Executable()
	if err != nil {
		return nil, "", err
	}
	cmd := exec.Command(self, "-touch-mib", strconv.Itoa(limitMiB))
	cmd.Env = []string{"PATH=/usr/bin:/bin", "GOMAXPROCS=2", "LANG=C.UTF-8"}
	cmd.SysProcAttr = &syscall.SysProcAttr{UseCgroupFD: true, CgroupFD: fd}
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, "", err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, "", err
	}
	if err := cmd.Start(); err != nil {
		return nil, "", err
	}
	h := &helper{cmd: cmd, stdin: stdin, cgroup: dir, done: make(chan error, 1)}
	lines := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(stdout)
		for sc.Scan() {
			select {
			case lines <- sc.Text():
			default:
			}
		}
	}()
	go func() { h.done <- cmd.Wait() }()
	select {
	case line := <-lines:
		return h, line, nil
	case err := <-h.done:
		ev := keyed(filepath.Join(dir, "memory.events"))
		return nil, "", fmt.Errorf("helper exited before holding its memory (%v); memory.events oom_kill %d", err, ev["oom_kill"])
	case <-time.After(2 * time.Minute):
		_ = cmd.Process.Kill()
		return nil, "", fmt.Errorf("helper did not report within 2 minutes")
	}
}

// stop ends the helper and returns its cgroup's memory.peak and
// memory.events.
func (h *helper) stop() (peakMiB float64, events map[string]int64) {
	_ = h.stdin.Close()
	select {
	case <-h.done:
	case <-time.After(10 * time.Second):
		_ = writeFile(filepath.Join(h.cgroup, "cgroup.kill"), "1")
		<-h.done
	}
	peakMiB = cgroupMiB(filepath.Join(h.cgroup, "memory.peak"))
	events = keyed(filepath.Join(h.cgroup, "memory.events"))
	_ = os.Remove(h.cgroup)
	return peakMiB, events
}

// touchMain is the helper (-touch-mib N): it raises its own OOM score as
// §9.3's sandboxed processes do, then touches anonymous memory until its
// cgroup is within 4 MiB of N MiB, reports, and holds it until stdin
// closes.
func touchMain(limitMiB int) error {
	_ = os.WriteFile("/proc/self/oom_score_adj", []byte("800"), 0)
	cg, err := ownCgroup()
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
	target := float64(limitMiB - 4)
	for off := 0; off < size; off += page {
		mem[off] = byte(off>>12) | 1
		touched += page
		if touched%(1<<20) == 0 && cgroupMiB(filepath.Join(cg, "memory.current")) >= target {
			break
		}
	}
	fmt.Printf("touched %d MiB, cgroup %.0f MiB\n", touched>>20, cgroupMiB(filepath.Join(cg, "memory.current")))
	_, _ = io.Copy(io.Discard, os.Stdin)
	// Read the memory once more so it is in use, not merely allocated.
	sum := 0
	for off := 0; off < touched; off += page {
		sum += int(mem[off])
	}
	_ = sum
	return nil
}

type memRun struct {
	client   *Client
	profile  Profile
	tree     *cgroupTree
	srv      *Server
	ctxSize  int
	parts    []string
	tag      string
	stem     string
	chunkLog io.Writer
	turnLog  func(Turn) error
	sandbox  int // MiB
	hold     time.Duration
}

// MemResult is the run's summary, written to <stem>.memsummary.json.
type MemResult struct {
	Profile     string           `json:"profile"`
	Ctx         int              `json:"ctx"`
	Filled      int              `json:"filled"` // tokens in the slot at full context
	Phases      []PhaseSummary   `json:"phases"`
	Helpers     []map[string]any `json:"helpers"`
	Saves       []SlotStep       `json:"saves"`
	LlamaEvents map[string]int64 `json:"llama_events"`
	UnitEvents  map[string]int64 `json:"unit_events"`
	LlamaPeak   float64          `json:"llama_peak"` // llama/ memory.peak
	UnitPeak    float64          `json:"unit_peak"`
}

func (r *memRun) run(ctx context.Context) error {
	memLog, err := os.Create(r.stem + ".mem.jsonl")
	if err != nil {
		return err
	}
	defer memLog.Close()
	pid := 0
	var pidMu sync.Mutex
	smp := &sampler{tree: r.tree, start: time.Now(), log: memLog, phase: "load",
		pid: func() int { pidMu.Lock(); defer pidMu.Unlock(); return pid }}
	sctx, stopSampler := context.WithCancel(ctx)
	sampled := make(chan struct{})
	go func() { smp.run(sctx, 250*time.Millisecond); close(sampled) }()
	res := MemResult{Profile: r.profile.File, Ctx: r.ctxSize}
	finish := sync.OnceFunc(func() {
		stopSampler()
		<-sampled
	})
	defer finish()

	fmt.Printf("loading %s into %s ...\n", r.profile.File, r.tree.llama)
	took, err := r.srv.Start(ctx, r.client, 10*time.Minute)
	if err != nil {
		return err
	}
	pidMu.Lock()
	pid = r.srv.PID()
	pidMu.Unlock()
	fmt.Printf("healthy after %.0f s\n", took.Seconds())
	pause := func(phase string, d time.Duration) error {
		smp.setPhase(phase)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(d):
			return nil
		}
	}
	if err := pause("loaded", 20*time.Second); err != nil {
		return err
	}

	// Fill: append parts until the context is nearly full, with short
	// replies so the time goes to prefill.
	smp.setPhase("fill")
	s, err := NewSession(ctx, r.client, r.profile, r.chunkLog)
	if err != nil {
		return err
	}
	s.System, s.Free, s.NPredict = reviewSystemText, true, 16
	if err := s.OpenConversation(ctx); err != nil {
		return err
	}
	headroom := 150 // the helper-phase turn (about 100 tokens) and the last reply
	n := 0
	limit := r.ctxSize - headroom - s.NPredict
	for _, part := range r.parts {
		// Cut the last part to what fits: 40 tokens cover the turn's
		// delimiters.
		for {
			ids, err := r.client.Tokenize(ctx, part, false)
			if err != nil {
				return err
			}
			room := limit - s.Len() - 40
			if len(ids) <= room {
				break
			}
			if room < 200 {
				part = ""
				break
			}
			cut := len(part) * room / len(ids) * 9 / 10
			if i := strings.LastIndexByte(part[:cut], '\n'); i > 0 {
				cut = i + 1
			}
			part = part[:cut]
		}
		if part == "" {
			break
		}
		if err := s.AddUser(ctx, part); err != nil {
			return err
		}
		n++
		t, err := s.Generate(ctx, n, 0, 0)
		if err != nil {
			return fmt.Errorf("fill turn %d: %w", n, err)
		}
		if err := s.CloseAssistant(ctx); err != nil {
			return err
		}
		if err := r.turnLog(t); err != nil {
			return err
		}
		if s.Len() >= r.ctxSize-headroom-200 {
			break
		}
	}
	res.Filled = s.Len()
	fmt.Printf("context holds %d of %d tokens\n", s.Len(), r.ctxSize)
	if err := pause("full", 30*time.Second); err != nil {
		return err
	}

	// Helper: hold a full sandbox while the model generates.
	smp.setPhase("helper-start")
	h, line, err := r.tree.startHelper("helper-1", r.sandbox)
	if err != nil {
		return err
	}
	fmt.Println("helper:", line)
	if err := pause("helper", r.hold/2); err != nil {
		return err
	}
	smp.setPhase("helper-gen")
	if err := s.AddUser(ctx, "Summarize your review so far in two sentences."); err != nil {
		return err
	}
	s.NPredict = 64
	n++
	t, err := s.Generate(ctx, n, 0, 0)
	if err != nil {
		return fmt.Errorf("helper turn: %w", err)
	}
	if err := s.CloseAssistant(ctx); err != nil {
		return err
	}
	if err := r.turnLog(t); err != nil {
		return err
	}
	res.Filled = s.Len()
	if err := pause("helper", r.hold/2); err != nil {
		return err
	}
	peak, ev := h.stop()
	res.Helpers = append(res.Helpers, map[string]any{"phase": "helper", "report": line, "peak_mib": peak, "events": ev})
	if err := pause("after-helper", 20*time.Second); err != nil {
		return err
	}

	// Saves: the slot at full context, alone and with the helper running.
	save := func(phase, file string) error {
		smp.setPhase(phase)
		start := time.Now()
		sr, err := r.client.Slot(ctx, "save", file)
		if err != nil {
			return fmt.Errorf("%s: %w", phase, err)
		}
		st := SlotStep{Step: phase, Action: "save", File: file, Tokens: sr.NSaved, Bytes: sr.NWritten,
			MS: sr.Timings.SaveMS, WallMS: float64(time.Since(start).Microseconds()) / 1000}
		if fi, err := os.Stat(filepath.Join(kvSlotsDir, file)); err == nil {
			st.FileMiB = float64(fi.Size()) / (1 << 20)
		}
		res.Saves = append(res.Saves, st)
		fmt.Printf("%s: saved %d tokens, %.0f MiB, server %.0f ms, wall %.0f ms\n", phase, st.Tokens, st.FileMiB, st.MS, st.WallMS)
		return nil
	}
	saveFiles := []string{r.tag + "-full.bin", r.tag + "-full-helper.bin"}
	defer func() {
		for _, f := range saveFiles {
			_ = os.Remove(filepath.Join(kvSlotsDir, f))
		}
	}()
	if err := save("save", saveFiles[0]); err != nil {
		return err
	}
	if err := pause("after-save", 30*time.Second); err != nil {
		return err
	}
	// The second save goes to a fresh file, so it is not overwriting pages
	// that are already in the page cache.
	if err := os.Remove(filepath.Join(kvSlotsDir, saveFiles[0])); err != nil {
		return err
	}
	if err := pause("before-helper-save", 10*time.Second); err != nil {
		return err
	}
	smp.setPhase("helper-start")
	h, line, err = r.tree.startHelper("helper-2", r.sandbox)
	if err != nil {
		return err
	}
	fmt.Println("helper:", line)
	if err := pause("helper-hold", 10*time.Second); err != nil {
		return err
	}
	if err := save("helper-save", saveFiles[1]); err != nil {
		return err
	}
	if err := pause("helper-after-save", 30*time.Second); err != nil {
		return err
	}
	peak, ev = h.stop()
	res.Helpers = append(res.Helpers, map[string]any{"phase": "helper-save", "report": line, "peak_mib": peak, "events": ev})
	if err := pause("end", 10*time.Second); err != nil {
		return err
	}

	finish()
	res.Phases = summarize(smp.samples)
	res.LlamaEvents = keyed(filepath.Join(r.tree.llama, "memory.events"))
	res.UnitEvents = keyed(filepath.Join(r.tree.unit, "memory.events"))
	res.LlamaPeak = cgroupMiB(filepath.Join(r.tree.llama, "memory.peak"))
	res.UnitPeak = cgroupMiB(filepath.Join(r.tree.unit, "memory.peak"))
	b, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(r.stem+".memsummary.json", append(b, '\n'), 0o644); err != nil {
		return err
	}
	printSummary(res)
	return nil
}

func printSummary(res MemResult) {
	fmt.Printf("\n%s at %d (filled %d): llama/ memory.peak %.0f MiB, unit memory.peak %.0f MiB\n",
		filepath.Base(res.Profile), res.Ctx, res.Filled, res.LlamaPeak, res.UnitPeak)
	fmt.Printf("%-19s %6s %9s %8s %6s %8s %7s %7s %7s %6s %6s %6s\n",
		"phase", "s", "min avail", "llama", "hwm", "sandbox", "dirty", "majflt", "uswap", "hswap", "some", "full")
	for _, p := range res.Phases {
		fmt.Printf("%-19s %6.0f %9d %8.0f %6d %8.0f %7d %7d %7.0f %6d %6.2f %6.2f\n",
			p.Phase, p.Seconds, p.MinMemAvailable, p.MaxLlama, p.MaxHWM, p.MaxSandbox, p.MaxDirty,
			p.MajfltGrowth, p.MaxUnitSwap, p.HostSwapGrowth, p.MaxPSISome10, p.MaxPSIFull10)
	}
	for _, h := range res.Helpers {
		fmt.Printf("helper %v: %v, peak %.0f MiB, events %v\n", h["phase"], h["report"], h["peak_mib"], h["events"])
	}
	fmt.Printf("llama/ memory.events %v\nunit memory.events %v\n", res.LlamaEvents, res.UnitEvents)
}
