package llama

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

// TestMain lets the test binary stand in for llama-server: with
// LIGHTRAIL_FAKE_LLAMA set it acts as one instead of running tests.
//
//	LIGHTRAIL_FAKE_LLAMA   serve | crash (exit 1 once healthy for 150 ms) |
//	                       ignore-term (serve, ignoring SIGTERM) | never-healthy
//	LIGHTRAIL_FAKE_COMMIT  the commit --version reports
//	LIGHTRAIL_FAKE_ARGS    a file each start appends its arguments to
func TestMain(m *testing.M) {
	mode := os.Getenv("LIGHTRAIL_FAKE_LLAMA")
	if mode == "" {
		os.Exit(m.Run())
	}
	args := os.Args[1:]
	if slices.Contains(args, "--version") {
		fmt.Printf("version: 1.2.0-dev (build 13400, commit %s)\nbuilt with GNU 14.2.0 for Linux x86_64\n", os.Getenv("LIGHTRAIL_FAKE_COMMIT"))
		os.Exit(0)
	}
	if f, err := os.OpenFile(os.Getenv("LIGHTRAIL_FAKE_ARGS"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
		fmt.Fprintf(f, "%d %s\n", os.Getpid(), strings.Join(args, " "))
		f.Close()
	}
	if mode == "ignore-term" {
		signal.Ignore(syscall.SIGTERM)
	}
	addr := ""
	for i, a := range args {
		if a == "--port" {
			addr = "127.0.0.1:" + args[i+1]
		}
	}
	start := time.Now()
	l, err := net.Listen("tcp", addr)
	if err != nil {
		os.Exit(2)
	}
	healthy := func() bool { return mode != "never-healthy" && time.Since(start) > 200*time.Millisecond }
	go http.Serve(l, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !healthy() {
			http.Error(w, `{"error":{"code":503,"message":"Loading model"}}`, 503)
			return
		}
		w.Write([]byte(`{"status":"ok"}`))
	}))
	if mode == "crash" {
		for !healthy() {
			time.Sleep(10 * time.Millisecond)
		}
		time.Sleep(150 * time.Millisecond)
		os.Exit(1)
	}
	select {}
}

const testCommit = "e14727229fb6b5abacc03f2e4d77e02a3f30b861"

// fakeBin writes a script that runs the test binary as llama-server.
func fakeBin(t *testing.T, mode, commit string) (bin, argsFile string) {
	t.Helper()
	dir := t.TempDir()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	argsFile = filepath.Join(dir, "args")
	bin = filepath.Join(dir, "llama-server")
	script := fmt.Sprintf("#!/bin/sh\nLIGHTRAIL_FAKE_LLAMA=%s LIGHTRAIL_FAKE_COMMIT=%s LIGHTRAIL_FAKE_ARGS=%s exec %s \"$@\"\n",
		mode, commit, argsFile, self)
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return bin, argsFile
}

func freePort(t *testing.T) int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

// The primary's profile (§4.1 item 1).
func primaryConfig(bin string, port int) ServerConfig {
	return ServerConfig{
		Bin: bin, Host: "127.0.0.1", Port: port,
		ModelPath: "/var/lib/lightrail/models/Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf",
		Ctx:       16384, ThreadsGen: 8, ThreadsBatch: 8,
		KVTypeK: "q8_0", KVTypeV: "f16", FlashAttn: false, UBatch: 128,
		SlotSavePath: "/var/lib/lightrail/kv_slots", SpecType: "none",
	}
}

func TestServerArgs(t *testing.T) {
	got, err := primaryConfig("/usr/local/bin/llama-server", 8081).Args()
	if err != nil {
		t.Fatal(err)
	}
	want := "--host 127.0.0.1 --port 8081 -m /var/lib/lightrail/models/Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf -c 16384 " +
		"-t 8 -tb 8 --parallel 1 --load-mode none --cache-type-k q8_0 --cache-type-v f16 --flash-attn off -ub 128 " +
		"--cache-ram 0 --ctx-checkpoints 2 --slot-save-path /var/lib/lightrail/kv_slots --spec-type none"
	if strings.Join(got, " ") != want {
		t.Errorf("args\n got %s\nwant %s", strings.Join(got, " "), want)
	}

	// The secondary with ngram-mod 8/16, and a profile needing --swa-full.
	sec := primaryConfig("x", 8081)
	sec.ModelPath, sec.KVTypeV, sec.FlashAttn, sec.UBatch = "/m/gpt-oss-20b-mxfp4.gguf", "q8_0", true, 512
	sec.SpecType, sec.SpecNgramModNMin, sec.SpecNgramModNMax, sec.SwaFull = "ngram-mod", 8, 16, true
	got, err = sec.Args()
	if err != nil {
		t.Fatal(err)
	}
	s := strings.Join(got, " ")
	for _, part := range []string{
		"--cache-type-v q8_0 --flash-attn on -ub 512",
		"--ctx-checkpoints 2 --swa-full --slot-save-path",
		"--spec-type ngram-mod --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16",
	} {
		if !strings.Contains(s, part) {
			t.Errorf("%s: no %q", s, part)
		}
	}
	sec.CtxCheckpoints = 3
	if got, err = sec.Args(); err != nil || !strings.Contains(strings.Join(got, " "), "--ctx-checkpoints 3 ") {
		t.Errorf("err %v, args %s: want --ctx-checkpoints 3", err, got)
	}
	draft := primaryConfig("x", 8081)
	draft.SpecType, draft.DraftPath = "draft-simple", "/m/qwen2.5-coder-0.5b-instruct-q8_0.gguf"
	if got, err := draft.Args(); err != nil || !strings.HasSuffix(strings.Join(got, " "), "--spec-type draft-simple --model-draft /m/qwen2.5-coder-0.5b-instruct-q8_0.gguf") {
		t.Errorf("draft: %v %v", got, err)
	}
	if got, _ := primaryConfig("x", 8081).Args(); slices.Contains(got, "--swa-full") || slices.Contains(got, "--spec-ngram-mod-n-min") {
		t.Error("optional flags without their settings")
	}

	for name, mutate := range map[string]func(*ServerConfig){
		"quantized V without flash attention": func(c *ServerConfig) { c.KVTypeV = "q8_0" },
		"unknown spec type":                   func(c *ServerConfig) { c.SpecType = "ngram-cache" },
		"draft-simple without a draft":        func(c *ServerConfig) { c.SpecType = "draft-simple" },
		"a draft without draft-simple":        func(c *ServerConfig) { c.DraftPath = "/m/d.gguf" },
		"ngram lengths without ngram-mod":     func(c *ServerConfig) { c.SpecNgramModNMin, c.SpecNgramModNMax = 8, 16 },
		"ngram lengths reversed":              func(c *ServerConfig) { c.SpecType, c.SpecNgramModNMin, c.SpecNgramModNMax = "ngram-mod", 16, 8 },
		"no ubatch":                           func(c *ServerConfig) { c.UBatch = 0 },
	} {
		c := primaryConfig("x", 8081)
		mutate(&c)
		if _, err := c.Args(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestCheckBinary(t *testing.T) {
	ok, _ := fakeBin(t, "serve", "e14727229")
	if err := CheckBinary(t.Context(), ok, testCommit); err != nil {
		t.Errorf("pinned build refused: %v", err)
	}
	other, _ := fakeBin(t, "serve", "abc1234")
	if err := CheckBinary(t.Context(), other, testCommit); err == nil || !strings.Contains(err.Error(), "abc1234") {
		t.Errorf("other build: %v", err)
	}
	if err := CheckBinary(t.Context(), "/nonexistent/llama-server", testCommit); err == nil {
		t.Error("missing binary accepted")
	}
}

type eventLog struct {
	mu     sync.Mutex
	events []SupervisorEvent
}

func (l *eventLog) add(e SupervisorEvent) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.events = append(l.events, e)
}

func (l *eventLog) kinds(kind string) []SupervisorEvent {
	l.mu.Lock()
	defer l.mu.Unlock()
	var out []SupervisorEvent
	for _, e := range l.events {
		if e.Kind == kind {
			out = append(out, e)
		}
	}
	return out
}

func newSupervisor(t *testing.T, mode string) (*Supervisor, *eventLog, string) {
	bin, argsFile := fakeBin(t, mode, "e14727229")
	log := &eventLog{}
	s := &Supervisor{
		Config: primaryConfig(bin, freePort(t)), PinnedCommit: testCommit, Events: log.add,
		MinBackoff: 50 * time.Millisecond, MaxBackoff: 400 * time.Millisecond, StopTimeout: 300 * time.Millisecond,
		LoadTimeout: 5 * time.Second,
	}
	return s, log, argsFile
}

func gone(pid int) bool { return syscall.Kill(pid, 0) == syscall.ESRCH }

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for deadline := time.Now().Add(10 * time.Second); !cond(); time.Sleep(20 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

// The fake server gets exactly the profile's flags, becomes ready, and is
// gone when Run returns.
func TestSupervisorRunsAndStops(t *testing.T) {
	for _, mode := range []string{"serve", "ignore-term"} {
		t.Run(mode, func(t *testing.T) {
			s, log, argsFile := newSupervisor(t, mode)
			ctx, cancel := context.WithCancel(t.Context())
			done := make(chan error, 1)
			go func() { done <- s.Run(ctx) }()
			if err := s.WaitReady(ctx); err != nil {
				t.Fatal(err)
			}
			if err := NewClient(s.Config.URL(), nil).Health(ctx); err != nil {
				t.Fatalf("not healthy when ready: %v", err)
			}
			pid := s.PID()
			b, _ := os.ReadFile(argsFile)
			want, _ := s.Config.Args()
			if line := strings.TrimSpace(string(b)); line != strconv.Itoa(pid)+" "+strings.Join(want, " ") {
				t.Errorf("started with\n%s\nwant\n%d %s", line, pid, strings.Join(want, " "))
			}
			cancel()
			if err := <-done; !errors.Is(err, context.Canceled) {
				t.Errorf("Run: %v", err)
			}
			if !gone(pid) {
				t.Errorf("llama-server %d still runs", pid)
			}
			if len(log.kinds("crashed")) != 0 || len(log.kinds("stopped")) != 1 {
				t.Errorf("events %+v", log.events)
			}
		})
	}
}

// Each crash restarts the server after a longer wait, and the third crash
// in the window pauses the queue, once.
func TestSupervisorRestartsAndPauses(t *testing.T) {
	s, log, _ := newSupervisor(t, "crash")
	var pauses []string
	var mu sync.Mutex
	s.Pause = func(_ context.Context, detail string) error {
		mu.Lock()
		defer mu.Unlock()
		pauses = append(pauses, detail)
		return nil
	}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	waitFor(t, "5 crashes", func() bool { return len(log.kinds("crashed")) >= 5 })
	cancel()
	<-done
	var delays []time.Duration
	for _, e := range log.kinds("restarting") {
		delays = append(delays, e.Delay)
	}
	if want := []time.Duration{50, 100, 200, 400, 400}; len(delays) < 5 || !slices.Equal(delays[:5], []time.Duration{want[0] * time.Millisecond, want[1] * time.Millisecond, want[2] * time.Millisecond, want[3] * time.Millisecond, want[4] * time.Millisecond}) {
		t.Errorf("delays %v", delays)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(pauses) != 1 || !strings.Contains(pauses[0], "3 times") {
		t.Errorf("pauses %q", pauses)
	}
	if len(log.kinds("ready")) < 5 {
		t.Errorf("%d ready events: each restart should load again", len(log.kinds("ready")))
	}
	for _, e := range log.kinds("started") {
		if !gone(e.PID) {
			t.Errorf("llama-server %d still runs", e.PID)
		}
	}
}

// Crashes further apart than the window never pause the queue.
func TestSupervisorWindow(t *testing.T) {
	s, log, _ := newSupervisor(t, "crash")
	s.CrashWindow = 300 * time.Millisecond // shorter than two crash cycles
	paused := false
	s.Pause = func(context.Context, string) error { paused = true; return nil }
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	waitFor(t, "4 crashes", func() bool { return len(log.kinds("crashed")) >= 4 })
	cancel()
	<-done
	if paused {
		t.Error("paused although no 3 crashes fell in one window")
	}
}

func TestSupervisorRefusesUnpinnedBuild(t *testing.T) {
	s, log, argsFile := newSupervisor(t, "serve")
	s.Config.Bin, _ = fakeBin(t, "serve", "abc1234")
	err := s.Run(t.Context())
	if !errors.Is(err, ErrNotPinned) {
		t.Fatalf("Run: %v", err)
	}
	if _, err := os.Stat(argsFile); err == nil || len(log.kinds("started")) != 0 {
		t.Error("an unpinned build was started")
	}
}

// A server that never loads is stopped at LoadTimeout and counts as a
// crash.
func TestSupervisorLoadTimeout(t *testing.T) {
	s, log, _ := newSupervisor(t, "never-healthy")
	s.LoadTimeout = 400 * time.Millisecond
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	waitFor(t, "a crash", func() bool { return len(log.kinds("crashed")) >= 1 })
	cancel()
	<-done
	if e := log.kinds("crashed")[0]; !strings.Contains(e.Err.Error(), "not healthy") {
		t.Errorf("crash: %v", e.Err)
	}
	for _, e := range log.kinds("started") {
		if !gone(e.PID) {
			t.Errorf("llama-server %d still runs", e.PID)
		}
	}
}
