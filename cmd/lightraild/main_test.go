package main

import (
	"bufio"
	"bytes"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/sandbox"
	"github.com/coltonBelfils/lightrail/internal/store"
	"github.com/coltonBelfils/lightrail/internal/tuner"
)

func TestVersion(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"--version"}, &out, &errOut); code != 0 {
		t.Fatalf("exit code %d, stderr %q", code, errOut.String())
	}
	if got := out.String(); !strings.HasPrefix(got, "lightraild ") || len(strings.Fields(got)) != 2 {
		t.Fatalf("got %q, want \"lightraild <version>\"", got)
	}
}

func TestUnknownArgumentsAreRefused(t *testing.T) {
	for _, args := range [][]string{nil, {"--nope"}, {"extra"}, {"--version", "extra"}} {
		var out, errOut bytes.Buffer
		if code := run(args, &out, &errOut); code != 2 {
			t.Errorf("run(%q) exit code %d, want 2", args, code)
		}
		if out.Len() != 0 || !strings.Contains(errOut.String(), "usage: lightraild") {
			t.Errorf("run(%q) stdout %q, stderr %q; want usage on stderr only", args, out.String(), errOut.String())
		}
	}
}

// TestMain lets the test binary stand in for two programs:
//
//	LIGHTRAIL_FAKE_LLAMA=serve  a llama-server that is healthy after 300 ms
//	                            and exits on SIGTERM
//	LIGHTRAIL_TEST_DAEMON=1     lightraild itself (main), with the arguments given
func TestMain(m *testing.M) {
	if os.Getenv("LIGHTRAIL_FAKE_LLAMA") != "" {
		fakeLlama()
	}
	if os.Getenv("LIGHTRAIL_TEST_DAEMON") != "" {
		os.Args = append([]string{"lightraild"}, os.Args[1:]...)
		main()
	}
	os.Exit(m.Run())
}

// TestMemoryHelper: the fit probe starts os.Executable() with only
// tuner.HelperEnv set, so lightraild must act as the helper before it
// parses any arguments.
func TestMemoryHelper(t *testing.T) {
	daemon := func(mib string) *exec.Cmd {
		c := exec.Command(os.Args[0])
		c.Env = []string{"LIGHTRAIL_TEST_DAEMON=1", tuner.HelperEnv + "=" + mib}
		return c
	}
	var errOut bytes.Buffer
	c := daemon("x")
	c.Stderr = &errOut
	err := c.Run()
	if ee, ok := err.(*exec.ExitError); !ok || ee.ExitCode() != 2 || !strings.Contains(errOut.String(), tuner.HelperEnv+`="x"`) {
		t.Fatalf("bad helper size: %v, stderr %q; want the helper's own refusal, exit 2", err, errOut.String())
	}

	if _, err := sandbox.OwnCgroup(); err != nil {
		t.Skipf("no cgroup v2 to hold memory in: %v", err)
	}
	c = daemon("16")
	errOut.Reset()
	c.Stderr = &errOut
	stdin, _ := c.StdinPipe()
	stdout, _ := c.StdoutPipe()
	if err := c.Start(); err != nil {
		t.Fatal(err)
	}
	line, _ := bufio.NewReader(stdout).ReadString('\n')
	stdin.Close()
	if err := c.Wait(); err != nil || !strings.HasPrefix(line, "holding ") {
		t.Fatalf("helper: %v, stdout %q, stderr %q", err, line, errOut.String())
	}
}

func fakeLlama() {
	args := os.Args[1:]
	if slices.Contains(args, "--version") {
		fmt.Printf("version: 1.2.0-dev (build 13400, commit %s)\n", testCommit[:9])
		os.Exit(0)
	}
	port := ""
	for i, a := range args {
		if a == "--port" {
			port = args[i+1]
		}
	}
	l, err := net.Listen("tcp", "127.0.0.1:"+port)
	if err != nil {
		os.Exit(2)
	}
	start := time.Now()
	go http.Serve(l, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if time.Since(start) < 300*time.Millisecond {
			http.Error(w, `{"error":{"code":503,"message":"Loading model"}}`, 503)
			return
		}
		w.Write([]byte(`{"status":"ok"}`))
	}))
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGTERM)
	<-sig
	os.Exit(0)
}

const testCommit = "e14727229fb6b5abacc03f2e4d77e02a3f30b861"

func freePort(t *testing.T) int {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

// notifyLog is a fake systemd notify socket.
type notifyLog struct {
	mu   sync.Mutex
	msgs []string
}

func listenNotify(t *testing.T, path string) *notifyLog {
	t.Helper()
	conn, err := net.ListenUnixgram("unixgram", &net.UnixAddr{Name: path, Net: "unixgram"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	n := &notifyLog{}
	go func() {
		buf := make([]byte, 4096)
		for {
			k, err := conn.Read(buf)
			if err != nil {
				return
			}
			n.mu.Lock()
			n.msgs = append(n.msgs, strings.Split(strings.TrimSpace(string(buf[:k])), "\n")...)
			n.mu.Unlock()
		}
	}()
	return n
}

func (n *notifyLog) all() []string {
	n.mu.Lock()
	defer n.mu.Unlock()
	return slices.Clone(n.msgs)
}

func (n *notifyLog) count(prefix string) int {
	c := 0
	for _, m := range n.all() {
		if strings.HasPrefix(m, prefix) {
			c++
		}
	}
	return c
}

func waitFor(t *testing.T, what string, timeout time.Duration, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// children lists a process's child PIDs from every thread's children file.
func children(pid int) []int {
	var out []int
	tasks, _ := filepath.Glob(fmt.Sprintf("/proc/%d/task/*/children", pid))
	for _, f := range tasks {
		b, _ := os.ReadFile(f)
		for _, s := range strings.Fields(string(b)) {
			if n, err := strconv.Atoi(s); err == nil {
				out = append(out, n)
			}
		}
	}
	return out
}

func alive(pid int) bool {
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return false
	}
	// A zombie has exited; only its parent's wait is missing.
	f := strings.Fields(string(b[strings.LastIndexByte(string(b), ')')+1:]))
	return len(f) > 0 && f[0] != "Z"
}

// The whole daemon as systemd runs it: it loads the active model while
// extending the start timeout, says READY=1, pings the watchdog, serves
// /v1/health, and on SIGTERM stops llama-server and exits well inside
// TimeoutStopSec=60s.
func TestDaemonLifecycle(t *testing.T) {
	dir := t.TempDir()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "llama-server")
	script := fmt.Sprintf("#!/bin/sh\nLIGHTRAIL_FAKE_LLAMA=serve exec %s \"$@\"\n", self)
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	port, llamaPort := freePort(t), freePort(t)
	cfgPath := filepath.Join(dir, "lightrail.toml")
	cfg := fmt.Sprintf(`[server]
port = %d
bind_tailscale_iface = "lrtest-none0"
allowed_hosts = ["127.0.0.1:%d"]

[llama]
bin = %q
port = %d
`, port, port, bin, llamaPort)
	if err := os.WriteFile(cfgPath, []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}

	st, err := store.Open(t.Context(), filepath.Join(dir, "state.db"))
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Write(t.Context(), func(tx *sql.Tx) error {
		_, err := tx.Exec(`INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, kv_type_k, kv_type_v,
			flash_attn, ubatch, swa_full, threads_gen, threads_batch, speculative_mode, is_active, tuned_at)
			VALUES ('qwen3-coder-30b-iq3xxs', '/var/lib/lightrail/models/q.gguf', ?, 16384, 'q8_0', 'f16', 0, 128, 0, 8, 8,
			'none', 1, '2026-12-20T00:00:00Z')`, testCommit)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	st.Close()

	notify := listenNotify(t, filepath.Join(dir, "notify.sock"))
	cmd := exec.Command(self, "--config", cfgPath)
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "INVOCATION_ID=") && !strings.HasPrefix(kv, "NOTIFY_SOCKET=") &&
			!strings.HasPrefix(kv, "WATCHDOG_") && !strings.HasPrefix(kv, "STATE_DIRECTORY=") {
			env = append(env, kv)
		}
	}
	cmd.Env = append(env, "LIGHTRAIL_TEST_DAEMON=1", "STATE_DIRECTORY="+dir,
		"NOTIFY_SOCKET="+filepath.Join(dir, "notify.sock"), "WATCHDOG_USEC=1000000")
	var logBuf bytes.Buffer
	var logMu sync.Mutex
	cmd.Stdout, cmd.Stderr = &lockedWriter{w: &logBuf, mu: &logMu}, &lockedWriter{w: &logBuf, mu: &logMu}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	defer func() {
		cmd.Process.Kill()
		if t.Failed() {
			logMu.Lock()
			t.Logf("daemon log:\n%s", logBuf.String())
			logMu.Unlock()
		}
	}()

	waitFor(t, "READY=1", 20*time.Second, func() bool { return notify.count("READY=1") == 1 })
	waitFor(t, "two watchdog pings", 5*time.Second, func() bool { return notify.count("WATCHDOG=1") >= 2 })
	msgs := notify.all()
	if !strings.HasPrefix(msgs[0], "EXTEND_TIMEOUT_USEC=") || slices.Index(msgs, "READY=1") < 1 {
		t.Errorf("start messages %v: want EXTEND_TIMEOUT_USEC first, then READY=1", msgs)
	}
	if i := slices.Index(msgs, "WATCHDOG=1"); i < slices.Index(msgs, "READY=1") {
		t.Errorf("a ping before READY=1: %v", msgs)
	}

	res, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/v1/health", port))
	if err != nil {
		t.Fatal(err)
	}
	var health struct {
		ActiveModel *string `json:"active_model"`
	}
	json.NewDecoder(res.Body).Decode(&health)
	res.Body.Close()
	if res.StatusCode != 200 || health.ActiveModel == nil || *health.ActiveModel != "qwen3-coder-30b-iq3xxs" {
		t.Errorf("health %d %+v", res.StatusCode, health)
	}

	kids := children(cmd.Process.Pid)
	if len(kids) != 1 {
		t.Fatalf("daemon children %v, want one llama-server", kids)
	}
	llamaPID := kids[0]

	start := time.Now()
	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-exited:
		if err != nil {
			t.Errorf("exit: %v", err)
		}
	case <-time.After(60 * time.Second):
		t.Fatal("still running 60 s after SIGTERM")
	}
	took := time.Since(start)
	t.Logf("exited %s after SIGTERM", took.Round(time.Millisecond))
	if alive(llamaPID) {
		t.Errorf("llama-server %d still running after the daemon exited", llamaPID)
	}
	time.Sleep(50 * time.Millisecond)
	msgs = notify.all()
	stopping := slices.IndexFunc(msgs, func(m string) bool { return m == "STOPPING=1" })
	if stopping < 0 {
		t.Errorf("no STOPPING=1: %v", msgs)
	}
	if last := slices.Index(msgs[stopping+1:], "WATCHDOG=1"); stopping >= 0 && last >= 0 {
		t.Errorf("a ping after STOPPING=1: %v", msgs)
	}
	if c, err := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", port), time.Second); err == nil {
		c.Close()
		t.Error("port still open after exit")
	}
}

func TestDaemonRefusesBadConfig(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "lightrail.toml")
	os.WriteFile(cfgPath, []byte("[server]\nbind_loopback = \"0.0.0.0\"\n"), 0o644)
	var out, errOut bytes.Buffer
	t.Setenv("STATE_DIRECTORY", dir)
	if code := run([]string{"--config", cfgPath}, &out, &errOut); code != 1 {
		t.Fatalf("exit %d, stderr %s", code, errOut.String())
	}
	if !strings.Contains(errOut.String(), "bind_loopback") {
		t.Errorf("stderr %q does not name the setting", errOut.String())
	}
}

type lockedWriter struct {
	w  io.Writer
	mu *sync.Mutex
}

func (l *lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}
