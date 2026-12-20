package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// notifySocket is a fake systemd notify socket that keeps every message.
type notifySocket struct {
	path string
	conn *net.UnixConn
	mu   sync.Mutex
	msgs []string
	at   []time.Time
}

func newNotifySocket(t *testing.T, path string) *notifySocket {
	t.Helper()
	if path == "" {
		path = filepath.Join(t.TempDir(), "notify.sock")
	}
	conn, err := net.ListenUnixgram("unixgram", &net.UnixAddr{Name: path, Net: "unixgram"})
	if err != nil {
		t.Fatal(err)
	}
	s := &notifySocket{path: path, conn: conn}
	go func() {
		buf := make([]byte, 4096)
		for {
			n, err := conn.Read(buf)
			if err != nil {
				return
			}
			s.mu.Lock()
			for _, line := range strings.Split(strings.TrimSpace(string(buf[:n])), "\n") {
				s.msgs = append(s.msgs, line)
				s.at = append(s.at, time.Now())
			}
			s.mu.Unlock()
		}
	}()
	t.Cleanup(func() { conn.Close() })
	return s
}

func (s *notifySocket) all() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.msgs...)
}

func (s *notifySocket) count(prefix string) int {
	n := 0
	for _, m := range s.all() {
		if strings.HasPrefix(m, prefix) {
			n++
		}
	}
	return n
}

func (s *notifySocket) wait(t *testing.T, prefix string, n int) {
	t.Helper()
	waitFor(t, fmt.Sprintf("%d× %s (have %v)", n, prefix, s.all()), func() bool { return s.count(prefix) >= n })
}

// firstIndex returns the index of the first message with prefix, or -1.
func firstIndex(msgs []string, prefix string) int {
	for i, m := range msgs {
		if strings.HasPrefix(m, prefix) {
			return i
		}
	}
	return -1
}

func lastIndex(msgs []string, prefix string) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if strings.HasPrefix(msgs[i], prefix) {
			return i
		}
	}
	return -1
}

func dialNotify(t *testing.T, s *notifySocket) *Notifier {
	t.Helper()
	n, err := DialNotify(s.path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { n.Close() })
	return n
}

// fakeModel is ready after a delay; Run returns when ctx ends, after
// recording that it was stopped, unless stuck.
type fakeModel struct {
	readyAfter time.Duration
	runErr     error // returned at once when set
	stuck      bool  // Run ignores ctx
	stopped    atomic.Bool
	ready      chan struct{}
	once       sync.Once
}

func (m *fakeModel) readyCh() chan struct{} {
	m.once.Do(func() { m.ready = make(chan struct{}) })
	return m.ready
}

func (m *fakeModel) Run(ctx context.Context) error {
	if m.runErr != nil {
		return m.runErr
	}
	if m.readyAfter >= 0 {
		go func() {
			time.Sleep(m.readyAfter)
			close(m.readyCh())
		}()
	}
	if m.stuck {
		select {}
	}
	<-ctx.Done()
	m.stopped.Store(true)
	return ctx.Err()
}

func (m *fakeModel) WaitReady(ctx context.Context) error {
	select {
	case <-m.readyCh():
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func quietLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

func serveUntilDone(ctx context.Context) error { <-ctx.Done(); return nil }

func runDaemon(t *testing.T, d *Daemon) (cancel func(), done <-chan error) {
	t.Helper()
	ctx, c := context.WithCancel(context.Background())
	ch := make(chan error, 1)
	go func() { ch <- d.Run(ctx) }()
	t.Cleanup(c)
	return c, ch
}

func TestDaemonMessageOrder(t *testing.T) {
	sock := newNotifySocket(t, "")
	m := &fakeModel{readyAfter: 250 * time.Millisecond}
	var stopRan atomic.Bool
	d := &Daemon{
		Notify: dialNotify(t, sock), WatchdogEvery: 30 * time.Millisecond, Tick: time.Second,
		Serve: serveUntilDone, Model: m,
		ExtendEvery: 50 * time.Millisecond, ExtendBy: 60 * time.Second,
		OnStop: func(ctx context.Context) {
			if m.stopped.Load() {
				t.Error("OnStop ran after the model was stopped; the KV slot could not be saved")
			}
			stopRan.Store(true)
		},
		Log: quietLog(),
	}
	cancel, done := runDaemon(t, d)
	sock.wait(t, "WATCHDOG=1", 3)
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return")
	}
	if !stopRan.Load() || !m.stopped.Load() {
		t.Errorf("OnStop ran %v, model stopped %v", stopRan.Load(), m.stopped.Load())
	}
	time.Sleep(50 * time.Millisecond) // let the last datagram arrive
	msgs := sock.all()
	ext, ready, ping, stopping := firstIndex(msgs, "EXTEND_TIMEOUT_USEC="), firstIndex(msgs, "READY=1"),
		firstIndex(msgs, "WATCHDOG=1"), firstIndex(msgs, "STOPPING=1")
	if ext != 0 || msgs[0] != "EXTEND_TIMEOUT_USEC=60000000" {
		t.Errorf("first message %q, want EXTEND_TIMEOUT_USEC=60000000", msgs[0])
	}
	if sock.count("EXTEND_TIMEOUT_USEC=") < 3 {
		t.Errorf("only %d extensions during a 250 ms load at 50 ms", sock.count("EXTEND_TIMEOUT_USEC="))
	}
	if !(ext < ready && ready < ping && ping < stopping) {
		t.Errorf("order wrong: extend %d, ready %d, ping %d, stopping %d in %v", ext, ready, ping, stopping, msgs)
	}
	if lastIndex(msgs, "EXTEND_TIMEOUT_USEC=") > ready {
		t.Errorf("extension after READY=1: %v", msgs)
	}
	if lastIndex(msgs, "WATCHDOG=1") > stopping {
		t.Errorf("ping after STOPPING=1: %v", msgs)
	}
}

func TestDaemonBlockedLoopStopsPings(t *testing.T) {
	sock := newNotifySocket(t, "")
	var block atomic.Bool
	release := make(chan struct{})
	d := &Daemon{
		Notify: dialNotify(t, sock), WatchdogEvery: 20 * time.Millisecond,
		Serve: serveUntilDone,
		Step: func(ctx context.Context) {
			if block.Load() {
				<-release // a hung engine
			}
		},
		Log: quietLog(),
	}
	runDaemon(t, d)
	sock.wait(t, "WATCHDOG=1", 3)
	block.Store(true)
	time.Sleep(60 * time.Millisecond) // the pass in flight finishes
	before := sock.count("WATCHDOG=1")
	time.Sleep(300 * time.Millisecond)
	if after := sock.count("WATCHDOG=1"); after != before {
		t.Fatalf("%d pings while the loop was blocked", after-before)
	}
	block.Store(false)
	close(release)
	sock.wait(t, "WATCHDOG=1", before+3)
}

func TestDaemonWithoutModel(t *testing.T) {
	sock := newNotifySocket(t, "")
	d := &Daemon{Notify: dialNotify(t, sock), Serve: serveUntilDone, Log: quietLog()}
	cancel, done := runDaemon(t, d)
	sock.wait(t, "READY=1", 1)
	msgs := sock.all()
	if msgs[0] != "READY=1" || msgs[1] != "STATUS=serving; no active model profile" {
		t.Errorf("messages %v", msgs)
	}
	if sock.count("WATCHDOG=1") != 0 {
		t.Error("pings without WATCHDOG_USEC")
	}
	cancel()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func TestDaemonStartFailures(t *testing.T) {
	cases := map[string]*Daemon{
		"listener":    {Serve: func(context.Context) error { return ErrWildcard }, Model: &fakeModel{readyAfter: time.Hour}},
		"wrong build": {Serve: serveUntilDone, Model: &fakeModel{runErr: errors.New("llama-server is not the pinned build")}},
	}
	for name, d := range cases {
		t.Run(name, func(t *testing.T) {
			sock := newNotifySocket(t, "")
			d.Notify, d.Log = dialNotify(t, sock), quietLog()
			_, done := runDaemon(t, d)
			select {
			case err := <-done:
				if err == nil {
					t.Fatal("Run returned nil")
				}
			case <-time.After(5 * time.Second):
				t.Fatal("Run did not return")
			}
			time.Sleep(20 * time.Millisecond)
			if sock.count("READY=1") != 0 {
				t.Errorf("READY=1 sent: %v", sock.all())
			}
			if sock.count("STOPPING=1") != 1 {
				t.Errorf("no STOPPING=1: %v", sock.all())
			}
		})
	}
}

// A model that cannot load in MaxModelWait does not keep the daemon from
// serving /v1/health.
func TestDaemonReadyWithoutModelAfterWait(t *testing.T) {
	sock := newNotifySocket(t, "")
	d := &Daemon{Notify: dialNotify(t, sock), Serve: serveUntilDone, Model: &fakeModel{readyAfter: -1},
		MaxModelWait: 100 * time.Millisecond, ExtendEvery: 30 * time.Millisecond, Log: quietLog()}
	runDaemon(t, d)
	sock.wait(t, "READY=1", 1)
}

func TestDaemonSIGTERMDuringStart(t *testing.T) {
	sock := newNotifySocket(t, "")
	m := &fakeModel{readyAfter: time.Hour}
	d := &Daemon{Notify: dialNotify(t, sock), Serve: serveUntilDone, Model: m, Log: quietLog()}
	cancel, done := runDaemon(t, d)
	sock.wait(t, "EXTEND_TIMEOUT_USEC=", 1)
	cancel()
	if err := <-done; err != nil {
		t.Fatalf("Run: %v", err)
	}
	if !m.stopped.Load() || sock.count("READY=1") != 0 {
		t.Errorf("stopped %v, messages %v", m.stopped.Load(), sock.all())
	}
}

// Shutdown is bounded even if llama-server's supervisor hangs: lightraild
// exits and Pdeathsig takes the server with it.
func TestDaemonStopTimeout(t *testing.T) {
	d := &Daemon{Serve: serveUntilDone, Model: &fakeModel{readyAfter: 0, stuck: true},
		StopTimeout: 200 * time.Millisecond, Log: quietLog()}
	cancel, done := runDaemon(t, d)
	time.Sleep(50 * time.Millisecond)
	start := time.Now()
	cancel()
	<-done
	if took := time.Since(start); took > time.Second {
		t.Errorf("shutdown took %s with a 200 ms StopTimeout", took)
	}
}

func TestNotifierFromEnv(t *testing.T) {
	sock := newNotifySocket(t, "")
	t.Setenv("NOTIFY_SOCKET", sock.path)
	t.Setenv("WATCHDOG_USEC", "30000000")
	t.Setenv("WATCHDOG_PID", strconv.Itoa(os.Getpid()))
	n, every, err := NotifierFromEnv()
	if err != nil {
		t.Fatal(err)
	}
	defer n.Close()
	if every != 15*time.Second {
		t.Errorf("every = %s, want 15s", every)
	}
	for _, k := range []string{"NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID"} {
		if _, ok := os.LookupEnv(k); ok {
			t.Errorf("%s still set; children would inherit it", k)
		}
	}
	n.Ready("serving")
	sock.wait(t, "STATUS=serving", 1)
	if got := sock.all(); got[0] != "READY=1" {
		t.Errorf("got %v", got)
	}

	// Pings meant for another process are not ours to send.
	t.Setenv("WATCHDOG_USEC", "30000000")
	t.Setenv("WATCHDOG_PID", "1")
	if _, every, _ := NotifierFromEnv(); every != 0 {
		t.Errorf("every = %s for another PID", every)
	}
	t.Setenv("WATCHDOG_USEC", "soon")
	if _, _, err := NotifierFromEnv(); err == nil {
		t.Error("bad WATCHDOG_USEC accepted")
	}
	// Outside systemd: a no-op notifier.
	n, every, err = NotifierFromEnv()
	if err != nil || every != 0 || n.Ready("x") != nil {
		t.Errorf("no env: %v %v", every, err)
	}
	var nilN *Notifier
	if nilN.Watchdog() != nil {
		t.Error("nil notifier failed")
	}
}

func TestNotifierAbstractSocket(t *testing.T) {
	name := fmt.Sprintf("@lightrail-test-%d", os.Getpid())
	sock := newNotifySocket(t, name)
	n, err := DialNotify(name)
	if err != nil {
		t.Fatal(err)
	}
	defer n.Close()
	n.Extend(90*time.Second, "loading")
	sock.wait(t, "EXTEND_TIMEOUT_USEC=90000000", 1)
	if _, err := DialNotify("relative.sock"); err == nil {
		t.Error("relative socket path accepted")
	}
}
