package server

import (
	"bufio"
	"context"
	"errors"
	"io"
	"net"
	"net/netip"
	"slices"
	"sync"
	"testing"
	"time"
)

func freePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

// fakeIface reports no address for the first `late` lookups, then addrs.
type fakeIface struct {
	mu    sync.Mutex
	calls int
	late  int
	addrs []netip.Addr
}

func (f *fakeIface) source(name string) ([]netip.Addr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	if name != "tailscale0" {
		return nil, errors.New("wrong interface " + name)
	}
	if f.calls <= f.late {
		return nil, nil
	}
	return f.addrs, nil
}

func (f *fakeIface) lookups() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

// recordListen wraps net.Listen and remembers every address asked for.
type recordListen struct {
	mu    sync.Mutex
	addrs []string
	fail  int // fail this many non-loopback listens first
}

func (r *recordListen) listen(network, addr string) (net.Listener, error) {
	r.mu.Lock()
	r.addrs = append(r.addrs, addr)
	fail := false
	if host, _, _ := net.SplitHostPort(addr); host != "127.0.0.1" && r.fail > 0 {
		r.fail--
		fail = true
	}
	r.mu.Unlock()
	if fail {
		return nil, errors.New("cannot assign requested address")
	}
	return net.Listen(network, addr)
}

func (r *recordListen) asked() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.addrs)
}

// hello answers every connection with one line.
func hello(ln net.Listener) {
	for {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		io.WriteString(c, "hello\n")
		c.Close()
	}
}

// dial connects from src to dst and returns the first line, or "" if the
// server closed the connection without writing.
func dial(t *testing.T, src string, dst netip.AddrPort) string {
	t.Helper()
	d := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP(src)}, Timeout: 2 * time.Second}
	c, err := d.Dial("tcp", dst.String())
	if err != nil {
		t.Fatalf("dial %s from %s: %v", dst, src, err)
	}
	defer c.Close()
	c.SetReadDeadline(time.Now().Add(2 * time.Second))
	line, _ := bufio.NewReader(c).ReadString('\n')
	return line
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func start(t *testing.T, b *Binder) <-chan error {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- b.Run(ctx, hello) }()
	t.Cleanup(func() {
		cancel()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Error("Run did not return after cancel")
		}
	})
	return done
}

func TestWildcardLoopbackFailsAtStartup(t *testing.T) {
	for _, addr := range []string{"0.0.0.0", "::", "::ffff:0.0.0.0"} {
		rl := &recordListen{}
		b := &Binder{Loopback: addr, Iface: "tailscale0", Port: 8420, Listen: rl.listen,
			Addrs: (&fakeIface{}).source}
		err := b.Run(context.Background(), hello)
		if !errors.Is(err, ErrWildcard) {
			t.Errorf("%s: err = %v, want ErrWildcard", addr, err)
		}
		if got := rl.asked(); len(got) != 0 {
			t.Errorf("%s: listened on %v", addr, got)
		}
	}
}

func TestStartupRefusesBadConfig(t *testing.T) {
	cases := []*Binder{
		{Loopback: "192.168.1.20", Iface: "tailscale0", Port: 8420}, // the Wi-Fi address
		{Loopback: "localhost", Iface: "tailscale0", Port: 8420},
		{Loopback: "127.0.0.1", Iface: "", Port: 8420},
		{Loopback: "127.0.0.1", Iface: "tailscale0", Port: 0},
		{Loopback: "127.0.0.1", Iface: "tailscale0", Port: 70000},
	}
	for _, b := range cases {
		rl := &recordListen{}
		b.Listen = rl.listen
		b.Addrs = (&fakeIface{}).source
		if err := b.Run(context.Background(), hello); err == nil {
			t.Errorf("%q %q %d: Run succeeded", b.Loopback, b.Iface, b.Port)
		}
		if got := rl.asked(); len(got) != 0 {
			t.Errorf("%s: listened on %v", b.Loopback, got)
		}
	}
}

// An interface that reports a wildcard address is a configuration fault:
// Run stops rather than serving on it.
func TestWildcardInterfaceAddressFails(t *testing.T) {
	rl := &recordListen{}
	iface := &fakeIface{addrs: []netip.Addr{netip.MustParseAddr("0.0.0.0")}}
	b := &Binder{Loopback: "127.0.0.1", Iface: "tailscale0", Port: freePort(t),
		Listen: rl.listen, Addrs: iface.source, Retry: time.Millisecond}
	err := b.Run(context.Background(), hello)
	if !errors.Is(err, ErrWildcard) {
		t.Fatalf("err = %v, want ErrWildcard", err)
	}
	for _, a := range rl.asked() {
		if host, _, _ := net.SplitHostPort(a); host != "127.0.0.1" {
			t.Errorf("listened on %s", a)
		}
	}
}

func TestLateTailscaleAddress(t *testing.T) {
	port := freePort(t)
	// 127.0.0.2 stands in for the Tailscale address: every 127/8 address is
	// local on Linux, so the test can listen and dial from it.
	ts := netip.MustParseAddr("127.0.0.2")
	iface := &fakeIface{late: 3, addrs: []netip.Addr{
		netip.MustParseAddr("fe80::1"), // link-local: never served
		ts,
	}}
	rl := &recordListen{}
	b := &Binder{Loopback: "127.0.0.1", Iface: "tailscale0", Port: port,
		Listen: rl.listen, Addrs: iface.source, Retry: 20 * time.Millisecond}
	start(t, b)

	lo := netip.AddrPortFrom(netip.MustParseAddr("127.0.0.1"), uint16(port))
	waitFor(t, "loopback listener", func() bool { return len(b.Bound()) >= 1 })
	if got := dial(t, "127.0.0.1", lo); got != "hello\n" {
		t.Fatalf("loopback before Tailscale: got %q", got)
	}
	if len(b.Tailscale()) != 0 {
		t.Fatalf("Tailscale address bound before the interface had one: %v", b.Tailscale())
	}

	waitFor(t, "Tailscale listener", func() bool { return len(b.Tailscale()) == 1 })
	if n := iface.lookups(); n != 4 {
		t.Errorf("interface looked up %d times, want 4 (3 empty, then found)", n)
	}
	want := []netip.AddrPort{lo, netip.AddrPortFrom(ts, uint16(port))}
	if got := b.Bound(); !slices.Equal(got, want) {
		t.Errorf("Bound() = %v, want %v", got, want)
	}
	if got := rl.asked(); !slices.Equal(got, []string{lo.String(), want[1].String()}) {
		t.Errorf("listened on %v", got)
	}
	if got := dial(t, "127.0.0.3", want[1]); got != "hello\n" {
		t.Errorf("tailnet peer: got %q", got)
	}
}

func TestTailscaleListenRetries(t *testing.T) {
	port := freePort(t)
	iface := &fakeIface{addrs: []netip.Addr{netip.MustParseAddr("127.0.0.2")}}
	rl := &recordListen{fail: 2}
	b := &Binder{Loopback: "127.0.0.1", Iface: "tailscale0", Port: port,
		Listen: rl.listen, Addrs: iface.source, Retry: 10 * time.Millisecond}
	start(t, b)
	waitFor(t, "Tailscale listener", func() bool { return len(b.Tailscale()) == 1 })
	if n := len(rl.asked()); n != 4 {
		t.Errorf("listen called %d times, want 4 (loopback, 2 failures, success)", n)
	}
}

func TestOwnTailscaleAddressRefused(t *testing.T) {
	port := freePort(t)
	ts := netip.MustParseAddr("127.0.0.2")
	iface := &fakeIface{addrs: []netip.Addr{ts}}
	b := &Binder{Loopback: "127.0.0.1", Iface: "tailscale0", Port: port,
		Addrs: iface.source, Retry: 10 * time.Millisecond}
	start(t, b)
	waitFor(t, "Tailscale listener", func() bool { return len(b.Tailscale()) == 1 })
	tsAP := netip.AddrPortFrom(ts, uint16(port))
	lo := netip.AddrPortFrom(netip.MustParseAddr("127.0.0.1"), uint16(port))

	if got := dial(t, "127.0.0.2", tsAP); got != "" {
		t.Errorf("own address on the Tailscale listener: got %q, want refused", got)
	}
	// The listener keeps serving others after a refusal.
	if got := dial(t, "127.0.0.3", tsAP); got != "hello\n" {
		t.Errorf("peer after a refusal: got %q", got)
	}
	// The loopback listener has no such rule.
	if got := dial(t, "127.0.0.2", lo); got != "hello\n" {
		t.Errorf("loopback from 127.0.0.2: got %q", got)
	}
}

func TestRunClosesListenersOnCancel(t *testing.T) {
	port := freePort(t)
	iface := &fakeIface{addrs: []netip.Addr{netip.MustParseAddr("127.0.0.2")}}
	b := &Binder{Loopback: "127.0.0.1", Iface: "tailscale0", Port: port,
		Addrs: iface.source, Retry: 10 * time.Millisecond}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- b.Run(ctx, hello) }()
	waitFor(t, "Tailscale listener", func() bool { return len(b.Tailscale()) == 1 })
	cancel()
	if err := <-done; err != nil {
		t.Fatalf("Run: %v", err)
	}
	for _, ap := range b.Bound() {
		if c, err := net.DialTimeout("tcp", ap.String(), time.Second); err == nil {
			c.Close()
			t.Errorf("%s still accepts after cancel", ap)
		}
	}
}

func TestUsable(t *testing.T) {
	in := []netip.Addr{
		netip.MustParseAddr("100.101.102.103"),
		netip.MustParseAddr("fe80::abcd"),
		netip.MustParseAddr("fd7a:115c:a1e0::1"),
		netip.MustParseAddr("::ffff:100.101.102.103"), // same as the first
		netip.MustParseAddr("ff02::1"),
	}
	want := []netip.Addr{netip.MustParseAddr("100.101.102.103"), netip.MustParseAddr("fd7a:115c:a1e0::1")}
	if got := usable(in); !slices.Equal(got, want) {
		t.Errorf("usable = %v, want %v", got, want)
	}
}

func TestSystemAddrsMissingInterface(t *testing.T) {
	got, err := SystemAddrs("lr-no-such-if0")
	if err != nil || len(got) != 0 {
		t.Errorf("SystemAddrs(missing) = %v, %v; want none, nil", got, err)
	}
	lo, err := SystemAddrs("lo")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(lo, netip.MustParseAddr("127.0.0.1")) {
		t.Errorf("lo addresses %v lack 127.0.0.1", lo)
	}
}
