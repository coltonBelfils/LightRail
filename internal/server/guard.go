// Package server holds lightraild's network surfaces (§11).
package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/netip"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// DefaultRetry is how often Binder looks again for the Tailscale address
// while the interface has none (§11 rule 1).
const DefaultRetry = 5 * time.Second

// ErrWildcard is returned for a bind address that would listen on every
// interface, the Wi-Fi address included.
var ErrWildcard = errors.New("wildcard bind address")

// AddrSource returns the addresses on a named interface. A missing interface
// is not an error: it returns no addresses, as when tailscaled has not
// brought tailscale0 up yet.
type AddrSource func(iface string) ([]netip.Addr, error)

// SystemAddrs reads an interface's addresses from the kernel.
func SystemAddrs(iface string) ([]netip.Addr, error) {
	ifi, err := net.InterfaceByName(iface)
	if err != nil {
		if strings.Contains(err.Error(), "no such network interface") {
			return nil, nil
		}
		return nil, fmt.Errorf("interface %s: %w", iface, err)
	}
	addrs, err := ifi.Addrs()
	if err != nil {
		return nil, fmt.Errorf("addresses of %s: %w", iface, err)
	}
	var out []netip.Addr
	for _, a := range addrs {
		ipn, ok := a.(*net.IPNet)
		if !ok {
			continue
		}
		if ip, ok := netip.AddrFromSlice(ipn.IP); ok {
			out = append(out, ip.Unmap())
		}
	}
	return out, nil
}

// CheckBind refuses an address that is not one specific host address.
func CheckBind(a netip.Addr) error {
	switch {
	case !a.IsValid():
		return fmt.Errorf("invalid bind address")
	case a.IsUnspecified():
		return fmt.Errorf("%w %s: bind 127.0.0.1 and the tailscale0 address instead", ErrWildcard, a)
	case a.IsMulticast():
		return fmt.Errorf("multicast bind address %s", a)
	}
	return nil
}

// usable keeps the addresses a listener can serve clients on: link-local
// addresses are left out, since tailnet peers never use them.
func usable(addrs []netip.Addr) []netip.Addr {
	var out []netip.Addr
	for _, a := range addrs {
		a = a.Unmap()
		if !a.IsValid() || a.IsLinkLocalUnicast() || a.IsUnspecified() || a.IsMulticast() {
			continue
		}
		if !slices.Contains(out, a) {
			out = append(out, a)
		}
	}
	return out
}

// Binder opens lightraild's listeners: one on the loopback address at once,
// and one on each tailscale0 address as soon as the interface has one (§11
// rule 1). It never listens on a wildcard.
type Binder struct {
	Loopback string // server.bind_loopback
	Iface    string // server.bind_tailscale_iface
	Port     int

	Addrs  AddrSource                                          // nil means SystemAddrs
	Listen func(network, address string) (net.Listener, error) // nil means net.Listen
	Retry  time.Duration                                       // 0 means DefaultRetry
	Log    *slog.Logger

	mu    sync.Mutex
	bound []netip.AddrPort
	own   []netip.Addr
}

// Bound returns the addresses listened on so far. guard.go's Host check adds
// the Tailscale ones to allowed_hosts (§11 rule 2).
func (b *Binder) Bound() []netip.AddrPort {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.bound)
}

// Tailscale returns the node's own Tailscale addresses once they are bound.
func (b *Binder) Tailscale() []netip.Addr {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.own)
}

// Run listens on loopback, then on the Tailscale addresses once they exist,
// handing each listener to serve on its own goroutine. It returns an error
// at once for a wildcard or non-loopback loopback address or an unusable
// port, and otherwise runs until ctx ends, then closes every listener.
func (b *Binder) Run(ctx context.Context, serve func(net.Listener)) error {
	lo, err := netip.ParseAddr(b.Loopback)
	if err != nil {
		return fmt.Errorf("server.bind_loopback: %w", err)
	}
	lo = lo.Unmap()
	if err := CheckBind(lo); err != nil {
		return fmt.Errorf("server.bind_loopback: %w", err)
	}
	if !lo.IsLoopback() {
		return fmt.Errorf("server.bind_loopback: %s is not a loopback address", lo)
	}
	if b.Iface == "" {
		return errors.New("server.bind_tailscale_iface is empty")
	}
	if b.Port < 1 || b.Port > 65535 {
		return fmt.Errorf("server.port %d out of range", b.Port)
	}
	addrs := b.Addrs
	if addrs == nil {
		addrs = SystemAddrs
	}
	retry := b.Retry
	if retry <= 0 {
		retry = DefaultRetry
	}
	log := b.Log
	if log == nil {
		log = slog.Default()
	}

	var listeners []net.Listener
	defer func() {
		for _, ln := range listeners {
			ln.Close()
		}
	}()
	ln, err := b.listen(lo)
	if err != nil {
		return err
	}
	listeners = append(listeners, ln)
	b.record([]netip.Addr{lo}, nil)
	go serve(ln)

	t := time.NewTimer(0)
	defer t.Stop()
	waiting := false
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-t.C:
		}
		ts, err := b.tailscale(addrs)
		if err == nil && len(ts) == 0 {
			err = fmt.Errorf("%s has no address yet", b.Iface)
		}
		var lns []net.Listener
		if err == nil {
			lns, err = b.listenAll(ts)
		}
		if err != nil {
			if errors.Is(err, ErrWildcard) {
				return err
			}
			if !waiting {
				log.Warn("serving loopback only until the Tailscale address is up", "iface", b.Iface, "err", err, "retry", retry)
				waiting = true
			}
			t.Reset(retry)
			continue
		}
		listeners = append(listeners, lns...)
		b.record(ts, ts)
		log.Info("listening on the Tailscale address", "iface", b.Iface, "addrs", ts)
		for _, ln := range lns {
			go serve(&ownGuard{Listener: ln, own: ts, log: log})
		}
		break
	}
	<-ctx.Done()
	return nil
}

func (b *Binder) tailscale(addrs AddrSource) ([]netip.Addr, error) {
	raw, err := addrs(b.Iface)
	if err != nil {
		return nil, err
	}
	for _, a := range raw {
		if err := CheckBind(a.Unmap()); errors.Is(err, ErrWildcard) {
			return nil, fmt.Errorf("%s: %w", b.Iface, err)
		}
	}
	return usable(raw), nil
}

// listenAll opens a listener on every address or on none.
func (b *Binder) listenAll(ts []netip.Addr) ([]net.Listener, error) {
	var lns []net.Listener
	for _, a := range ts {
		ln, err := b.listen(a)
		if err != nil {
			for _, l := range lns {
				l.Close()
			}
			return nil, err
		}
		lns = append(lns, ln)
	}
	return lns, nil
}

func (b *Binder) listen(a netip.Addr) (net.Listener, error) {
	if err := CheckBind(a); err != nil {
		return nil, err
	}
	listen := b.Listen
	if listen == nil {
		listen = net.Listen
	}
	ln, err := listen("tcp", net.JoinHostPort(a.String(), strconv.Itoa(b.Port)))
	if err != nil {
		return nil, fmt.Errorf("listen on %s: %w", netip.AddrPortFrom(a, uint16(b.Port)), err)
	}
	return ln, nil
}

func (b *Binder) record(addrs, own []netip.Addr) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, a := range addrs {
		b.bound = append(b.bound, netip.AddrPortFrom(a, uint16(b.Port)))
	}
	if own != nil {
		b.own = own
	}
}

// ownGuard drops connections whose source is the node's own Tailscale
// address. Local tools use 127.0.0.1, so such a connection can only come
// from a sandbox or a misconfigured client (§11 rule 1).
type ownGuard struct {
	net.Listener
	own []netip.Addr
	log *slog.Logger
}

func (g *ownGuard) Accept() (net.Conn, error) {
	for {
		c, err := g.Listener.Accept()
		if err != nil {
			return nil, err
		}
		if src, ok := remoteAddr(c); ok && slices.Contains(g.own, src) {
			g.log.Warn("refused a connection from the node's own Tailscale address", "src", c.RemoteAddr())
			c.Close()
			continue
		}
		return c, nil
	}
}

func remoteAddr(c net.Conn) (netip.Addr, bool) {
	switch a := c.RemoteAddr().(type) {
	case *net.TCPAddr:
		return a.AddrPort().Addr().Unmap(), true
	}
	ap, err := netip.ParseAddrPort(c.RemoteAddr().String())
	if err != nil {
		return netip.Addr{}, false
	}
	return ap.Addr().Unmap(), true
}
