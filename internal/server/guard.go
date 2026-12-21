// Package server holds lightraild's network surfaces (§11).
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/coltonBelfils/lightrail/internal/api"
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

// HostNames returns the Tailscale addresses as they appear in a Host header,
// for example 100.110.248.57:8420 and [fd7a:115c:a1e0::1]:8420.
func (b *Binder) HostNames() []string {
	var out []string
	for _, a := range b.Tailscale() {
		out = append(out, netip.AddrPortFrom(a, uint16(b.Port)).String())
	}
	return out
}

// MagicDNS finds the node's Tailscale MagicDNS name (for example
// lenovo-llm.tail27c277.ts.net) and caches it once found. Until tailscaled
// answers it reports none, asking again at most every Retry.
type MagicDNS struct {
	Lookup func(ctx context.Context) (string, error) // nil means TailscaleStatusName
	Retry  time.Duration                             // 0 means DefaultRetry
	Now    func() time.Time

	mu    sync.Mutex
	name  string
	tried time.Time
}

// Name returns the cached name, or "" while it is not known.
func (m *MagicDNS) Name(ctx context.Context) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.name != "" {
		return m.name
	}
	now := time.Now
	if m.Now != nil {
		now = m.Now
	}
	retry := m.Retry
	if retry <= 0 {
		retry = DefaultRetry
	}
	if !m.tried.IsZero() && now().Sub(m.tried) < retry {
		return ""
	}
	m.tried = now()
	lookup := m.Lookup
	if lookup == nil {
		lookup = TailscaleStatusName
	}
	name, err := lookup(ctx)
	if err == nil {
		m.name = normalHost(name)
	}
	return m.name
}

// TailscaleStatusName reads Self.DNSName from `tailscale status --json`. It
// returns "" without error when MagicDNS is off.
func TailscaleStatusName(ctx context.Context) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "tailscale", "status", "--json").Output()
	if err != nil {
		return "", fmt.Errorf("tailscale status: %w", err)
	}
	var st struct {
		BackendState   string
		Self           struct{ DNSName string }
		CurrentTailnet *struct{ MagicDNSEnabled bool }
	}
	if err := json.Unmarshal(out, &st); err != nil {
		return "", fmt.Errorf("tailscale status: %w", err)
	}
	if st.BackendState != "Running" {
		return "", fmt.Errorf("tailscale is %s", st.BackendState)
	}
	if st.CurrentTailnet != nil && !st.CurrentTailnet.MagicDNSEnabled {
		return "", nil
	}
	return strings.TrimSuffix(st.Self.DNSName, "."), nil
}

// Guard blocks cross-site browser requests on every route (§11 rule 2):
//   - Host must be in allowed_hosts, the bound Tailscale addresses, or the
//     MagicDNS name, each with the server port;
//   - an Origin header, if present, must name one of those hosts;
//   - Sec-Fetch-Site: cross-site is refused;
//   - no Access-Control-* header ever leaves;
//   - writes with a body must say application/json, and archive uploads
//     application/zstd.
//
// curl sends neither Origin nor Sec-Fetch-Site, so only its Host is checked.
type Guard struct {
	Allowed  []string                     // server.allowed_hosts, host:port each
	Port     int                          // server.port, for the Tailscale and MagicDNS entries
	Tailnet  func() []string              // the bound Tailscale host:port strings; may be nil
	MagicDNS func(context.Context) string // the node's MagicDNS name; may be nil
	Log      *slog.Logger
}

// Wrap returns h behind the guard.
func (g *Guard) Wrap(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if status, msg := g.check(r); status != 0 {
			if g.Log != nil {
				g.Log.Warn("refused a request", "reason", msg, "method", r.Method, "path", r.URL.Path,
					"host", r.Host, "origin", r.Header.Get("Origin"), "remote", r.RemoteAddr)
			}
			writeRefusal(w, status, msg)
			return
		}
		h.ServeHTTP(&noCORS{ResponseWriter: w}, r)
	})
}

func (g *Guard) allowed(ctx context.Context, host string) bool {
	host = normalHostPort(host)
	if host == "" {
		return false
	}
	for _, a := range g.Allowed {
		if normalHostPort(a) == host {
			return true
		}
	}
	if g.Tailnet != nil {
		for _, a := range g.Tailnet() {
			if normalHostPort(a) == host {
				return true
			}
		}
	}
	if g.MagicDNS != nil {
		if name := g.MagicDNS(ctx); name != "" &&
			normalHostPort(net.JoinHostPort(name, strconv.Itoa(g.Port))) == host {
			return true
		}
	}
	return false
}

// check returns 0 for a request the guard lets through, or the refusal's
// status and reason.
func (g *Guard) check(r *http.Request) (int, string) {
	ctx := r.Context()
	if !g.allowed(ctx, r.Host) {
		return http.StatusForbidden, fmt.Sprintf("host %q is not in allowed_hosts", r.Host)
	}
	if v := r.Header.Values("Origin"); len(v) > 0 {
		if len(v) > 1 {
			return http.StatusForbidden, "more than one Origin header"
		}
		host, ok := originHost(v[0])
		if !ok || !g.allowed(ctx, host) {
			return http.StatusForbidden, fmt.Sprintf("origin %q is not this server", v[0])
		}
	}
	if strings.EqualFold(strings.TrimSpace(r.Header.Get("Sec-Fetch-Site")), "cross-site") {
		return http.StatusForbidden, "cross-site request"
	}
	return checkContentType(r)
}

// archiveUpload says whether a request carries a tar.zst (§2.2).
func archiveUpload(r *http.Request) bool {
	return r.Method == http.MethodPost && r.URL.Path == "/v1/cas/archive"
}

// blobUpload says whether a request carries one raw CAS blob. Its body is
// whatever the file holds, so it has no content type to require; PUT is not
// a method a cross-site page can send without a preflight, which the
// Origin check refuses.
func blobUpload(r *http.Request) bool {
	return r.Method == http.MethodPut && strings.HasPrefix(r.URL.Path, "/v1/cas/blobs/")
}

func checkContentType(r *http.Request) (int, string) {
	switch r.Method {
	case http.MethodGet, http.MethodHead, http.MethodOptions:
		return 0, ""
	}
	if blobUpload(r) {
		return 0, ""
	}
	want := "application/json"
	if archiveUpload(r) {
		want = "application/zstd"
	}
	ct := r.Header.Get("Content-Type")
	hasBody := r.ContentLength != 0 // -1 means unknown, as with chunked bodies
	if ct == "" {
		if hasBody || want != "application/json" {
			return http.StatusUnsupportedMediaType, fmt.Sprintf("Content-Type must be %s", want)
		}
		return 0, "" // an empty-body POST such as /cancel
	}
	mt, _, err := mime.ParseMediaType(ct)
	if err != nil || mt != want {
		return http.StatusUnsupportedMediaType, fmt.Sprintf("Content-Type must be %s, not %q", want, ct)
	}
	return 0, ""
}

func writeRefusal(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(api.ErrorResponse{Error: &api.Error{Code: api.InvalidRequest, Message: msg}})
}

// originHost returns the host:port an Origin names, with the scheme's
// default port filled in.
func originHost(origin string) (string, bool) {
	u, err := url.Parse(origin)
	if err != nil || u.Host == "" || u.User != nil || (u.Path != "" && u.Path != "/") || u.RawQuery != "" {
		return "", false
	}
	port := u.Port()
	switch u.Scheme {
	case "http":
		if port == "" {
			port = "80"
		}
	case "https":
		if port == "" {
			port = "443"
		}
	default:
		return "", false // "null" and other schemes
	}
	return net.JoinHostPort(u.Hostname(), port), true
}

// normalHostPort lower-cases a host:port, drops a trailing dot from the
// name and writes IP literals in their canonical form. A missing port is
// port 80, as a browser would send for a plain http URL.
func normalHostPort(hp string) string {
	host, port, err := net.SplitHostPort(hp)
	if err != nil {
		host, port = hp, "80"
		if strings.HasPrefix(host, "[") && strings.HasSuffix(host, "]") {
			host = host[1 : len(host)-1]
		}
	}
	if host == "" || port == "" {
		return ""
	}
	return net.JoinHostPort(normalHost(host), port)
}

func normalHost(h string) string {
	if a, err := netip.ParseAddr(h); err == nil {
		return a.Unmap().String()
	}
	return strings.TrimSuffix(strings.ToLower(h), ".")
}

// noCORS removes every Access-Control-* header a handler sets, so no
// browser is ever told it may read a response cross-site. It keeps
// http.Flusher working for SSE.
type noCORS struct {
	http.ResponseWriter
	wrote bool
}

func (n *noCORS) strip() {
	if n.wrote {
		return
	}
	n.wrote = true
	h := n.ResponseWriter.Header()
	for k := range h {
		if strings.HasPrefix(k, "Access-Control-") {
			delete(h, k)
		}
	}
}

func (n *noCORS) WriteHeader(code int) {
	n.strip()
	n.ResponseWriter.WriteHeader(code)
}

func (n *noCORS) Write(p []byte) (int, error) {
	n.strip()
	return n.ResponseWriter.Write(p)
}

func (n *noCORS) Flush() {
	n.strip()
	if f, ok := n.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// Unwrap lets http.ResponseController reach the underlying writer.
func (n *noCORS) Unwrap() http.ResponseWriter { return n.ResponseWriter }
