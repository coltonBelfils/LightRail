package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/api"
)

const testFQDN = "lenovo-llm.tail27c277.ts.net"

func testGuard() *Guard {
	return &Guard{
		Allowed:  []string{"127.0.0.1:8420", "localhost:8420", "lenovo-llm:8420"},
		Port:     8420,
		Tailnet:  func() []string { return []string{"100.110.248.57:8420", "[fd7a:115c:a1e0::ca4d:f83a]:8420"} },
		MagicDNS: func(context.Context) string { return testFQDN },
	}
}

// target answers like the routes the guard sits in front of. The SSE route
// flushes before writing, and every route tries to send a CORS header.
var target = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Credentials", "true")
	if strings.HasSuffix(r.URL.Path, "/events") {
		w.Header().Set("Content-Type", "text/event-stream")
		w.(http.Flusher).Flush()
		io.WriteString(w, "data: {}\n\n")
		return
	}
	io.WriteString(w, "ok")
})

type route struct {
	name   string
	method string
	path   string
	ct     string
	body   string
}

var routes = []route{
	{"GET", http.MethodGet, "/v1/runs/r1", "", ""},
	{"HEAD", http.MethodHead, "/v1/runs/r1", "", ""},
	{"SSE", http.MethodGet, "/v1/runs/r1/events", "", ""},
	{"empty POST", http.MethodPost, "/v1/runs/r1/cancel", "", ""},
	{"JSON POST", http.MethodPost, "/v1/runs", "application/json", `{"spec":{}}`},
	{"blob PUT", http.MethodPut, "/v1/cas/blobs/af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "application/octet-stream", "bytes"},
	{"archive POST", http.MethodPost, "/v1/cas/archive", "application/zstd", "\x28\xb5\x2f\xfd"},
}

type caller struct {
	name    string
	host    string
	headers map[string]string
	allowed bool
}

var callers = []caller{
	// Refused.
	{"foreign Host", "evil.example:8420", nil, false},
	{"DNS rebinding to our port", "attacker.example:8420", map[string]string{"Origin": "http://attacker.example:8420"}, false},
	{"Host on another port", "127.0.0.1:9999", nil, false},
	{"Host with no port", "127.0.0.1", nil, false},
	{"empty Host", "", nil, false},
	{"foreign Origin", "127.0.0.1:8420", map[string]string{"Origin": "https://evil.example"}, false},
	{"Origin null", "127.0.0.1:8420", map[string]string{"Origin": "null"}, false},
	{"Origin on another port", "127.0.0.1:8420", map[string]string{"Origin": "http://127.0.0.1:3000"}, false},
	{"Origin of the same host over https", "lenovo-llm:8420", map[string]string{"Origin": "https://lenovo-llm"}, false},
	{"cross-site fetch metadata", "127.0.0.1:8420", map[string]string{"Sec-Fetch-Site": "cross-site"}, false},
	{"cross-site, other case", testFQDN + ":8420", map[string]string{"Sec-Fetch-Site": "Cross-Site"}, false},

	// Allowed.
	{"curl", "127.0.0.1:8420", map[string]string{"User-Agent": "curl/8.14.1"}, true},
	{"curl to localhost", "localhost:8420", nil, true},
	{"LAN name", "lenovo-llm:8420", nil, true},
	{"MagicDNS browser", testFQDN + ":8420", map[string]string{
		"Origin": "http://" + testFQDN + ":8420", "Sec-Fetch-Site": "same-origin"}, true},
	{"MagicDNS with trailing dot and capitals", "Lenovo-LLM.tail27c277.ts.net.:8420", nil, true},
	{"tailnet IPv4 literal", "100.110.248.57:8420", map[string]string{
		"Origin": "http://100.110.248.57:8420", "Sec-Fetch-Site": "same-origin"}, true},
	{"tailnet IPv6 literal", "[fd7a:115c:a1e0::ca4d:f83a]:8420", map[string]string{
		"Origin": "http://[FD7A:115C:A1E0::CA4D:F83A]:8420"}, true},
	{"typed URL", "lenovo-llm:8420", map[string]string{"Sec-Fetch-Site": "none"}, true},
}

func TestGuardTable(t *testing.T) {
	h := testGuard().Wrap(target)
	for _, rt := range routes {
		for _, c := range callers {
			t.Run(rt.name+"/"+c.name, func(t *testing.T) {
				req := httptest.NewRequest(rt.method, rt.path, strings.NewReader(rt.body))
				if rt.body == "" {
					req.ContentLength = 0
				}
				req.Host = c.host
				if rt.ct != "" {
					req.Header.Set("Content-Type", rt.ct)
				}
				for k, v := range c.headers {
					req.Header.Set(k, v)
				}
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				res := rec.Result()
				if c.allowed {
					if res.StatusCode != http.StatusOK {
						t.Fatalf("status %d, body %s; want 200", res.StatusCode, rec.Body)
					}
				} else {
					if res.StatusCode != http.StatusForbidden {
						t.Fatalf("status %d; want 403", res.StatusCode)
					}
					assertRefusal(t, rec)
				}
				for k := range res.Header {
					if strings.HasPrefix(k, "Access-Control-") {
						t.Errorf("response carries %s", k)
					}
				}
				if c.allowed && rt.name == "SSE" && !rec.Flushed {
					t.Error("SSE flush did not reach the connection")
				}
			})
		}
	}
}

func assertRefusal(t *testing.T, rec *httptest.ResponseRecorder) {
	t.Helper()
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Errorf("refusal Content-Type %q", ct)
	}
	if rec.Body.Len() == 0 {
		return // HEAD
	}
	var body api.ErrorResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil || body.Error == nil {
		t.Fatalf("refusal body %q: %v", rec.Body, err)
	}
	if body.Error.Code != api.InvalidRequest || body.Error.Message == "" {
		t.Errorf("refusal %+v", body.Error)
	}
}

func TestGuardContentType(t *testing.T) {
	cases := []struct {
		name   string
		method string
		path   string
		ct     string
		body   string
		chunk  bool
		status int
	}{
		{"JSON write", "POST", "/v1/runs", "application/json", "{}", false, 200},
		{"JSON with charset", "POST", "/v1/runs", "application/json; charset=utf-8", "{}", false, 200},
		{"JSON write as a form", "POST", "/v1/runs", "application/x-www-form-urlencoded", "a=b", false, 415},
		{"JSON write as text/plain", "POST", "/v1/runs", "text/plain", "{}", false, 415},
		{"JSON write as multipart", "POST", "/v1/runs", "multipart/form-data; boundary=x", "--x--", false, 415},
		{"JSON write with no type", "POST", "/v1/runs", "", "{}", false, 415},
		{"chunked body with no type", "POST", "/v1/runs", "", "{}", true, 415},
		{"MCP", "POST", "/mcp", "application/json", `{"jsonrpc":"2.0"}`, false, 200},
		{"OpenAI chat", "POST", "/v1/chat/completions", "application/json", "{}", false, 200},
		{"empty POST, no type", "POST", "/v1/runs/r1/cancel", "", "", false, 200},
		{"empty POST, JSON type", "POST", "/v1/queue/pause", "application/json", "", false, 200},
		{"empty POST as a form", "POST", "/v1/runs/r1/promote", "application/x-www-form-urlencoded", "", false, 415},
		{"empty POST, text/plain", "POST", "/v1/queue/resume", "text/plain", "", false, 415},
		{"DELETE", "DELETE", "/v1/bank/b1", "", "", false, 200},
		{"PATCH as text", "PATCH", "/v1/bank/b1", "text/plain", "{}", false, 415},
		{"archive", "POST", "/v1/cas/archive", "application/zstd", "\x28\xb5\x2f\xfd", false, 200},
		{"archive as JSON", "POST", "/v1/cas/archive", "application/json", "{}", false, 415},
		{"archive with no type", "POST", "/v1/cas/archive", "", "\x28\xb5\x2f\xfd", false, 415},
		{"archive as a form", "POST", "/v1/cas/archive", "multipart/form-data; boundary=x", "--x--", false, 415},
		{"blob", "PUT", "/v1/cas/blobs/abc", "application/octet-stream", "raw", false, 200},
		{"blob with no type", "PUT", "/v1/cas/blobs/abc", "", "raw", false, 200},
		{"JSON missing as a GET", "GET", "/v1/runs", "", "", false, 200},
	}
	h := testGuard().Wrap(target)
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			req := httptest.NewRequest(c.method, c.path, strings.NewReader(c.body))
			req.ContentLength = int64(len(c.body))
			if c.chunk {
				req.ContentLength = -1
			}
			req.Host = "127.0.0.1:8420"
			if c.ct != "" {
				req.Header.Set("Content-Type", c.ct)
			}
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != c.status {
				t.Fatalf("status %d, body %s; want %d", rec.Code, rec.Body, c.status)
			}
			if c.status != 200 {
				assertRefusal(t, rec)
			}
		})
	}
}

// A real server: SSE events arrive before the handler returns, through the
// guard's response wrapper.
func TestGuardSSEStreams(t *testing.T) {
	release := make(chan struct{})
	sse := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: first\n\n")
		if err := http.NewResponseController(w).Flush(); err != nil {
			t.Errorf("flush: %v", err)
		}
		<-release
	})
	g := testGuard()
	srv := httptest.NewServer(g.Wrap(sse))
	defer srv.Close()
	defer close(release)
	g.Allowed = append(g.Allowed, srv.Listener.Addr().String())

	res, err := http.Get(srv.URL + "/v1/runs/r1/events")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	buf := make([]byte, len("data: first\n\n"))
	done := make(chan error, 1)
	go func() { _, err := io.ReadFull(res.Body, buf); done <- err }()
	select {
	case err := <-done:
		if err != nil || string(buf) != "data: first\n\n" {
			t.Fatalf("read %q, %v", buf, err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("first event did not arrive while the handler was still running")
	}
}

func TestGuardFollowsLateTailnetAddresses(t *testing.T) {
	var addrs []string
	g := &Guard{Allowed: []string{"127.0.0.1:8420"}, Port: 8420, Tailnet: func() []string { return addrs }}
	h := g.Wrap(target)
	get := func() int {
		req := httptest.NewRequest("GET", "/v1/health", nil)
		req.Host = "100.110.248.57:8420"
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec.Code
	}
	if code := get(); code != 403 {
		t.Fatalf("before bind: %d", code)
	}
	addrs = []string{"100.110.248.57:8420"}
	if code := get(); code != 200 {
		t.Fatalf("after bind: %d", code)
	}
}

func TestBinderHostNames(t *testing.T) {
	b := &Binder{Port: 8420}
	b.record([]netip.Addr{netip.MustParseAddr("127.0.0.1")}, nil)
	if got := b.HostNames(); len(got) != 0 {
		t.Errorf("before Tailscale: %v", got)
	}
	ts := []netip.Addr{netip.MustParseAddr("100.110.248.57"), netip.MustParseAddr("fd7a:115c:a1e0::ca4d:f83a")}
	b.record(ts, ts)
	want := []string{"100.110.248.57:8420", "[fd7a:115c:a1e0::ca4d:f83a]:8420"}
	got := b.HostNames()
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("HostNames = %v, want %v", got, want)
	}
}

func TestMagicDNSCachesAndRetries(t *testing.T) {
	now := time.Unix(1000, 0)
	calls := 0
	answer := ""
	var fail error = errors.New("tailscaled not running")
	m := &MagicDNS{
		Retry: 5 * time.Second,
		Now:   func() time.Time { return now },
		Lookup: func(context.Context) (string, error) {
			calls++
			return answer, fail
		},
	}
	ctx := context.Background()
	if m.Name(ctx) != "" || calls != 1 {
		t.Fatalf("first: calls %d", calls)
	}
	if m.Name(ctx) != "" || calls != 1 {
		t.Fatalf("asked again within Retry: calls %d", calls)
	}
	now = now.Add(5 * time.Second)
	answer, fail = testFQDN+".", nil
	if got := m.Name(ctx); got != testFQDN || calls != 2 {
		t.Fatalf("after Retry: %q, calls %d", got, calls)
	}
	now = now.Add(time.Hour)
	if got := m.Name(ctx); got != testFQDN || calls != 2 {
		t.Fatalf("cached: %q, calls %d", got, calls)
	}
}

func TestOriginHost(t *testing.T) {
	cases := map[string]string{
		"http://lenovo-llm:8420":     "lenovo-llm:8420",
		"http://lenovo-llm":          "lenovo-llm:80",
		"https://lenovo-llm":         "lenovo-llm:443",
		"http://[fd7a::1]:8420":      "[fd7a::1]:8420",
		"null":                       "",
		"file://":                    "",
		"chrome-extension://abcdef":  "",
		"http://u:p@lenovo-llm:8420": "",
		"http://lenovo-llm:8420/x":   "",
	}
	for in, want := range cases {
		got, ok := originHost(in)
		if want == "" {
			if ok {
				t.Errorf("originHost(%q) = %q, want refused", in, got)
			}
			continue
		}
		if !ok || got != want {
			t.Errorf("originHost(%q) = %q %v, want %q", in, got, ok, want)
		}
	}
}
