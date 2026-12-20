package server

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

func writeTree(t *testing.T, root string, files map[string]string) {
	t.Helper()
	for name, body := range files {
		p := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// fullTree is a fake /proc, /sys/class/hwmon and /sys/class/net with every
// sensor present, shaped like lenovo-llm's.
func fullTree(t *testing.T) (proc, hwmon, net string) {
	root := t.TempDir()
	proc, hwmon, net = filepath.Join(root, "proc"), filepath.Join(root, "hwmon"), filepath.Join(root, "net")
	writeTree(t, proc, map[string]string{
		"meminfo":         "MemTotal:       16123456 kB\nMemFree:          200000 kB\nMemAvailable:    1635328 kB\n",
		"pressure/memory": "some avg10=1.25 avg60=0.40 avg300=0.52 total=120331080\nfull avg10=0.50 avg60=0.00 avg300=0.52 total=118287009\n",
		"net/wireless": "Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE\n" +
			" face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22\n" +
			"wlp107s0: 0000   52.  -58.  -256        0      0      0      0  14644        0\n",
	})
	writeTree(t, hwmon, map[string]string{
		"hwmon0/name":        "acpitz\n",
		"hwmon0/temp1_input": "28000\n",
		"hwmon3/name":        "coretemp\n",
		"hwmon3/temp1_label": "Package id 0\n",
		"hwmon3/temp1_input": "61000\n",
		"hwmon3/temp2_label": "Core 0\n",
		"hwmon3/temp2_input": "59000\n",
		"hwmon1/name":        "nvme\n",
		"hwmon1/temp1_label": "Composite\n",
		"hwmon1/temp1_input": "38850\n",
	})
	writeTree(t, net, map[string]string{
		"lo/operstate":               "unknown\n",
		"tailscale0/operstate":       "unknown\n",
		"wlp107s0/operstate":         "up\n",
		"wlp107s0/wireless/.present": "",
	})
	return proc, hwmon, net
}

type fakeStore struct {
	files  int
	bytes  int64
	depth  int
	pauses map[string]string
	err    error
}

func (f *fakeStore) KVFileStats(context.Context) (int, int64, error) { return f.files, f.bytes, f.err }
func (f *fakeStore) QueueDepth(context.Context) (int, error)         { return f.depth, f.err }
func (f *fakeStore) QueuePauses(context.Context) (map[string]string, error) {
	return f.pauses, f.err
}

var t0 = time.Date(2026, 12, 20, 3, 0, 0, 0, time.UTC)

func get(t *testing.T, h http.Handler, method, path string) (*httptest.ResponseRecorder, map[string]any) {
	t.Helper()
	req := httptest.NewRequest(method, path, nil)
	req.Host = "127.0.0.1:8420"
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	var body map[string]any
	if rec.Body.Len() > 0 {
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatalf("%s %s: body %q: %v", method, path, rec.Body, err)
		}
	}
	return rec, body
}

func TestHealthEveryField(t *testing.T) {
	proc, hwmon, net := fullTree(t)
	h := &Health{
		Proc: proc, NetRoot: net, Sensors: llama.Sensors{Root: hwmon},
		Store: &fakeStore{files: 3, bytes: 123456789, depth: 2, pauses: map[string]string{"maintenance": "apt", "manual": "lr queue pause"}},
		Model: func() string { return "qwen3-coder-30b-iq3xxs" },
		Now:   func() time.Time { return t0 },
	}
	rec, body := get(t, NewHandler(testGuard(), h, nil), "GET", "/v1/health")
	if rec.Code != 200 || rec.Header().Get("Content-Type") != "application/json" {
		t.Fatalf("status %d, type %q", rec.Code, rec.Header().Get("Content-Type"))
	}
	want := map[string]any{
		"time": "2026-12-20T03:00:00Z",
		"memory": map[string]any{
			"mem_available_mib": 1597.0, "psi_some_avg10": 1.25, "psi_full_avg10": 0.5,
		},
		"temps":        map[string]any{"cpu_package_c": 61.0, "nvme_composite_c": 38.85},
		"active_model": "qwen3-coder-30b-iq3xxs",
		"kv_files":     map[string]any{"count": 3.0, "bytes": 123456789.0},
		"queue":        map[string]any{"depth": 2.0, "paused": []any{"maintenance", "manual"}},
		"wifi": map[string]any{
			"iface": "wlp107s0", "operstate": "up", "link_quality": 52.0, "signal_dbm": -58.0, "noise_dbm": nil,
		},
	}
	if !reflect.DeepEqual(body, want) {
		got, _ := json.MarshalIndent(body, "", "  ")
		w, _ := json.MarshalIndent(want, "", "  ")
		t.Errorf("body\n%s\nwant\n%s", got, w)
	}
}

func TestHealthMissingSensorsAreNull(t *testing.T) {
	empty := t.TempDir()
	h := &Health{Proc: filepath.Join(empty, "proc"), NetRoot: filepath.Join(empty, "net"),
		Sensors: llama.Sensors{Root: filepath.Join(empty, "hwmon")}}
	rec, body := get(t, NewHandler(testGuard(), h, nil), "GET", "/v1/health")
	if rec.Code != 200 {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	for _, path := range []string{
		"memory.mem_available_mib", "memory.psi_some_avg10", "memory.psi_full_avg10",
		"temps.cpu_package_c", "temps.nvme_composite_c", "active_model",
		"kv_files.count", "kv_files.bytes", "queue.depth",
		"wifi.iface", "wifi.operstate", "wifi.link_quality", "wifi.signal_dbm", "wifi.noise_dbm",
	} {
		v, present := lookup(body, path)
		if !present {
			t.Errorf("%s missing from the body", path)
		} else if v != nil {
			t.Errorf("%s = %v, want null", path, v)
		}
	}
	if p, _ := lookup(body, "queue.paused"); !reflect.DeepEqual(p, []any{}) {
		t.Errorf("queue.paused = %#v, want []", p)
	}
	errs, _ := body["errors"].(map[string]any)
	var keys []string
	for k := range errs {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	want := []string{"kv_files", "memory.mem_available_mib", "memory.psi", "queue", "temps.cpu_package_c", "temps.nvme_composite_c", "wifi"}
	if !reflect.DeepEqual(keys, want) {
		t.Errorf("errors keys %v, want %v", keys, want)
	}
}

// Wi-Fi up but not associated, a store that fails, and one temperature gone.
func TestHealthPartial(t *testing.T) {
	proc, hwmon, net := fullTree(t)
	writeTree(t, proc, map[string]string{"net/wireless": "Inter-| sta-|   Quality        |\n face | tus | link level noise |\n"})
	writeTree(t, net, map[string]string{"wlp107s0/operstate": "dormant\n"})
	os.RemoveAll(filepath.Join(hwmon, "hwmon1"))
	h := &Health{Proc: proc, NetRoot: net, Sensors: llama.Sensors{Root: hwmon},
		Store: &fakeStore{err: errors.New("database is locked")}}
	r := h.Read(context.Background())
	if r.WiFi.Iface == nil || *r.WiFi.Iface != "wlp107s0" || r.WiFi.OperState == nil || *r.WiFi.OperState != "dormant" || r.WiFi.SignalDBm != nil {
		t.Errorf("wifi %+v", r.WiFi)
	}
	if r.Temps.CPUPackageC == nil || *r.Temps.CPUPackageC != 61 || r.Temps.NVMeCompositeC != nil {
		t.Errorf("temps %+v", r.Temps)
	}
	if r.KV.Files != nil || r.Queue.Depth != nil || !strings.Contains(r.Errors["queue.depth"], "locked") {
		t.Errorf("store fields %+v %+v errors %v", r.KV, r.Queue, r.Errors)
	}
	if r.Memory.AvailableMiB == nil {
		t.Error("memory lost when other sources failed")
	}
}

func TestWirelessNoise(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "wireless")
	os.WriteFile(p, []byte("hdr\nhdr\n  wlan0: 0000   70.  -40.  -95.  0 0 0 0 0 0\n"), 0o644)
	q, s, n, err := wirelessLine(p, "wlan0")
	if err != nil || q != 70 || s != -40 || n != -95 {
		t.Errorf("got %v %v %v %v", q, s, n, err)
	}
	if _, _, _, err := wirelessLine(p, "wlp107s0"); err == nil {
		t.Error("missing interface gave no error")
	}
}

func TestOnlyHealthIsServed(t *testing.T) {
	proc, hwmon, net := fullTree(t)
	h := NewHandler(testGuard(), &Health{Proc: proc, NetRoot: net, Sensors: llama.Sensors{Root: hwmon}}, nil)
	if rec, _ := get(t, h, "HEAD", "/v1/health"); rec.Code != 200 {
		t.Errorf("HEAD /v1/health: %d", rec.Code)
	}
	for _, c := range []struct{ method, path string }{
		{"GET", "/"}, {"GET", "/v1/runs"}, {"GET", "/v1/health/"}, {"GET", "/v1/healthz"},
		{"GET", "/mcp"}, {"GET", "/v1/models"}, {"GET", "/dashboard"}, {"POST", "/v1/runs/r1/cancel"},
	} {
		rec, body := get(t, h, c.method, c.path)
		if rec.Code != 404 {
			t.Errorf("%s %s: %d, want 404", c.method, c.path, rec.Code)
		}
		if e, _ := body["error"].(map[string]any); e["code"] != "invalid_request" {
			t.Errorf("%s %s: body %v", c.method, c.path, body)
		}
	}
	for _, m := range []string{"POST", "PUT", "DELETE"} {
		rec, _ := get(t, h, m, "/v1/health")
		if rec.Code != 405 || rec.Header().Get("Allow") != "GET, HEAD" {
			t.Errorf("%s /v1/health: %d, Allow %q", m, rec.Code, rec.Header().Get("Allow"))
		}
	}
	// The guard is in front: a foreign Host never reaches the route.
	req := httptest.NewRequest("GET", "/v1/health", nil)
	req.Host = "evil.example:8420"
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != 403 {
		t.Errorf("foreign Host: %d", rec.Code)
	}
}

func lookup(m map[string]any, path string) (any, bool) {
	var cur any = m
	for _, k := range strings.Split(path, ".") {
		mm, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		if cur, ok = mm[k]; !ok {
			return nil, false
		}
	}
	return cur, true
}
