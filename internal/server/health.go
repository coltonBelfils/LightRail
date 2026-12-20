package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// HealthStore is the part of the store /v1/health reads. *store.Store
// implements it.
type HealthStore interface {
	KVFileStats(ctx context.Context) (files int, bytes int64, err error)
	QueueDepth(ctx context.Context) (int, error)
	QueuePauses(ctx context.Context) (map[string]string, error)
}

// Health serves GET /v1/health (§11.1). Every source is optional: one that
// is missing or cannot be read gives null for its fields and a line in
// errors, never a failed request.
type Health struct {
	Proc    string        // "/proc", or a fake tree in tests
	NetRoot string        // "/sys/class/net", or a fake tree in tests
	Sensors llama.Sensors // CPU package and NVMe composite temperatures
	Store   HealthStore   // nil until the store is open
	Model   func() string // the active model's ID, "" when none is loaded
	Now     func() time.Time
}

// HealthReport is the response body. Pointer fields are null when their
// source could not be read; Errors says why, keyed by field.
type HealthReport struct {
	Time   time.Time         `json:"time"`
	Memory MemoryHealth      `json:"memory"`
	Temps  TempHealth        `json:"temps"`
	Model  *string           `json:"active_model"`
	KV     KVHealth          `json:"kv_files"`
	Queue  QueueHealth       `json:"queue"`
	WiFi   WiFiHealth        `json:"wifi"`
	Errors map[string]string `json:"errors,omitempty"`
}

type MemoryHealth struct {
	AvailableMiB *float64 `json:"mem_available_mib"`
	PSISome10    *float64 `json:"psi_some_avg10"`
	PSIFull10    *float64 `json:"psi_full_avg10"`
}

type TempHealth struct {
	CPUPackageC    *float64 `json:"cpu_package_c"`
	NVMeCompositeC *float64 `json:"nvme_composite_c"`
}

type KVHealth struct {
	Files *int   `json:"count"`
	Bytes *int64 `json:"bytes"`
}

type QueueHealth struct {
	Depth  *int     `json:"depth"`
	Paused []string `json:"paused"` // pause reasons; empty while the queue runs
}

type WiFiHealth struct {
	Iface     *string  `json:"iface"`
	OperState *string  `json:"operstate"`    // "up", "down", "dormant", ...
	Quality   *float64 `json:"link_quality"` // /proc/net/wireless link, 0-70 on iwlwifi and ath10k
	SignalDBm *float64 `json:"signal_dbm"`
	NoiseDBm  *float64 `json:"noise_dbm"`
}

func ptr[T any](v T) *T { return &v }

// Read gathers one report.
func (h *Health) Read(ctx context.Context) HealthReport {
	now := time.Now
	if h.Now != nil {
		now = h.Now
	}
	r := HealthReport{Time: now().UTC(), Queue: QueueHealth{Paused: []string{}}}
	fail := func(field string, err error) {
		if r.Errors == nil {
			r.Errors = map[string]string{}
		}
		r.Errors[field] = err.Error()
	}
	proc := h.Proc
	if proc == "" {
		proc = "/proc"
	}

	if v, err := llama.ReadMemAvailable(proc); err != nil {
		fail("memory.mem_available_mib", err)
	} else {
		r.Memory.AvailableMiB = ptr(v)
	}
	if some, full, err := llama.ReadMemoryPressure(proc); err != nil {
		fail("memory.psi", err)
	} else {
		r.Memory.PSISome10, r.Memory.PSIFull10 = ptr(some), ptr(full)
	}

	sensors := h.Sensors
	if sensors.Root == "" {
		sensors.Root = llama.HwmonRoot
	}
	t := sensors.Read()
	if t.CPUOK {
		r.Temps.CPUPackageC = ptr(t.CPUC)
	} else {
		fail("temps.cpu_package_c", t.CPUErr)
	}
	if t.NVMeOK {
		r.Temps.NVMeCompositeC = ptr(t.NVMeC)
	} else {
		fail("temps.nvme_composite_c", t.NVMeErr)
	}

	if h.Model != nil {
		if id := h.Model(); id != "" {
			r.Model = &id
		}
	}

	if h.Store == nil {
		fail("kv_files", errors.New("store not open"))
		fail("queue", errors.New("store not open"))
	} else {
		if n, b, err := h.Store.KVFileStats(ctx); err != nil {
			fail("kv_files", err)
		} else {
			r.KV = KVHealth{Files: ptr(n), Bytes: ptr(b)}
		}
		if n, err := h.Store.QueueDepth(ctx); err != nil {
			fail("queue.depth", err)
		} else {
			r.Queue.Depth = ptr(n)
		}
		if p, err := h.Store.QueuePauses(ctx); err != nil {
			fail("queue.paused", err)
		} else {
			for reason := range p {
				r.Queue.Paused = append(r.Queue.Paused, reason)
			}
			sort.Strings(r.Queue.Paused)
		}
	}

	netRoot := h.NetRoot
	if netRoot == "" {
		netRoot = "/sys/class/net"
	}
	r.WiFi = readWiFi(proc, netRoot, fail)
	return r
}

// readWiFi finds the wireless interface (the one with a wireless directory
// in sysfs) and reads its state and /proc/net/wireless line.
func readWiFi(proc, netRoot string, fail func(string, error)) WiFiHealth {
	var w WiFiHealth
	ents, err := os.ReadDir(netRoot)
	if err != nil {
		fail("wifi", err)
		return w
	}
	iface := ""
	for _, e := range ents {
		if fi, err := os.Stat(filepath.Join(netRoot, e.Name(), "wireless")); err == nil && fi.IsDir() {
			iface = e.Name()
			break
		}
	}
	if iface == "" {
		fail("wifi", fmt.Errorf("no wireless interface in %s", netRoot))
		return w
	}
	w.Iface = &iface
	if b, err := os.ReadFile(filepath.Join(netRoot, iface, "operstate")); err != nil {
		fail("wifi.operstate", err)
	} else {
		w.OperState = ptr(strings.TrimSpace(string(b)))
	}
	q, s, n, err := wirelessLine(filepath.Join(proc, "net", "wireless"), iface)
	if err != nil {
		fail("wifi.signal", err)
		return w
	}
	w.Quality, w.SignalDBm = &q, &s
	if n > -256 { // -256 means the driver does not report noise
		w.NoiseDBm = &n
	}
	return w
}

// wirelessLine parses one interface's line of /proc/net/wireless:
//
//	wlp107s0: 0000   52.  -58.  -256        0      0      0      0  14644        0
func wirelessLine(path, iface string) (quality, signal, noise float64, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, 0, 0, err
	}
	for _, line := range strings.Split(string(b), "\n") {
		name, rest, ok := strings.Cut(strings.TrimSpace(line), ":")
		if !ok || name != iface {
			continue
		}
		f := strings.Fields(rest)
		if len(f) < 4 {
			return 0, 0, 0, fmt.Errorf("%s: short line %q", path, line)
		}
		var v [3]float64
		for i := range v {
			if v[i], err = strconv.ParseFloat(strings.TrimSuffix(f[i+1], "."), 64); err != nil {
				return 0, 0, 0, fmt.Errorf("%s: %q: %w", path, line, err)
			}
		}
		return v[0], v[1], v[2], nil
	}
	return 0, 0, 0, fmt.Errorf("%s has no line for %s (not associated?)", path, iface)
}

func (h *Health) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
	defer cancel()
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	enc.Encode(h.Read(ctx))
}
