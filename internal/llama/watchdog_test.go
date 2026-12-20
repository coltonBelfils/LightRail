package llama

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/config"
)

// fakeHost writes /proc/meminfo, /proc/pressure/memory and the two cgroup
// files the probe reads.
type fakeHost struct {
	t                *testing.T
	proc, unit, llam string
}

func newFakeHost(t *testing.T) *fakeHost {
	root := t.TempDir()
	h := &fakeHost{t: t, proc: filepath.Join(root, "proc"), unit: filepath.Join(root, "unit"), llam: filepath.Join(root, "unit", "llama")}
	for _, d := range []string{filepath.Join(h.proc, "pressure"), h.llam} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	h.set(1300, 0, 0, 0, 0)
	return h
}

func (h *fakeHost) write(path, s string) {
	if err := os.WriteFile(path, []byte(s), 0o644); err != nil {
		h.t.Fatal(err)
	}
}

func (h *fakeHost) set(availMiB int, some, full float64, swap, faults int64) {
	h.write(filepath.Join(h.proc, "meminfo"), fmt.Sprintf("MemTotal:       16123456 kB\nMemFree:          200000 kB\nMemAvailable:   %8d kB\nBuffers:           1234 kB\n", availMiB*1024))
	h.write(filepath.Join(h.proc, "pressure", "memory"), fmt.Sprintf("some avg10=%.2f avg60=0.00 avg300=0.00 total=123\nfull avg10=%.2f avg60=0.00 avg300=0.00 total=45\n", some, full))
	h.write(filepath.Join(h.unit, "memory.swap.current"), fmt.Sprint(swap, "\n"))
	h.write(filepath.Join(h.llam, "memory.stat"), fmt.Sprintf("anon 14000000000\nfile 200000000\npgfault 1000\npgmajfault %d\n", faults))
}

func (h *fakeHost) probe() MemProbe { return MemProbe{Proc: h.proc, Unit: h.unit, Llama: h.llam} }

func TestProbeReadsTheFiles(t *testing.T) {
	h := newFakeHost(t)
	h.set(1325, 1.5, 0.18, 0, 3)
	s, err := h.probe().Read(time.Unix(10, 0))
	if err != nil {
		t.Fatal(err)
	}
	if s.MemAvailableMiB != 1325 || s.PSISome10 != 1.5 || s.PSIFull10 != 0.18 || s.UnitSwapBytes != 0 || s.LlamaMajFaults != 3 {
		t.Errorf("got %+v", s)
	}
	for name, path := range map[string]string{
		"meminfo":  filepath.Join(h.proc, "meminfo"),
		"pressure": filepath.Join(h.proc, "pressure", "memory"),
		"swap":     filepath.Join(h.unit, "memory.swap.current"),
		"stat":     filepath.Join(h.llam, "memory.stat"),
	} {
		h.set(1325, 1.5, 0.18, 0, 3)
		os.Remove(path)
		if _, err := h.probe().Read(time.Unix(10, 0)); err == nil {
			t.Errorf("missing %s was accepted", name)
		}
	}
	h.set(1325, 1.5, 0.18, 0, 3)
	h.write(filepath.Join(h.proc, "pressure", "memory"), "some avg10=1.00 avg60=0 avg300=0 total=1\n")
	if _, err := h.probe().Read(time.Unix(10, 0)); err == nil || !strings.Contains(err.Error(), "psi=1") {
		t.Errorf("no full line: %v", err)
	}
}

// sample is a quiet host with the given MemAvailable, at second n.
func sample(n int, avail float64) MemSample {
	return MemSample{At: time.Unix(int64(n), 0), MemAvailableMiB: avail}
}

func observe(t *testing.T, w *MemoryWatchdog, s MemSample, running bool) MemState {
	t.Helper()
	st, err := w.Observe(s, running)
	if err != nil {
		t.Fatal(err)
	}
	return st
}

func TestStartThreshold(t *testing.T) {
	w := &MemoryWatchdog{Limits: DefaultMemLimits}
	if st := observe(t, w, sample(0, 1068), false); !st.MayStart {
		t.Error("1,068 MiB: start refused")
	}
	if st := observe(t, w, sample(2, 1067), false); st.MayStart {
		t.Error("1,067 MiB: start allowed")
	}
	s := sample(4, 1300)
	s.PSISome10 = 10
	if st := observe(t, w, s, false); !st.MayStart {
		t.Error("PSI some 10: start refused")
	}
	s = sample(6, 1300)
	s.PSISome10 = 10.01
	if st := observe(t, w, s, false); st.MayStart {
		t.Error("PSI some 10.01: start allowed")
	}
}

func TestKillThresholds(t *testing.T) {
	cases := []struct {
		name string
		s    MemSample
		kill bool
	}{
		{"300 MiB", sample(0, 300), false},
		{"299 MiB", sample(0, 299), true},
		{"PSI full 10", MemSample{At: time.Unix(0, 0), MemAvailableMiB: 900, PSIFull10: 10}, false},
		{"PSI full 10.5", MemSample{At: time.Unix(0, 0), MemAvailableMiB: 900, PSIFull10: 10.5}, true},
	}
	for _, c := range cases {
		w := &MemoryWatchdog{Limits: DefaultMemLimits}
		st := observe(t, w, c.s, true)
		if st.Kill != c.kill {
			t.Errorf("%s: kill = %v", c.name, st.Kill)
		}
		if c.kill && (len(st.Events) != 1 || !strings.Contains(st.Events[0], KillReason)) {
			t.Errorf("%s: events %q", c.name, st.Events)
		}
		// With no sandbox running there is nothing to kill.
		w = &MemoryWatchdog{Limits: DefaultMemLimits}
		if st := observe(t, w, c.s, false); st.Kill {
			t.Errorf("%s: kill with no sandbox running", c.name)
		}
	}
	if KillReason != "killed: host low on memory" {
		t.Errorf("KillReason is %q", KillReason)
	}
}

func TestSustainedMajorFaultsKill(t *testing.T) {
	w := &MemoryWatchdog{Limits: DefaultMemLimits}
	faults := int64(1000)
	var st MemState
	// 300 faults per 2 s is 150 a second: thrashing, once it lasts 10 s.
	for n := 0; n <= 8; n += 2 {
		s := sample(n, 900)
		s.LlamaMajFaults = faults
		faults += 300
		if st = observe(t, w, s, true); st.Kill {
			t.Fatalf("killed after %d s", n)
		}
	}
	s := sample(10, 900)
	s.LlamaMajFaults = faults
	if st = observe(t, w, s, true); !st.Kill || !st.Thrashing || st.MayStart {
		t.Fatalf("10 s of thrashing: %+v", st)
	}
	// One quiet interval ends it.
	s = sample(12, 900)
	s.LlamaMajFaults = faults + 10
	if st = observe(t, w, s, true); st.Kill || st.Thrashing {
		t.Fatalf("quiet again: %+v", st)
	}
	// A burst shorter than 10 s does not kill.
	w = &MemoryWatchdog{Limits: DefaultMemLimits}
	for n, f := range []int64{0, 400, 800, 800, 800} {
		s := sample(2*n, 900)
		s.LlamaMajFaults = f
		if st = observe(t, w, s, true); st.Kill {
			t.Fatalf("a 4 s burst killed at %d s", 2*n)
		}
	}
	// A counter that restarts (a new llama-server) is not a negative rate.
	s = sample(20, 900)
	if st = observe(t, w, s, true); st.Kill || st.Thrashing {
		t.Fatalf("counter reset: %+v", st)
	}
}

func TestBlockedStartsWarnOnce(t *testing.T) {
	w := &MemoryWatchdog{Limits: DefaultMemLimits}
	var events []string
	for n := 0; n <= 70; n += 2 {
		events = append(events, observe(t, w, sample(n, 900), false).Events...)
	}
	if len(events) != 1 || !strings.Contains(events[0], "no longer fits") {
		t.Fatalf("events %q", events)
	}
	// A running sandbox explains blocked starts, so it resets the clock.
	w = &MemoryWatchdog{Limits: DefaultMemLimits}
	events = nil
	for n := 0; n <= 70; n += 2 {
		events = append(events, observe(t, w, sample(n, 900), n%20 == 0).Events...)
	}
	if len(events) != 0 {
		t.Fatalf("with a sandbox now and then: %q", events)
	}
}

func TestSwapInTheUnitWarns(t *testing.T) {
	w := &MemoryWatchdog{Limits: DefaultMemLimits}
	s := sample(0, 1300)
	s.UnitSwapBytes = 4096
	if st := observe(t, w, s, false); len(st.Events) != 1 || !strings.Contains(st.Events[0], "MemorySwapMax=0") {
		t.Fatalf("events %q", st.Events)
	}
	s.At = s.At.Add(2 * time.Second)
	if st := observe(t, w, s, false); len(st.Events) != 0 {
		t.Fatalf("warned twice: %q", st.Events)
	}
}

func TestSamplesMustMoveForward(t *testing.T) {
	w := &MemoryWatchdog{Limits: DefaultMemLimits}
	observe(t, w, sample(4, 1300), false)
	if _, err := w.Observe(sample(4, 1300), false); err == nil {
		t.Error("a repeated time was accepted")
	}
}

func TestMemLimitsFromConfig(t *testing.T) {
	c := config.Default()
	if got := MemLimitsFrom(c.Watchdog, c.Sandbox.DefaultMemMiB); got != DefaultMemLimits {
		t.Errorf("got %+v", got)
	}
}
