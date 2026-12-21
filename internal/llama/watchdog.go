package llama

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/coltonBelfils/lightrail/internal/config"
)

// MemProbe reads what the memory watchdog judges (§9.4). Host-wide vmstat
// swap counters are left out on purpose: they reflect system.slice paging.
type MemProbe struct {
	Proc  string // "/proc", or a fake tree in tests
	Unit  string // the lightraild.service cgroup
	Llama string // its llama/ child
}

// MemSample is one reading.
type MemSample struct {
	At              time.Time
	MemAvailableMiB float64
	PSISome10       float64 // /proc/pressure/memory "some" avg10
	PSIFull10       float64 // "full" avg10
	UnitSwapBytes   int64   // lightraild.service memory.swap.current
	LlamaMajFaults  int64   // llama/ memory.stat pgmajfault, cumulative
}

// Read takes one sample. MemAvailable and PSI are required; the cgroup files
// are too, because without them thrashing in llama/ would go unseen.
func (p MemProbe) Read(now time.Time) (MemSample, error) {
	s := MemSample{At: now}
	var err error
	if s.MemAvailableMiB, err = memAvailableMiB(filepath.Join(p.Proc, "meminfo")); err != nil {
		return s, err
	}
	if s.PSISome10, s.PSIFull10, err = memoryPressure(filepath.Join(p.Proc, "pressure", "memory")); err != nil {
		return s, fmt.Errorf("%w (add psi=1 to /etc/kernel/cmdline if the file is missing, §9.4)", err)
	}
	if s.UnitSwapBytes, err = readInt(filepath.Join(p.Unit, "memory.swap.current")); err != nil {
		return s, err
	}
	stat, err := readKeyed(filepath.Join(p.Llama, "memory.stat"))
	if err != nil {
		return s, err
	}
	s.LlamaMajFaults = stat["pgmajfault"]
	return s, nil
}

// ReadMemAvailable returns MemAvailable from proc's meminfo, in MiB.
func ReadMemAvailable(proc string) (float64, error) {
	return memAvailableMiB(filepath.Join(proc, "meminfo"))
}

// ReadMemoryPressure returns the "some" and "full" avg10 values from proc's
// pressure/memory.
func ReadMemoryPressure(proc string) (some, full float64, err error) {
	return memoryPressure(filepath.Join(proc, "pressure", "memory"))
}

func memAvailableMiB(path string) (float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if rest, ok := strings.CutPrefix(sc.Text(), "MemAvailable:"); ok {
			kb, err := strconv.ParseInt(strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(rest), "kB")), 10, 64)
			if err != nil {
				return 0, fmt.Errorf("%s: %q: %w", path, sc.Text(), err)
			}
			return float64(kb) / 1024, nil
		}
	}
	if err := sc.Err(); err != nil {
		return 0, err
	}
	return 0, fmt.Errorf("%s has no MemAvailable", path)
}

// memoryPressure reads "some avg10=…" and "full avg10=…".
func memoryPressure(path string) (some, full float64, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, 0, err
	}
	found := 0
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		kind, fields, _ := strings.Cut(line, " ")
		for _, f := range strings.Fields(fields) {
			v, ok := strings.CutPrefix(f, "avg10=")
			if !ok {
				continue
			}
			n, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return 0, 0, fmt.Errorf("%s: %q: %w", path, line, err)
			}
			switch kind {
			case "some":
				some, found = n, found|1
			case "full":
				full, found = n, found|2
			}
		}
	}
	if found != 3 {
		return 0, 0, fmt.Errorf("%s lacks a some or full avg10", path)
	}
	return some, full, nil
}

func readInt(path string) (int64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	return strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
}

func readKeyed(path string) (map[string]int64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	m := map[string]int64{}
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		k, v, ok := strings.Cut(line, " ")
		if !ok {
			continue
		}
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("%s: %q: %w", path, line, err)
		}
		m[k] = n
	}
	return m, nil
}

// MemLimits are §9.4's thresholds. They follow the budget in §4.2; change
// both sections together.
type MemLimits struct {
	SandboxMemMiB float64 // a sandbox may start only with this much ...
	CritMiB       float64 // ... plus this much available; below this alone, kill
	PSIStart      float64 // no start while PSI some avg10 is above this
	PSIKill       float64 // kill while PSI full avg10 is above this
	// Thrashing: more than FaultRate major faults per second in llama/,
	// sustained for FaultSustain.
	FaultRate    float64
	FaultSustain time.Duration
	// BlockedWarn is how long starts may stay blocked with no sandbox
	// running before the profile is reported as no longer fitting.
	BlockedWarn time.Duration
}

// DefaultMemLimits are §9.4's numbers.
var DefaultMemLimits = MemLimits{SandboxMemMiB: 768, CritMiB: 300, PSIStart: 10, PSIKill: 10,
	FaultRate: 100, FaultSustain: 10 * time.Second, BlockedWarn: 60 * time.Second}

// MemLimitsFrom takes the thresholds from the configuration; sandboxMemMiB is
// the active profile's sandbox_mem_mib.
func MemLimitsFrom(w config.Watchdog, sandboxMemMiB int) MemLimits {
	l := DefaultMemLimits
	l.SandboxMemMiB, l.CritMiB = float64(sandboxMemMiB), float64(w.MemCritMiB)
	return l
}

// KillReason is what a sandboxed command killed by the watchdog reports. It
// differs from a command exceeding its own memory.max.
const KillReason = "killed: host low on memory"

// MemoryWatchdog turns samples into its two answers. The watchdog loop owns
// it; it is not safe for concurrent use.
type MemoryWatchdog struct {
	Limits MemLimits

	prev         MemSample
	thrashSince  time.Time
	blockedSince time.Time
	warnedBlock  bool
	warnedSwap   bool
}

// MemState is the result of one sample.
type MemState struct {
	MayStart  bool   // a new sandbox command may start
	Kill      bool   // the running sandbox command must be killed
	KillCause string // why, for the event log; the command reports KillReason
	Thrashing bool
	Events    []string
}

var errOrder = errors.New("samples out of order")

// Observe judges one sample. sandboxRunning says whether a sandboxed command
// is running now.
func (w *MemoryWatchdog) Observe(s MemSample, sandboxRunning bool) (MemState, error) {
	if !w.prev.At.IsZero() && !s.At.After(w.prev.At) {
		return MemState{}, errOrder
	}
	var st MemState
	l := w.Limits

	// Major faults per second in llama/ since the last sample. A counter that
	// went down (llama-server restarted in a new cgroup) restarts the rate.
	if !w.prev.At.IsZero() && s.LlamaMajFaults >= w.prev.LlamaMajFaults {
		rate := float64(s.LlamaMajFaults-w.prev.LlamaMajFaults) / s.At.Sub(w.prev.At).Seconds()
		if rate > l.FaultRate {
			if w.thrashSince.IsZero() {
				w.thrashSince = w.prev.At
			}
		} else {
			w.thrashSince = time.Time{}
		}
	} else {
		w.thrashSince = time.Time{}
	}
	st.Thrashing = !w.thrashSince.IsZero() && s.At.Sub(w.thrashSince) >= l.FaultSustain

	st.MayStart = s.MemAvailableMiB >= l.SandboxMemMiB+l.CritMiB && s.PSISome10 <= l.PSIStart && !st.Thrashing

	switch {
	case s.MemAvailableMiB < l.CritMiB:
		st.KillCause = fmt.Sprintf("MemAvailable %.0f MiB is below %.0f MiB", s.MemAvailableMiB, l.CritMiB)
	case s.PSIFull10 > l.PSIKill:
		st.KillCause = fmt.Sprintf("memory PSI full avg10 %.1f is above %.0f", s.PSIFull10, l.PSIKill)
	case st.Thrashing:
		st.KillCause = fmt.Sprintf("llama/ has had more than %.0f major faults a second for %s", l.FaultRate, s.At.Sub(w.thrashSince).Round(time.Second))
	}
	st.Kill = sandboxRunning && st.KillCause != ""
	if st.Kill {
		st.Events = append(st.Events, "sandbox command "+KillReason+": "+st.KillCause)
	}

	// Starts blocked with nothing running mean the model itself no longer
	// leaves room for a sandbox.
	if st.MayStart || sandboxRunning {
		w.blockedSince, w.warnedBlock = time.Time{}, false
	} else {
		if w.blockedSince.IsZero() {
			w.blockedSince = s.At
		}
		if !w.warnedBlock && s.At.Sub(w.blockedSince) >= l.BlockedWarn {
			w.warnedBlock = true
			st.Events = append(st.Events, fmt.Sprintf("no sandbox could start for %s with none running (MemAvailable %.0f MiB, PSI some avg10 %.1f): the model profile no longer fits", s.At.Sub(w.blockedSince).Round(time.Second), s.MemAvailableMiB, s.PSISome10))
		}
	}

	// lightraild.service has MemorySwapMax=0, so any swap is a broken setup.
	if s.UnitSwapBytes > 0 && !w.warnedSwap {
		w.warnedSwap = true
		st.Events = append(st.Events, fmt.Sprintf("lightraild.service has %d bytes in swap although MemorySwapMax=0", s.UnitSwapBytes))
	} else if s.UnitSwapBytes == 0 {
		w.warnedSwap = false
	}

	w.prev = s
	return st, nil
}
