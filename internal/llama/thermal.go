// Package llama runs and talks to llama-server, and guards the host it runs
// on (§4.1, §9.4).
package llama

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/coltonBelfils/lightrail/internal/config"
)

// HwmonRoot is where the kernel lists hardware sensors.
const HwmonRoot = "/sys/class/hwmon"

// Sensors are the two temperatures that the guard reads (§9.4). They are
// found by each hwmon directory's name, never through thermal_zone*: on
// lenovo-llm ACPI's acpitz reads 28-30 °C while the CPU package is at 94 °C.
// The hwmon numbers can change between boots, so Read finds them again each
// time.
type Sensors struct {
	Root string // HwmonRoot, or a fake tree in tests
}

// Temps is one reading in °C. A sensor that could not be read has its OK
// flag false and its error set.
type Temps struct {
	CPUC, NVMeC     float64
	CPUOK, NVMeOK   bool
	CPUErr, NVMeErr error
}

var errNoSensor = errors.New("no such sensor")

// Read returns the CPU package and NVMe composite temperatures.
func (s Sensors) Read() Temps {
	var t Temps
	t.CPUC, t.CPUErr = s.read("coretemp", "Package id 0")
	t.NVMeC, t.NVMeErr = s.read("nvme", "Composite")
	t.CPUOK, t.NVMeOK = t.CPUErr == nil, t.NVMeErr == nil
	return t
}

// read finds the hwmon directory with this name and the temperature with this
// label in it, or temp1 if no input is labelled.
func (s Sensors) read(name, label string) (float64, error) {
	dirs, err := filepath.Glob(filepath.Join(s.Root, "hwmon*"))
	if err != nil {
		return 0, err
	}
	for _, dir := range dirs {
		if strings.TrimSpace(readFile(filepath.Join(dir, "name"))) != name {
			continue
		}
		input := filepath.Join(dir, "temp1_input")
		labels, _ := filepath.Glob(filepath.Join(dir, "temp*_label"))
		for _, l := range labels {
			if strings.TrimSpace(readFile(l)) == label {
				input = strings.TrimSuffix(l, "_label") + "_input"
				break
			}
		}
		raw, err := os.ReadFile(input)
		if err != nil {
			return 0, fmt.Errorf("%s %q: %w", name, label, err)
		}
		milli, err := strconv.ParseInt(strings.TrimSpace(string(raw)), 10, 64)
		if err != nil {
			return 0, fmt.Errorf("%s %q: %w", name, label, err)
		}
		return float64(milli) / 1000, nil
	}
	return 0, fmt.Errorf("hwmon %q: %w", name, errNoSensor)
}

func readFile(path string) string {
	b, _ := os.ReadFile(path)
	return string(b)
}

// ThermalLimits are [watchdog] cpu_pause_c, cpu_resume_c and nvme_warn_c.
type ThermalLimits struct {
	CPUPauseC, CPUResumeC, NVMeWarnC float64
	// Sustain is how long the CPU must stay above CPUPauseC before a pause,
	// so that the 15-25 s PL2 bursts before RAPL clamps to PL1 do not count.
	Sustain time.Duration
}

// DefaultThermalLimits are §9.4's numbers.
var DefaultThermalLimits = ThermalLimits{CPUPauseC: 86, CPUResumeC: 76, NVMeWarnC: 72, Sustain: 30 * time.Second}

// ThermalLimitsFrom takes the limits from the [watchdog] configuration.
func ThermalLimitsFrom(w config.Watchdog) ThermalLimits {
	return ThermalLimits{CPUPauseC: float64(w.CPUPauseC), CPUResumeC: float64(w.CPUResumeC),
		NVMeWarnC: float64(w.NVMeWarnC), Sustain: DefaultThermalLimits.Sustain}
}

// ThermalGuard turns readings into the guard's state. It is not safe for
// concurrent use: the watchdog loop owns it.
type ThermalGuard struct {
	Limits ThermalLimits

	hotSince time.Time // when the CPU last went above CPUPauseC; zero if it is not above
	paused   bool
	nvmeHot  bool
}

// ThermalState is what the engine and the watchdog act on.
type ThermalState struct {
	// PauseTurns holds the next turn until the CPU cools below CPUResumeC.
	PauseTurns bool
	// PauseChurn holds heavy KV and CAS writes while the NVMe is hot.
	PauseChurn bool
	// Events are what changed on this reading, for warning events.
	Events []string
}

// Observe takes one reading at now.
func (g *ThermalGuard) Observe(now time.Time, t Temps) ThermalState {
	var events []string
	if t.CPUOK {
		switch {
		case g.paused && t.CPUC < g.Limits.CPUResumeC:
			g.paused, g.hotSince = false, time.Time{}
			events = append(events, fmt.Sprintf("CPU package at %.0f °C, below %.0f °C: turns resume", t.CPUC, g.Limits.CPUResumeC))
		case t.CPUC > g.Limits.CPUPauseC:
			if g.hotSince.IsZero() {
				g.hotSince = now
			}
			if !g.paused && now.Sub(g.hotSince) > g.Limits.Sustain {
				g.paused = true
				events = append(events, fmt.Sprintf("CPU package above %.0f °C for %s (now %.0f °C): pausing between turns", g.Limits.CPUPauseC, now.Sub(g.hotSince).Round(time.Second), t.CPUC))
			}
		default:
			g.hotSince = time.Time{}
		}
	}
	if t.NVMeOK {
		hot := t.NVMeC > g.Limits.NVMeWarnC
		if hot && !g.nvmeHot {
			events = append(events, fmt.Sprintf("NVMe composite at %.0f °C, above %.0f °C: pausing heavy KV and CAS writes", t.NVMeC, g.Limits.NVMeWarnC))
		} else if !hot && g.nvmeHot {
			events = append(events, fmt.Sprintf("NVMe composite at %.0f °C: KV and CAS writes resume", t.NVMeC))
		}
		g.nvmeHot = hot
	}
	return ThermalState{PauseTurns: g.paused, PauseChurn: g.nvmeHot, Events: events}
}
