package llama

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/config"
)

// hwmon writes a fake /sys/class/hwmon laid out like lenovo-llm's, with the
// directories numbered as given.
func hwmon(t *testing.T, numbers map[string]int, cpuMilli, nvmeMilli string) string {
	t.Helper()
	root := t.TempDir()
	write := func(dir, name, value string) {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), []byte(value+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	dir := func(name string) string { return filepath.Join(root, "hwmon"+itoa(numbers[name])) }
	// acpitz is the sensor that must never be read: it is cool.
	write(dir("acpitz"), "name", "acpitz")
	write(dir("acpitz"), "temp1_input", "28000")
	write(dir("coretemp"), "name", "coretemp")
	write(dir("coretemp"), "temp1_label", "Core 0") // the package is not always temp1
	write(dir("coretemp"), "temp1_input", "50000")
	write(dir("coretemp"), "temp2_label", "Package id 0")
	write(dir("coretemp"), "temp2_input", cpuMilli)
	write(dir("nvme"), "name", "nvme")
	write(dir("nvme"), "temp1_label", "Composite")
	write(dir("nvme"), "temp1_input", nvmeMilli)
	write(dir("nvme"), "temp2_label", "Sensor 1")
	write(dir("nvme"), "temp2_input", "99000")
	return root
}

func itoa(n int) string { return strconv.Itoa(n) }

func TestSensorsAreFoundByName(t *testing.T) {
	for _, numbers := range []map[string]int{
		{"acpitz": 0, "nvme": 2, "coretemp": 5}, // lenovo-llm on 2026-12-20
		{"acpitz": 3, "nvme": 0, "coretemp": 1}, // renumbered after a reboot
	} {
		temps := Sensors{Root: hwmon(t, numbers, "94000", "45000")}.Read()
		if !temps.CPUOK || temps.CPUC != 94 || !temps.NVMeOK || temps.NVMeC != 45 {
			t.Errorf("%v: got %+v", numbers, temps)
		}
	}
}

func TestMissingOrBrokenSensorsAreReported(t *testing.T) {
	temps := Sensors{Root: t.TempDir()}.Read()
	if temps.CPUOK || temps.NVMeOK || temps.CPUErr == nil || temps.NVMeErr == nil {
		t.Errorf("empty tree: %+v", temps)
	}
	temps = Sensors{Root: hwmon(t, map[string]int{"acpitz": 0, "nvme": 1, "coretemp": 2}, "hot", "45000")}.Read()
	if temps.CPUOK || !temps.NVMeOK {
		t.Errorf("unreadable CPU value: %+v", temps)
	}
}

func cpu(c float64) Temps { return Temps{CPUC: c, CPUOK: true, NVMeC: 40, NVMeOK: true} }

// at feeds a reading every 2 s (§9.4's poll) from start for d.
func at(g *ThermalGuard, start time.Time, d time.Duration, c float64) (time.Time, ThermalState) {
	var s ThermalState
	now := start
	for ; now.Sub(start) <= d; now = now.Add(2 * time.Second) {
		s = g.Observe(now, cpu(c))
	}
	return now, s
}

func TestShortSpikesDoNotPause(t *testing.T) {
	g := &ThermalGuard{Limits: DefaultThermalLimits}
	now := time.Unix(0, 0)
	now, s := at(g, now, 20*time.Second, 94) // a PL2 burst
	if s.PauseTurns {
		t.Fatal("a 20 s spike paused turns")
	}
	now, _ = at(g, now, 4*time.Second, 80) // it cooled: the clock restarts
	if _, s = at(g, now, 20*time.Second, 94); s.PauseTurns {
		t.Fatal("two separate 20 s spikes paused turns")
	}
}

func TestSustainedHeatPausesUntilBelowResume(t *testing.T) {
	g := &ThermalGuard{Limits: DefaultThermalLimits}
	now, s := at(g, time.Unix(0, 0), 32*time.Second, 90)
	if !s.PauseTurns || len(s.Events) != 1 {
		t.Fatalf("32 s above 86 °C: %+v", s)
	}
	// Between the two limits it stays paused.
	if now, s = at(g, now, 60*time.Second, 80); !s.PauseTurns {
		t.Fatal("resumed at 80 °C, above 76 °C")
	}
	if s = g.Observe(now, cpu(75)); s.PauseTurns || len(s.Events) != 1 {
		t.Fatalf("75 °C: %+v", s)
	}
	// An unreadable sensor changes nothing.
	if s = g.Observe(now, Temps{}); s.PauseTurns || len(s.Events) != 0 {
		t.Fatalf("no reading: %+v", s)
	}
}

func TestHotNVMeWarnsOnce(t *testing.T) {
	g := &ThermalGuard{Limits: DefaultThermalLimits}
	now := time.Unix(0, 0)
	s := g.Observe(now, Temps{NVMeC: 73, NVMeOK: true})
	if !s.PauseChurn || len(s.Events) != 1 || !strings.Contains(s.Events[0], "73 °C") {
		t.Fatalf("73 °C: %+v", s)
	}
	if s = g.Observe(now.Add(2*time.Second), Temps{NVMeC: 74, NVMeOK: true}); !s.PauseChurn || len(s.Events) != 0 {
		t.Fatalf("still hot: %+v", s)
	}
	if s = g.Observe(now.Add(4*time.Second), Temps{NVMeC: 70, NVMeOK: true}); s.PauseChurn || len(s.Events) != 1 {
		t.Fatalf("cooled: %+v", s)
	}
}

func TestLimitsComeFromTheConfig(t *testing.T) {
	if got := ThermalLimitsFrom(config.Default().Watchdog); got != DefaultThermalLimits {
		t.Errorf("defaults: got %+v, want %+v", got, DefaultThermalLimits)
	}
}

func TestThirtyOneSecondsPause(t *testing.T) {
	g := &ThermalGuard{Limits: DefaultThermalLimits}
	start := time.Unix(0, 0)
	if s := g.Observe(start, cpu(90)); s.PauseTurns {
		t.Fatal("paused at once")
	}
	if s := g.Observe(start.Add(30*time.Second), cpu(90)); s.PauseTurns {
		t.Fatal("paused at exactly 30 s")
	}
	if s := g.Observe(start.Add(31*time.Second), cpu(90)); !s.PauseTurns {
		t.Fatal("not paused after 31 s")
	}
}
