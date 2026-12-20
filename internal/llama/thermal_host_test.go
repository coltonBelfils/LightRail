//go:build host

package llama

import "testing"

// On lenovo-llm both sensors exist and read a plausible temperature.
func TestRealSensors(t *testing.T) {
	temps := Sensors{Root: HwmonRoot}.Read()
	if !temps.CPUOK || !temps.NVMeOK {
		t.Fatalf("got %+v", temps)
	}
	if temps.CPUC < 20 || temps.CPUC > 110 || temps.NVMeC < 15 || temps.NVMeC > 90 {
		t.Errorf("implausible readings: %+v", temps)
	}
	t.Logf("CPU package %.1f °C, NVMe composite %.1f °C", temps.CPUC, temps.NVMeC)
}
