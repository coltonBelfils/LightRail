//go:build host

package llama

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The probe reads lenovo-llm's real files. The test's own cgroup stands in
// for both the unit and llama/: only the file formats matter here.
func TestProbeReadsTheHost(t *testing.T) {
	b, err := os.ReadFile("/proc/self/cgroup")
	if err != nil {
		t.Fatal(err)
	}
	cg := filepath.Join("/sys/fs/cgroup", strings.TrimPrefix(strings.TrimSpace(string(b)), "0::"))
	s, err := MemProbe{Proc: "/proc", Unit: cg, Llama: cg}.Read(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if s.MemAvailableMiB < 100 || s.MemAvailableMiB > 16000 || s.PSISome10 < 0 || s.PSIFull10 < 0 {
		t.Errorf("implausible: %+v", s)
	}
	t.Logf("%+v", s)
}
