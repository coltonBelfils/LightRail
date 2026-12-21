// Package deploy holds the files installed on lenovo-llm outside the Go
// binaries (§12).
package deploy

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// The units are §12.2's blocks, byte for byte.
func TestUnitsAreTheSpec(t *testing.T) {
	spec, err := os.ReadFile("../LIGHTRAIL_SPEC.md")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"lightrail.slice", "lightraild.service"} {
		unit, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(spec), "```ini\n"+string(unit)+"```") {
			t.Errorf("%s is not the same as its block in §12.2", name)
		}
		// §12.2: the model's weights count toward the unit, so a cap would
		// throttle the model.
		for _, cap := range []string{"MemoryMax=", "MemoryHigh="} {
			if strings.Contains(string(unit), cap) {
				t.Errorf("%s sets %s", name, cap)
			}
		}
	}
}

// The host scripts run as root on lenovo-llm, where a syntax error would only
// show halfway through; sh -n parses them here first.
func TestScriptsParse(t *testing.T) {
	scripts, err := filepath.Glob("*.sh")
	if err != nil || len(scripts) == 0 {
		t.Fatalf("no scripts: %v", err)
	}
	for _, s := range scripts {
		if out, err := exec.Command("sh", "-n", s).CombinedOutput(); err != nil {
			t.Errorf("%s: %v\n%s", s, err, out)
		}
	}
}
