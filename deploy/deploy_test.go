// Package deploy holds the files installed on lenovo-llm outside the Go
// binaries (§12).
package deploy

import (
	"os"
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
