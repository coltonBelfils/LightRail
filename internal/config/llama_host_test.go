//go:build host

package config

import (
	"os/exec"
	"strings"
	"testing"
)

// The installed llama-server must be the pinned build (§4.1). Runs only on
// lenovo-llm: make test-host.
func TestInstalledLlamaServerIsPinned(t *testing.T) {
	llama := Default().Llama
	out, err := exec.Command(llama.Bin, "--version").CombinedOutput()
	if err != nil {
		t.Fatalf("%s --version: %v\n%s", llama.Bin, err, out)
	}
	// llama.cpp prints a 9-character short hash: "commit e14727229".
	want := "commit " + llama.PinnedCommit[:9]
	if !strings.Contains(string(out), want) {
		t.Fatalf("%s --version = %q, want it to contain %q", llama.Bin, out, want)
	}
}
