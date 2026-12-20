//go:build host

package llama

import (
	"context"
	"fmt"
	"net"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/config"
)

// The chosen models on lenovo-llm and what Layer 0 Question 3a measured.
var hostModels = []struct {
	file       string
	specials   int // tokens neither normal nor byte
	plainLeaks int // special texts that leak with parse_special false
}{
	{"Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf", 293, 6},
	{"gpt-oss-20b-mxfp4.gguf", 1090, 1074},
}

const hostModelDir = "/var/lib/lightrail/models"

func TestReadVocabOfTheChosenModels(t *testing.T) {
	for _, m := range hostModels {
		v, err := ReadVocab(filepath.Join(hostModelDir, m.file))
		if err != nil {
			t.Fatal(err)
		}
		if n := len(v.Specials()); n != m.specials {
			t.Errorf("%s: %d specials, want %d", m.file, n, m.specials)
		}
	}
}

// The full scan against the pinned llama-server: SafeTokenizer refuses
// nothing and lets no special ID through, while the plain call leaks as
// Layer 0 found. The model is mapped, not loaded, and never evaluated.
func TestScanLeaksOnTheChosenModels(t *testing.T) {
	for _, m := range hostModels {
		t.Run(m.file, func(t *testing.T) {
			path := filepath.Join(hostModelDir, m.file)
			v, err := ReadVocab(path)
			if err != nil {
				t.Fatal(err)
			}
			c := startTokenizerServer(t, path)
			r, err := ScanLeaks(context.Background(), c, v)
			if err != nil {
				t.Fatal(err)
			}
			leaks := 0
			for _, p := range r.PlainLeaks {
				if p.ID != 0 {
					leaks++
				}
			}
			t.Logf("%d specials, %d leak plain (%d probes with the adversarial texts), %d refused",
				r.Specials, leaks, len(r.PlainLeaks), len(r.Refused))
			if leaks != m.plainLeaks {
				t.Errorf("%d special texts leak with parse_special false, want %d", leaks, m.plainLeaks)
			}
			if len(r.Refused) != 0 {
				t.Errorf("SafeTokenizer refused %+v", r.Refused)
			}
		})
	}
}

func startTokenizerServer(t *testing.T, model string, extra ...string) *Client {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()
	args := append([]string{"-m", model, "--host", "127.0.0.1", "--port", fmt.Sprint(port),
		"-c", "512", "--parallel", "1", "-t", "2", "--no-warmup"}, extra...)
	cmd := exec.Command(config.Default().Llama.Bin, args...)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cmd.Process.Kill(); cmd.Wait() })
	c := NewClient(fmt.Sprintf("http://127.0.0.1:%d", port), nil)
	deadline := time.Now().Add(5 * time.Minute)
	for {
		err := c.Health(context.Background())
		if err == nil {
			return c
		}
		if time.Now().After(deadline) {
			t.Fatalf("llama-server did not come up: %v", err)
		}
		time.Sleep(time.Second)
	}
}
