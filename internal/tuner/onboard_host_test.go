//go:build host

package tuner

import (
	"bufio"
	"context"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/coltonBelfils/lightrail/internal/llama"
	"github.com/coltonBelfils/lightrail/internal/sandbox"
)

const hostModels = "/var/lib/lightrail/models"

// The probe needs §9.3's tree, so these tests run only inside a unit laid
// out like lightraild.service, for example:
//
//	systemd-run --user --pipe --wait -p Delegate="cpu memory pids" \
//	    -p DelegateSubgroup=daemon -p MemorySwapMax=0 \
//	    ./tuner.test -test.run TestHostFit -test.v -test.timeout 3h
func inDaemonCgroup(t *testing.T) {
	t.Helper()
	cg, err := sandbox.OwnCgroup()
	if err != nil || filepath.Base(cg) != "daemon" {
		t.Skipf("not in a delegated daemon/ cgroup (%s); see the comment above", cg)
	}
}

func hostProber(t *testing.T) *Prober {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()
	return &Prober{
		Base: llama.ServerConfig{Bin: "/usr/local/bin/llama-server", Host: "127.0.0.1", Port: port,
			ThreadsGen: 8, ThreadsBatch: 8, SlotSavePath: t.TempDir()},
		Limits: llama.DefaultMemLimits,
		Log:    t.Logf,
	}
}

// The helper holds its whole limit in a sandbox cgroup without being killed.
func TestHostFitHelper(t *testing.T) {
	inDaemonCgroup(t)
	tree, err := sandbox.Setup()
	if err != nil {
		t.Fatal(err)
	}
	cg, err := tree.NewSandbox("fitprobe-helper-test", sandbox.DefaultLimits)
	if err != nil {
		t.Fatal(err)
	}
	defer cg.Remove()
	self, _ := os.Executable()
	cmd := exec.Command(self)
	cmd.Env = []string{HelperEnv + "=768"}
	stdin, _ := cmd.StdinPipe()
	stdout, _ := cmd.StdoutPipe()
	if err := cg.Start(cmd); err != nil {
		t.Fatal(err)
	}
	line, _ := bufio.NewReader(stdout).ReadString('\n')
	t.Logf("helper: %s", strings.TrimSpace(line))
	cur, _ := readInt(filepath.Join(cg.Path, "memory.current"))
	stdin.Close()
	if err := cmd.Wait(); err != nil {
		t.Fatalf("helper: %v", err)
	}
	if killed, _ := cg.OOMKilled(); killed {
		t.Error("helper OOM-killed")
	}
	if mibs := cur >> 20; mibs < 760 || mibs > 768 {
		t.Errorf("helper cgroup held %d MiB, want 760-768", mibs)
	}
}

// A setting the arithmetic rejects is refused unloaded, naming the metric.
func TestHostFitRejects(t *testing.T) {
	p := hostProber(t)
	p.Measure = func(context.Context, llama.ServerConfig) Measurement {
		t.Fatal("loaded a setting the arithmetic rejects")
		return Measurement{}
	}
	r, err := p.Fit(context.Background(), filepath.Join(hostModels, "Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf"),
		FitOptions{Settings: []CacheSetting{{"f16", "f16", false}}})
	if err != nil {
		t.Fatal(err)
	}
	if e := r.Err(); e == nil || !strings.Contains(e.Error(), "kv_arithmetic") {
		t.Fatalf("err %v", e)
	} else {
		t.Log(e)
	}
}

// The primary at its own setting: 24,576 is rejected by arithmetic and
// 16,384 passes with a full context and the helper holding 768 MiB.
// LIGHTRAIL_PROBE_SETTINGS=all probes every setting instead (hours).
func TestHostFitPrimary(t *testing.T) {
	inDaemonCgroup(t)
	p := hostProber(t)
	o := FitOptions{Settings: []CacheSetting{{"q8_0", "f16", false}}}
	if os.Getenv("LIGHTRAIL_PROBE_SETTINGS") == "all" {
		o.Settings = nil
	}
	if v := os.Getenv("LIGHTRAIL_PROBE_HOLD_S"); v != "" {
		n, _ := strconv.Atoi(v)
		ProbeHold = timeSeconds(n)
	}
	r, err := p.Fit(context.Background(), filepath.Join(hostModels, "Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf"), o)
	if err != nil {
		t.Fatal(err)
	}
	for _, run := range r.Runs {
		t.Logf("%s at %d, -ub %d: pass %v %v", run.Setting, run.Ctx, run.UBatch, run.Pass, run.Failures)
		if m := run.Measured; m != nil {
			minAvail, maxPSI, maxSwap := 1e9, 0.0, int64(0)
			for _, s := range m.Samples {
				minAvail, maxPSI = min(minAvail, s.MemAvailableMiB), max(maxPSI, s.PSIFull10)
				maxSwap = max(maxSwap, s.UnitSwapBytes+s.LlamaSwapBytes)
			}
			t.Logf("  filled %d tokens at %.1f tok/s; full context: anon %.0f, page cache %.0f, VmRSS %.0f, VmHWM %.0f MiB",
				m.FilledTokens, m.PromptTPS, m.Full.AnonMiB, m.Full.FileMiB, m.Full.RSSMiB, m.Full.HWMMiB)
			t.Logf("  helper peak %.0f MiB; during the hold: min MemAvailable %.0f MiB, max PSI full %.1f, swap %d, %d samples; events llama %v unit %v",
				m.HelperPeakMiB, minAvail, maxPSI, maxSwap, len(m.Samples), m.LlamaEvents, m.UnitEvents)
		}
	}
	if e := r.Err(); e != nil {
		t.Fatal(e)
	}
	if r.Ctx < 16384 || r.EvalOnly {
		t.Fatalf("ctx %d, eval_only %v", r.Ctx, r.EvalOnly)
	}
}
