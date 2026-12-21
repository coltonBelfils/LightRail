//go:build host

package llama

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/config"
)

// The pinned llama-server takes the primary's exact command line, loads
// (--load-mode none, so the weights go to private memory), answers, and is
// gone after Run returns.
func TestSupervisorRunsThePrimary(t *testing.T) {
	cfg := config.Default().Llama
	sc := primaryConfig(cfg.Bin, freePort(t))
	sc.ModelPath = filepath.Join(hostModelDir, hostModels[0].file)
	sc.SlotSavePath = t.TempDir()
	logf, err := os.Create(filepath.Join(t.TempDir(), "llama.log"))
	if err != nil {
		t.Fatal(err)
	}
	log := &eventLog{}
	s := &Supervisor{Config: sc, PinnedCommit: cfg.PinnedCommit, Log: logf, Events: log.add}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	start := time.Now()
	go func() { done <- s.Run(ctx) }()
	wctx, wcancel := context.WithTimeout(ctx, 5*time.Minute)
	defer wcancel()
	if err := s.WaitReady(wctx); err != nil {
		b, _ := os.ReadFile(logf.Name())
		t.Fatalf("%v\n%s", err, b)
	}
	t.Logf("ready after %s", time.Since(start).Round(time.Second))
	c := NewClient(sc.URL(), nil)
	ids, err := c.TokenizeTrusted(ctx, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Complete(ctx, Request{Prompt: ids, NPredict: 4}, nil); err != nil {
		t.Fatal(err)
	}
	pid := s.PID()
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Errorf("Run: %v", err)
	}
	if !gone(pid) || len(log.kinds("crashed")) != 0 {
		t.Errorf("pid %d gone %v, events %+v", pid, gone(pid), log.events)
	}
}
