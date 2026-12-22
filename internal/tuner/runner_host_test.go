//go:build host

package tuner

import (
	"context"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// On the real gpt-oss, a sliding-window model, edit turns evaluate only the
// tokens after the filler at the small -ub values too (LTRL-274). The depth
// is past its window. Actions are cut short: only the prompt is judged.
func TestHostEditTimesOnlyNewTokens(t *testing.T) {
	path := filepath.Join(hostModels, "gpt-oss-20b-mxfp4.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skip(err)
	}
	for _, ub := range []int{256, 128} {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		port := l.Addr().(*net.TCPAddr).Port
		l.Close()
		cfg := llama.ServerConfig{Bin: "/usr/local/bin/llama-server", Host: "127.0.0.1", Port: port,
			ModelPath: path, Ctx: 16384, ThreadsGen: 8, ThreadsBatch: 8, KVTypeK: "q8_0", KVTypeV: "q8_0",
			FlashAttn: true, UBatch: ub, SlotSavePath: t.TempDir(), SpecType: "none"}
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
		defer cancel()
		r := (&Onboarder{}).runner(HarmonyChat, llama.Harmony)
		r.ThinkTokens, r.ActionTokens = 16, 16
		defer r.Stop()
		if err := r.Start(ctx, cfg); err != nil {
			t.Fatal(err)
		}
		for i := range 4 {
			task := Tasks[i%len(Tasks)]
			start := time.Now()
			s, err := r.Edit(ctx, task, 3000)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("-ub %d, %s: %d prompt tokens at %.1f tok/s, %s in all", ub, task.Name, s.PromptN, s.PromptTPS,
				time.Since(start).Round(time.Second))
			if s.PromptN < PromptTokens || s.PromptN > PromptTokens+8 {
				t.Errorf("-ub %d, %s: evaluated %d prompt tokens, want about %d", ub, task.Name, s.PromptN, PromptTokens)
			}
		}
		r.Stop()
	}
}
