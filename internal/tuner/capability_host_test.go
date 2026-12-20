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

// The capability checks on the pinned llama-server with the two chosen
// models and GLM-4.7-Flash, at each one's own settings. The results must
// match docs/layer0-findings.md. Each model takes about 13 GiB, so they run
// one at a time; nothing else may hold a model.
func TestHostCapabilities(t *testing.T) {
	for _, tc := range []struct {
		file, format string
		fa           bool
		k, v         string
		ub           int
		want         llama.ThinkProfile
		plainLeaks   int // Layer 0 Question 3a
	}{
		{"Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf", "chatml", false, "q8_0", "f16", 128, llama.NonThinking, 6},
		{"gpt-oss-20b-mxfp4.gguf", "harmony", true, "q8_0", "q8_0", 512, llama.Harmony, 1074},
		{"GLM-4.7-Flash-UD-IQ3_XXS.gguf", "glm", true, "q8_0", "q8_0", 512, llama.ThinkPrefilled, -1},
	} {
		t.Run(tc.file, func(t *testing.T) {
			path := filepath.Join(hostModels, tc.file)
			if _, err := os.Stat(path); err != nil {
				t.Skip(err)
			}
			m, err := ReadModel(path)
			if err != nil {
				t.Fatal(err)
			}
			format, thinks, err := DetectFormat(m)
			if err != nil {
				t.Fatal(err)
			}
			vocab, err := llama.ReadVocab(path)
			if err != nil {
				t.Fatal(err)
			}
			l, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			port := l.Addr().(*net.TCPAddr).Port
			l.Close()
			slots := t.TempDir()
			cfg := llama.ServerConfig{Bin: "/usr/local/bin/llama-server", Host: "127.0.0.1", Port: port,
				ModelPath: path, Ctx: 16384, ThreadsGen: 8, ThreadsBatch: 8, KVTypeK: tc.k, KVTypeV: tc.v,
				FlashAttn: tc.fa, UBatch: tc.ub, SlotSavePath: slots, SpecType: "none"}
			ctx, cancel := context.WithTimeout(context.Background(), 90*time.Minute)
			defer cancel()
			r := &ServerRunner{Format: format}
			defer r.Stop()
			if err := r.Start(ctx, cfg); err != nil {
				t.Fatal(err)
			}
			k := &Checker{Client: r.Client(), Vocab: vocab, Format: format, Thinks: thinks, SlotDir: slots,
				SWA: m.SlidingWindow(), Log: t.Logf,
				SWAFull: func(ctx context.Context) (*llama.Client, error) {
					cfg.SwaFull = true
					return r.Client(), r.Start(ctx, cfg)
				}}
			start := time.Now()
			caps, err := k.Check(ctx)
			t.Logf("checks took %s", time.Since(start).Round(time.Second))
			for _, s := range caps.StartProbes {
				t.Logf("start probe: %q", s)
			}
			if err != nil {
				t.Fatal(err)
			}
			if format.Name != tc.format {
				t.Errorf("format %s", format.Name)
			}
			if !equalProfiles(caps.Think, tc.want) {
				t.Errorf("profile %+v, want %+v", caps.Think, tc.want)
			}
			// Layer 0 counted the special tokens that leak, not the
			// adversarial texts the scan also tries.
			leaked := 0
			for _, p := range caps.Leaks.PlainLeaks {
				if p.ID != 0 {
					leaked++
				}
			}
			if tc.plainLeaks >= 0 && leaked != tc.plainLeaks {
				t.Errorf("%d special tokens leak with parse_special false, Layer 0 found %d", leaked, tc.plainLeaks)
			}
			if caps.Restore.SwaFull {
				t.Error("restore needed --swa-full; Layer 0 found no model that does")
			}
			f, err := caps.Fields()
			if err != nil {
				t.Fatal(err)
			}
			str := func(p *string) string {
				if p == nil {
					return "NULL"
				}
				return *p
			}
			t.Logf("profile: think_start_tag %s, end tags %s, triggers %s, preserved %s, client_budget %v, swa_full %v, phase_caps %s",
				str(f.ThinkStartTag), str(f.ThinkEndTagsJSON), str(f.GrammarTriggersJSON), str(f.PreservedTokensJSON),
				f.ClientBudget, f.SwaFull, f.PhaseCapsJSON)
		})
	}
}

func equalProfiles(a, b llama.ThinkProfile) bool {
	fa, _ := Capabilities{Think: a}.Fields()
	fb, _ := Capabilities{Think: b}.Fields()
	s := func(p *string) string {
		if p == nil {
			return ""
		}
		return *p
	}
	return s(fa.ThinkStartTag) == s(fb.ThinkStartTag) && s(fa.ThinkEndTagsJSON) == s(fb.ThinkEndTagsJSON) &&
		s(fa.GrammarTriggersJSON) == s(fb.GrammarTriggersJSON) && s(fa.PreservedTokensJSON) == s(fb.PreservedTokensJSON) &&
		fa.ClientBudget == fb.ClientBudget
}
