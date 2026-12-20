package tuner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

func onboardFile(t *testing.T, arch, tmpl string) string {
	t.Helper()
	meta := map[string]any{"general.architecture": arch, "tokenizer.ggml.token_type": make([]int32, 5000)}
	if tmpl != "" {
		meta["tokenizer.chat_template"] = tmpl
	}
	path := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(path, gguf(meta), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestOnboardOrder(t *testing.T) {
	var steps []string
	passing := ProbeRun{Setting: CacheSetting{TypeK: "q8_0", TypeV: "f16"}, Ctx: 16384, UBatch: 128, Pass: true,
		Measured: &Measurement{Full: Footprint{HWMMiB: 13787}}}
	o := &Onboarder{
		Base: llama.ServerConfig{SlotSavePath: t.TempDir()},
		fit: func(_ context.Context, _ string, opt FitOptions) (FitReport, error) {
			steps = append(steps, "fit")
			if opt.MinCtx != 16384 {
				t.Errorf("min ctx %d", opt.MinCtx)
			}
			return FitReport{Ctx: 16384, Passing: []ProbeRun{passing}}, nil
		},
		start: func(_ *ServerRunner, _ context.Context, cfg llama.ServerConfig) error {
			steps = append(steps, "start")
			if cfg.Ctx != 16384 || cfg.UBatch != 128 || cfg.FlashAttn || cfg.KVTypeV != "f16" || cfg.SpecType != "none" {
				t.Errorf("checks' config %+v", cfg)
			}
			return nil
		},
		check: func(_ context.Context, k *Checker) (Capabilities, error) {
			steps = append(steps, "check")
			if k.Format.Name != "chatml" || k.Thinks {
				t.Errorf("checker %s %v", k.Format.Name, k.Thinks)
			}
			return Capabilities{Think: llama.NonThinking, PhaseCaps: DefaultPhaseCaps()}, nil
		},
		tune: func(_ context.Context, a *Autotuner) (TuneResult, error) {
			steps = append(steps, "tune")
			if a.Base.Ctx != 16384 || len(a.Fit.Passing) != 1 {
				t.Errorf("tuner %+v", a.Base)
			}
			return TuneResult{Best: Cell{Threads: 8, ThreadsBatch: 8, Setting: passing.Setting, UBatch: 128, Spec: SpecModes[0]}, GenTPS: 5.1}, nil
		},
	}
	got, err := o.Onboard(context.Background(), OnboardRequest{Path: onboardFile(t, "qwen3moe", "<|im_start|>"), MinCtx: 16384})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"fit", "start", "check", "tune"}; !slicesEqual(steps, want) {
		t.Errorf("steps %v, want %v", steps, want)
	}
	if got.PeakRSSMiB != 13787 || got.Tuning.SpecType != "none" || got.Tuning.UBatch != 128 || got.Fields.ThinkStartTag != nil {
		t.Errorf("result %+v", got)
	}

	// A format LightRail cannot render is refused before the probe.
	steps = nil
	_, err = o.Onboard(context.Background(), OnboardRequest{Path: onboardFile(t, "gemma4", "<|turn>model")})
	if !errors.Is(err, ErrUnsupportedFormat) || len(steps) != 0 {
		t.Errorf("err %v, steps %v", err, steps)
	}

	// A refused check stops before the search.
	steps = nil
	o.check = func(context.Context, *Checker) (Capabilities, error) {
		steps = append(steps, "check")
		return Capabilities{}, refused("special-token leak")
	}
	_, err = o.Onboard(context.Background(), OnboardRequest{Path: onboardFile(t, "qwen3moe", "<|im_start|>"), MinCtx: 16384})
	if !errors.Is(err, ErrRefused) || !slicesEqual(steps, []string{"fit", "start", "check"}) {
		t.Errorf("err %v, steps %v", err, steps)
	}
}

func slicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestRetuneUsesStoredProfile(t *testing.T) {
	fields, err := Capabilities{Think: llama.Harmony}.Fields()
	if err != nil {
		t.Fatal(err)
	}
	o := &Onboarder{tune: func(_ context.Context, a *Autotuner) (TuneResult, error) {
		r := a.Runner.(*ServerRunner)
		if r.Format.Name != "harmony" || len(r.Think.Triggers) != 2 || r.Think.StartTag != llama.Harmony.StartTag {
			t.Errorf("runner %s %+v", r.Format.Name, r.Think)
		}
		if a.Base.Ctx != 16384 || !a.Base.SwaFull || a.Fit.Passing[0].UBatch != 512 || !a.Fit.Passing[0].Setting.FlashAttn {
			t.Errorf("base %+v fit %+v", a.Base, a.Fit)
		}
		return TuneResult{Best: Cell{Threads: 8, ThreadsBatch: 8, Spec: SpecMode{Type: "ngram-mod", NMin: 8, NMax: 16}}}, nil
	}}
	tu, err := o.Retune(context.Background(), TuneProfile{Path: onboardFile(t, "gpt-oss", ""), Ctx: 16384,
		Setting: CacheSetting{TypeK: "q8_0", TypeV: "q8_0", FlashAttn: true}, UBatch: 512, SwaFull: true, Fields: fields})
	if err != nil || tu.SpecType != "ngram-mod" || tu.SpecNgramModNMin != 8 {
		t.Fatalf("%+v %v", tu, err)
	}
}

func TestThinkFromFields(t *testing.T) {
	for _, p := range []llama.ThinkProfile{llama.NonThinking, llama.Harmony, llama.ThinkTag, llama.ThinkPrefilled} {
		f, err := Capabilities{Think: p}.Fields()
		if err != nil {
			t.Fatal(err)
		}
		got, err := ThinkFromFields(f)
		if err != nil || !equalThink(got, p) {
			t.Errorf("%+v -> %+v (%v)", p, got, err)
		}
	}
}

func equalThink(a, b llama.ThinkProfile) bool {
	fa, _ := Capabilities{Think: a}.Fields()
	fb, _ := Capabilities{Think: b}.Fields()
	s := func(p *string) string {
		if p == nil {
			return "<nil>"
		}
		return *p
	}
	return s(fa.ThinkStartTag) == s(fb.ThinkStartTag) && s(fa.ThinkEndTagsJSON) == s(fb.ThinkEndTagsJSON) &&
		s(fa.GrammarTriggersJSON) == s(fb.GrammarTriggersJSON) && s(fa.PreservedTokensJSON) == s(fb.PreservedTokensJSON) &&
		fa.ClientBudget == fb.ClientBudget
}
