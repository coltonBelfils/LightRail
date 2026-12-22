package tuner

import (
	"context"
	"errors"
	"fmt"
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
			if k.Sampling["top_k"] != 20 {
				t.Errorf("checker sampling %v", k.Sampling)
			}
			if k.Format.Name != "chatml" || k.Thinks {
				t.Errorf("checker %s %v", k.Format.Name, k.Thinks)
			}
			return Capabilities{Think: llama.NonThinking, PhaseCaps: DefaultPhaseCaps()}, nil
		},
		tune: func(_ context.Context, a *Autotuner) (Picks, error) {
			steps = append(steps, "tune")
			if r := a.Runner.(*ServerRunner); r.Sampling["top_k"] != 20 {
				t.Errorf("search sampling %v", r.Sampling)
			}
			if a.Base.Ctx != 16384 || len(a.Fit.Passing) != 1 {
				t.Errorf("tuner %+v", a.Base)
			}
			r := TuneResult{Best: Cell{Ctx: 16384, Threads: 8, ThreadsBatch: 8, Setting: passing.Setting, UBatch: 128, Spec: SpecModes[0]}, GenTPS: 5.1}
			return Picks{Speed: r, Accuracy: r}, nil
		},
	}
	got, err := o.Onboard(context.Background(), OnboardRequest{Path: onboardFile(t, "qwen3moe", "<|im_start|>"), MinCtx: 16384})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"fit", "start", "check", "tune"}; !slicesEqual(steps, want) {
		t.Errorf("steps %v, want %v", steps, want)
	}
	for _, p := range []Pick{got.Speed, got.Accuracy} {
		if p.PeakRSSMiB != 13787 || p.Run.Ctx != 16384 || p.Tuning.SpecType != "none" || p.Tuning.UBatch != 128 || p.Fields.ThinkStartTag != nil {
			t.Errorf("pick %+v", p)
		}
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

// Each setting that fits is checked at its own context; one the checks
// refuse is left out of the search, and each pick carries its own fit run.
func TestOnboardChecksEachSetting(t *testing.T) {
	on := ProbeRun{Setting: CacheSetting{TypeK: "q8_0", TypeV: "q8_0", FlashAttn: true}, Ctx: 24576, UBatch: 512, Pass: true,
		Measured: &Measurement{Full: Footprint{HWMMiB: 13683}}}
	off := ProbeRun{Setting: CacheSetting{TypeK: "q8_0", TypeV: "f16"}, Ctx: 16384, UBatch: 128, Pass: true,
		Measured: &Measurement{Full: Footprint{HWMMiB: 13793}}}
	gemma := ProbeRun{Setting: CacheSetting{TypeK: "f16", TypeV: "f16", FlashAttn: true}, Ctx: 16384, UBatch: 512, Pass: true}
	var started []string
	refuse := map[int]bool{}
	o := &Onboarder{
		Base: llama.ServerConfig{SlotSavePath: t.TempDir()},
		fit: func(context.Context, string, FitOptions) (FitReport, error) {
			return FitReport{Ctx: 24576, Passing: []ProbeRun{on, off, gemma}}, nil
		},
		start: func(_ *ServerRunner, _ context.Context, cfg llama.ServerConfig) error {
			started = append(started, fmt.Sprintf("%d %v %s", cfg.Ctx, cfg.FlashAttn, cfg.KVTypeK))
			return nil
		},
		check: func(_ context.Context, k *Checker) (Capabilities, error) {
			n := len(started)
			if refuse[n] {
				return Capabilities{}, refused("restore was not exact")
			}
			return Capabilities{Think: llama.NonThinking, PhaseCaps: DefaultPhaseCaps(), Restore: RestoreCheck{SwaFull: n == 2}}, nil
		},
		tune: func(_ context.Context, a *Autotuner) (Picks, error) {
			if len(a.Fit.Passing) != 2 || a.Fit.Passing[0].Setting != on.Setting || a.Fit.Passing[0].SwaFull ||
				a.Fit.Passing[1].Setting != off.Setting || !a.Fit.Passing[1].SwaFull {
				t.Errorf("searched %+v", a.Fit.Passing)
			}
			return Picks{
				Speed:    TuneResult{Best: Cell{Ctx: 16384, Setting: off.Setting, UBatch: 128, Spec: SpecModes[0]}},
				Accuracy: TuneResult{Best: Cell{Ctx: 24576, Setting: on.Setting, UBatch: 512, Spec: SpecModes[2]}},
			}, nil
		},
	}
	refuse[3] = true // the third setting's checks refuse it
	got, err := o.Onboard(context.Background(), OnboardRequest{Path: onboardFile(t, "qwen3moe", "<|im_start|>"), MinCtx: 16384})
	if err != nil {
		t.Fatal(err)
	}
	if !slicesEqual(started, []string{"24576 true q8_0", "16384 false q8_0", "16384 true f16"}) {
		t.Errorf("checks started %v", started)
	}
	if got.Speed.Run.Ctx != 16384 || got.Speed.PeakRSSMiB != 13793 || !got.Speed.Fields.SwaFull || got.Speed.Tuning.FlashAttn {
		t.Errorf("speed %+v", got.Speed)
	}
	if got.Accuracy.Run.Ctx != 24576 || got.Accuracy.PeakRSSMiB != 13683 || got.Accuracy.Fields.SwaFull || got.Accuracy.Tuning.SpecType != "ngram-mod" {
		t.Errorf("accuracy %+v", got.Accuracy)
	}

	// Refused at every setting: the model is refused, with no search.
	started = nil
	refuse = map[int]bool{1: true, 2: true, 3: true}
	o.tune = func(context.Context, *Autotuner) (Picks, error) {
		t.Error("searched a refused model")
		return Picks{}, nil
	}
	if _, err := o.Onboard(context.Background(), OnboardRequest{Path: onboardFile(t, "qwen3moe", "<|im_start|>"), MinCtx: 16384}); !errors.Is(err, ErrRefused) {
		t.Errorf("err %v", err)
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
	o := &Onboarder{tune: func(_ context.Context, a *Autotuner) (Picks, error) {
		r := a.Runner.(*ServerRunner)
		if r.Format.Name != "harmony" || len(r.Think.Triggers) != len(llama.Harmony.Triggers) || r.Think.StartTag != llama.Harmony.StartTag {
			t.Errorf("runner %s %+v", r.Format.Name, r.Think)
		}
		if a.Base.Ctx != 16384 || !a.Base.SwaFull || a.Fit.Passing[0].UBatch != 512 || !a.Fit.Passing[0].Setting.FlashAttn {
			t.Errorf("base %+v fit %+v", a.Base, a.Fit)
		}
		res := TuneResult{Best: Cell{Threads: 8, ThreadsBatch: 8, Spec: SpecMode{Type: "ngram-mod", NMin: 8, NMax: 16}}}
		return Picks{Speed: res, Accuracy: res}, nil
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
