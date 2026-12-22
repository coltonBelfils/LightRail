package tuner

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/coltonBelfils/lightrail/internal/llama"
	"github.com/coltonBelfils/lightrail/internal/sandbox"
)

// Onboarder runs §4.3 items 1 to 3 for one GGUF file: the RAM fit probe,
// the capability checks for each setting that fits, and the throughput
// search, which gives two tunings (LTRL-265): speed and accuracy. The
// checks run before the search: the search's edit turns need the think
// profile, and a model the checks refuse should not cost hours of tuning
// first. lightraild runs it while it holds the model's memory
// (lr model onboard).
type Onboarder struct {
	// Base holds the host's settings: Bin, Host, Port and SlotSavePath.
	Base   llama.ServerConfig
	Limits llama.MemLimits
	// Cgroup is llama/, where the checks' and the search's llama-server
	// run; nil runs it in the caller's cgroup.
	Cgroup *sandbox.Cgroup
	Log    func(format string, args ...any)

	// Overridable steps, for tests.
	fit   func(ctx context.Context, path string, o FitOptions) (FitReport, error)
	check func(ctx context.Context, k *Checker) (Capabilities, error)
	tune  func(ctx context.Context, a *Autotuner) (Picks, error)
	start func(r *ServerRunner, ctx context.Context, cfg llama.ServerConfig) error
}

// OnboardRequest is what lr model onboard asks for.
type OnboardRequest struct {
	Path          string
	MinCtx        int
	AllowSmallCtx bool
}

// Onboarded is what the profile rows need from onboarding: one tuning for
// speed and one for accuracy (LTRL-265). They can be the same.
type Onboarded struct {
	Fit             FitReport
	Speed, Accuracy Pick
}

// Pick is one tuning and what its profile row stores.
type Pick struct {
	// Run is the chosen setting's fit run: its context, and the -ub it was
	// probed at.
	Run        ProbeRun
	Caps       Capabilities
	Fields     ProfileFields
	Tune       TuneResult
	Tuning     Tuning
	PeakRSSMiB int // the setting's VmHWM at full context in the fit probe
}

func (o *Onboarder) logf(format string, args ...any) {
	if o.Log != nil {
		o.Log(format, args...)
	}
}

func (o *Onboarder) runner(format Format, think llama.ThinkProfile) *ServerRunner {
	return &ServerRunner{Cgroup: o.Cgroup, Format: format, Think: think, Sampling: format.Sampling}
}

func (o *Onboarder) startRunner(ctx context.Context, r *ServerRunner, cfg llama.ServerConfig) error {
	if o.start != nil {
		return o.start(r, ctx, cfg)
	}
	return r.Start(ctx, cfg)
}

// Onboard runs the three items and returns the profile's contents, or the
// first refusal.
func (o *Onboarder) Onboard(ctx context.Context, req OnboardRequest) (Onboarded, error) {
	var out Onboarded
	m, err := ReadModel(req.Path)
	if err != nil {
		return out, err
	}
	// The format first: a model LightRail cannot render is refused before
	// the half-hour probe.
	format, thinks, err := DetectFormat(m)
	if err != nil {
		return out, err
	}
	o.logf("%s: %s format, architecture %s", filepath.Base(req.Path), format.Name, m.Architecture())

	// Item 1.
	fit := o.fit
	if fit == nil {
		fit = (&Prober{Base: o.Base, Limits: o.Limits, Log: o.Log}).Fit
	}
	if out.Fit, err = fit(ctx, req.Path, FitOptions{MinCtx: req.MinCtx, AllowSmallCtx: req.AllowSmallCtx}); err != nil {
		return out, err
	}
	if err := out.Fit.Err(); err != nil {
		return out, err
	}
	for _, run := range out.Fit.Passing {
		o.logf("fit: %s passed at ctx %d, -ub %d", run.Setting, run.Ctx, run.UBatch)
	}
	vocab, err := llama.ReadVocab(req.Path)
	if err != nil {
		return out, err
	}

	// Item 3, for each passing setting: reuse and restore depend on the
	// cache setting. A setting the checks refuse is dropped; the model is
	// refused only if every setting is.
	var checked []ProbeRun
	caps := map[CacheSetting]Capabilities{}
	var refusal error
	for _, run := range out.Fit.Passing {
		c, err := o.checkSetting(ctx, req.Path, m, format, thinks, vocab, run)
		if errors.Is(err, ErrRefused) {
			o.logf("%s at ctx %d: refused by the checks: %v", run.Setting, run.Ctx, err)
			refusal = cmp.Or(refusal, err)
			continue
		}
		if err != nil {
			return out, err
		}
		run.SwaFull = c.Restore.SwaFull
		checked = append(checked, run)
		caps[run.Setting] = c
	}
	if len(checked) == 0 {
		return out, refusal
	}

	// Item 2, over the settings the checks passed. The think profile does
	// not depend on the cache setting.
	searched := out.Fit
	searched.Passing = checked
	base := o.Base
	base.ModelPath, base.Ctx = req.Path, checked[0].Ctx
	picks, err := o.search(ctx, base, searched, format, caps[checked[0].Setting].Think)
	if err != nil {
		return out, err
	}
	for _, p := range []struct {
		dst *Pick
		res TuneResult
	}{{&out.Speed, picks.Speed}, {&out.Accuracy, picks.Accuracy}} {
		for _, run := range checked {
			if run.Setting == p.res.Best.Setting {
				p.dst.Run, p.dst.Caps = run, caps[run.Setting]
			}
		}
		if p.dst.Fields, err = p.dst.Caps.Fields(); err != nil {
			return out, err
		}
		if p.dst.Run.Measured != nil {
			p.dst.PeakRSSMiB = int(p.dst.Run.Measured.Full.HWMMiB)
		}
		p.dst.Tune, p.dst.Tuning = p.res, p.res.Tuning()
	}
	return out, nil
}

// checkSetting runs the capability checks with llama-server at run's
// setting and context.
func (o *Onboarder) checkSetting(ctx context.Context, path string, m *Model, format Format, thinks bool, vocab *llama.Vocab, run ProbeRun) (Capabilities, error) {
	cfg := o.Base
	cfg.ModelPath, cfg.Ctx = path, run.Ctx
	cfg.ThreadsGen, cfg.ThreadsBatch = GenThreads[0], BatchThreads[0]
	cfg.KVTypeK, cfg.KVTypeV, cfg.FlashAttn, cfg.UBatch = run.Setting.TypeK, run.Setting.TypeV, run.Setting.FlashAttn, run.UBatch
	cfg.SpecType = "none"
	o.logf("checks: %s at ctx %d", run.Setting, run.Ctx)
	r := o.runner(format, llama.ThinkProfile{})
	defer r.Stop()
	if err := o.startRunner(ctx, r, cfg); err != nil {
		return Capabilities{}, fmt.Errorf("starting llama-server for the checks: %w", err)
	}
	k := &Checker{Client: r.Client(), Vocab: vocab, Format: format, Thinks: thinks, SlotDir: o.Base.SlotSavePath,
		SWA: m.SlidingWindow(), Sampling: format.Sampling, Log: o.Log,
		SWAFull: func(ctx context.Context) (*llama.Client, error) {
			cfg.SwaFull = true
			return r.Client(), o.startRunner(ctx, r, cfg)
		}}
	check := o.check
	if check == nil {
		check = func(ctx context.Context, k *Checker) (Capabilities, error) { return k.Check(ctx) }
	}
	c, err := check(ctx, k)
	if err != nil {
		return c, err
	}
	return c, r.Stop()
}

func (o *Onboarder) search(ctx context.Context, base llama.ServerConfig, fit FitReport, format Format, think llama.ThinkProfile) (Picks, error) {
	a := &Autotuner{Runner: o.runner(format, think), Base: base, Fit: fit, Log: o.Log}
	if o.tune != nil {
		return o.tune(ctx, a)
	}
	return a.TunePicks(ctx)
}

// TuneProfile is the stored part of a profile a new search needs.
type TuneProfile struct {
	Path    string
	Ctx     int
	Setting CacheSetting
	UBatch  int // the search stays at or below it
	SwaFull bool
	Fields  ProfileFields // the think fields
}

// Retune runs item 2 again for an onboarded profile (lr model tune), with
// its stored cache setting and context: the fit probe and the checks are
// not repeated.
func (o *Onboarder) Retune(ctx context.Context, p TuneProfile) (Tuning, error) {
	m, err := ReadModel(p.Path)
	if err != nil {
		return Tuning{}, err
	}
	format, _, err := DetectFormat(m)
	if err != nil {
		return Tuning{}, err
	}
	think, err := ThinkFromFields(p.Fields)
	if err != nil {
		return Tuning{}, err
	}
	base := o.Base
	base.ModelPath, base.Ctx, base.SwaFull = p.Path, p.Ctx, p.SwaFull
	fit := FitReport{Ctx: p.Ctx, Passing: []ProbeRun{{Setting: p.Setting, Ctx: p.Ctx, UBatch: p.UBatch, Pass: true, SwaFull: p.SwaFull}}}
	res, err := o.search(ctx, base, fit, format, think)
	if err != nil {
		return Tuning{}, err
	}
	return res.Speed.Tuning(), nil
}

// ThinkFromFields rebuilds a think profile from its stored columns.
func ThinkFromFields(f ProfileFields) (llama.ThinkProfile, error) {
	var p llama.ThinkProfile
	if f.ThinkStartTag == nil {
		return p, nil
	}
	p.StartTag, p.ClientBudget = *f.ThinkStartTag, f.ClientBudget
	for _, c := range []struct {
		src *string
		dst any
	}{{f.ThinkEndTagsJSON, &p.EndTags}, {f.GrammarTriggersJSON, &p.Triggers}, {f.PreservedTokensJSON, &p.Preserved}} {
		if c.src == nil {
			continue
		}
		dec := json.NewDecoder(strings.NewReader(*c.src))
		dec.DisallowUnknownFields()
		if err := dec.Decode(c.dst); err != nil {
			return p, fmt.Errorf("stored think profile: %w", err)
		}
	}
	return p, nil
}
