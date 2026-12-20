package tuner

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/coltonBelfils/lightrail/internal/llama"
	"github.com/coltonBelfils/lightrail/internal/sandbox"
)

// Onboarder runs §4.3 items 1 to 3 for one GGUF file: the RAM fit probe,
// the capability checks and the throughput search. The checks run before
// the search: the search's edit turns need the think profile, and a model
// the checks refuse should not cost hours of tuning first. lightraild runs
// it while it holds the model's memory (lr model onboard).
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
	tune  func(ctx context.Context, a *Autotuner) (TuneResult, error)
	start func(r *ServerRunner, ctx context.Context, cfg llama.ServerConfig) error
}

// OnboardRequest is what lr model onboard asks for.
type OnboardRequest struct {
	Path          string
	MinCtx        int
	AllowSmallCtx bool
}

// Onboarded is everything a profile row needs from onboarding.
type Onboarded struct {
	Fit        FitReport
	Caps       Capabilities
	Fields     ProfileFields
	Tune       TuneResult
	Tuning     Tuning
	PeakRSSMiB int // the passing probe's VmHWM at full context
}

func (o *Onboarder) logf(format string, args ...any) {
	if o.Log != nil {
		o.Log(format, args...)
	}
}

func (o *Onboarder) runner(format Format, think llama.ThinkProfile) *ServerRunner {
	return &ServerRunner{Cgroup: o.Cgroup, Format: format, Think: think}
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
	first := out.Fit.Passing[0]
	if first.Measured != nil {
		out.PeakRSSMiB = int(first.Measured.Full.HWMMiB)
	}
	o.logf("fit: ctx %d, %d passing settings, first %s at -ub %d", out.Fit.Ctx, len(out.Fit.Passing), first.Setting, first.UBatch)

	// Item 3, at the first passing setting.
	base := o.Base
	base.ModelPath, base.Ctx = req.Path, out.Fit.Ctx
	cfg := base
	cfg.ThreadsGen, cfg.ThreadsBatch = GenThreads[0], BatchThreads[0]
	cfg.KVTypeK, cfg.KVTypeV, cfg.FlashAttn, cfg.UBatch = first.Setting.TypeK, first.Setting.TypeV, first.Setting.FlashAttn, first.UBatch
	cfg.SpecType = "none"
	vocab, err := llama.ReadVocab(req.Path)
	if err != nil {
		return out, err
	}
	r := o.runner(format, llama.ThinkProfile{})
	defer r.Stop()
	if err := o.startRunner(ctx, r, cfg); err != nil {
		return out, fmt.Errorf("starting llama-server for the checks: %w", err)
	}
	k := &Checker{Client: r.Client(), Vocab: vocab, Format: format, Thinks: thinks, SlotDir: base.SlotSavePath,
		SWA: m.SlidingWindow(), Log: o.Log,
		SWAFull: func(ctx context.Context) (*llama.Client, error) {
			cfg.SwaFull = true
			return r.Client(), o.startRunner(ctx, r, cfg)
		}}
	check := o.check
	if check == nil {
		check = func(ctx context.Context, k *Checker) (Capabilities, error) { return k.Check(ctx) }
	}
	if out.Caps, err = check(ctx, k); err != nil {
		return out, err
	}
	if out.Fields, err = out.Caps.Fields(); err != nil {
		return out, err
	}
	if err := r.Stop(); err != nil {
		return out, err
	}

	// Item 2.
	base.SwaFull = out.Caps.Restore.SwaFull
	out.Tune, err = o.search(ctx, base, out.Fit, format, out.Caps.Think)
	if err != nil {
		return out, err
	}
	out.Tuning = out.Tune.Tuning()
	return out, nil
}

func (o *Onboarder) search(ctx context.Context, base llama.ServerConfig, fit FitReport, format Format, think llama.ThinkProfile) (TuneResult, error) {
	a := &Autotuner{Runner: o.runner(format, think), Base: base, Fit: fit, Log: o.Log}
	if o.tune != nil {
		return o.tune(ctx, a)
	}
	return a.Tune(ctx)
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
	fit := FitReport{Ctx: p.Ctx, Passing: []ProbeRun{{Setting: p.Setting, Ctx: p.Ctx, UBatch: p.UBatch, Pass: true}}}
	res, err := o.search(ctx, base, fit, format, think)
	if err != nil {
		return Tuning{}, err
	}
	return res.Tuning(), nil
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
