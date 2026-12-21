package tuner

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// CacheSetting is one KV cache configuration the RAM fit probe tries
// (§4.1 item 1, §4.3 item 1).
type CacheSetting struct {
	TypeK, TypeV string
	FlashAttn    bool
}

func (c CacheSetting) String() string {
	fa := "off"
	if c.FlashAttn {
		fa = "on"
	}
	return fmt.Sprintf("K %s, V %s, flash attention %s", c.TypeK, c.TypeV, fa)
}

func (c CacheSetting) options(ctx, ubatch int, swaFull bool) KVOptions {
	fa := "off"
	if c.FlashAttn {
		fa = "on"
	}
	return KVOptions{Ctx: ctx, UBatch: ubatch, SWAFull: swaFull, TypeK: c.TypeK, TypeV: c.TypeV, FlashAttn: fa}
}

// CacheSettings returns the settings to probe, in order, and the fallback
// tried only if none of them passes:
//   - quantized K and V with flash attention on;
//   - q8_0 K and f16 V with flash attention off, since llama-server refuses
//     a quantized V without it; an MLA model cannot mix K and V types, so
//     it gets f16 for both (LTRL-64);
//   - the fallback: f16 K and V with flash attention on.
func (m *Model) CacheSettings() (try []CacheSetting, fallback CacheSetting) {
	off := CacheSetting{TypeK: "q8_0", TypeV: "f16"}
	if m.mla() {
		off.TypeK = "f16"
	}
	return []CacheSetting{{TypeK: "q8_0", TypeV: "q8_0", FlashAttn: true}, off},
		CacheSetting{TypeK: "f16", TypeV: "f16", FlashAttn: true}
}

// UBatches are the -ub values the probe considers, largest first. Compute
// buffers grow with -ub, so a setting that passes at one value passes at
// every smaller one; item 2's search stays at or below the probed value.
var UBatches = []int{512, 256, 128}

// ctxSteps are the context sizes the probe steps down through (§4.3 item 1).
var ctxSteps = []int{24576, 16384, 12288, 8192}

// CtxSteps returns the context sizes to try, largest first: 24,576 and
// 16,384, then 12,288 and 8,192 only with allowSmall. None exceeds the
// model's trained context; with allowSmall a model trained on less than
// 8,192 tokens is tried at its trained context.
func (m *Model) CtxSteps(minCtx int, allowSmall bool) []int {
	train, _ := m.number("context_length")
	var out []int
	for _, c := range ctxSteps {
		if (c >= minCtx || allowSmall) && (train == 0 || uint64(c) <= train) {
			out = append(out, c)
		}
	}
	if allowSmall && train > 0 && train < uint64(ctxSteps[len(ctxSteps)-1]) {
		out = append(out, int(train))
	}
	return out
}

// FitOptions are lr model onboard's choices.
type FitOptions struct {
	MinCtx        int  // [llama] min_ctx, 16,384 by default
	AllowSmallCtx bool // --allow-small-ctx: continue below MinCtx, for evaluation only
	SWAFull       bool // --swa-full, for an SWA model that needs it for KV restore
	// Settings replaces CacheSettings' list and drops the fallback, to probe
	// only some settings.
	Settings []CacheSetting
}

// Failure is one reason a probe failed, named by the metric that failed.
type Failure struct {
	Metric string // kv_arithmetic, cache_setting, load, fill, helper, unit_swap, llama_swap, llama_pgmajfault, oom, psi_full_avg10, mem_available
	Detail string
}

func (f Failure) String() string { return f.Metric + ": " + f.Detail }

// ProbeRun is one setting at one context size.
type ProbeRun struct {
	Setting  CacheSetting
	Ctx      int
	UBatch   int
	Fit      Fit
	Pass     bool
	Failures []Failure
	// Measured is nil when the arithmetic rejected the setting unloaded.
	Measured *Measurement
	// SwaFull is set by the onboarder when the setting's restore check
	// needed --swa-full (§4.3 item 3).
	SwaFull bool
}

// FitReport is the probe's answer for one model.
type FitReport struct {
	Runs []ProbeRun
	// Ctx is the largest context any setting passed at. Passing holds each
	// setting's passing run at min_ctx or above, at its own context, for
	// item 2 to compare (LTRL-265: the speed tuning may pick a smaller,
	// faster context). Below min_ctx (--allow-small-ctx) it holds only the
	// settings that passed at Ctx.
	Ctx      int
	Passing  []ProbeRun
	EvalOnly bool // Ctx is below MinCtx (--allow-small-ctx)
}

// ErrNoFit is wrapped by FitReport.Err when no setting passed.
var ErrNoFit = errors.New("the model does not fit")

// Err names, for each setting, the metrics its last run failed on.
func (r FitReport) Err() error {
	if len(r.Passing) > 0 {
		return nil
	}
	if len(r.Runs) == 0 {
		return fmt.Errorf("%w: nothing was probed", ErrNoFit)
	}
	var parts []string
	last := map[CacheSetting]ProbeRun{}
	var order []CacheSetting
	for _, run := range r.Runs {
		if _, ok := last[run.Setting]; !ok {
			order = append(order, run.Setting)
		}
		last[run.Setting] = run
	}
	for _, s := range order {
		run := last[s]
		var fs []string
		for _, f := range run.Failures {
			fs = append(fs, f.String())
		}
		parts = append(parts, fmt.Sprintf("%s at %d: %s", s, run.Ctx, strings.Join(fs, "; ")))
	}
	return fmt.Errorf("%w: %s", ErrNoFit, strings.Join(parts, " | "))
}

// Measurement is what loading, filling and holding the helper showed.
type Measurement struct {
	// Err is set when the probe could not get as far as the helper;
	// ErrMetric names the step: load, fill or helper.
	Err       error
	ErrMetric string

	FilledTokens int
	PromptTPS    float64 // the fill's prefill rate, for the log
	// Full is the model's own size at full context, before the helper:
	// llama/ memory.stat anon and llama-server's VmRSS and VmHWM. FileMiB is
	// the clean GGUF page cache that memory.current also counts.
	Full Footprint
	// Samples are taken every Interval while the helper holds its memory.
	Samples []ProbeSample
	// Events are the increases in memory.events over the whole probe.
	LlamaEvents, UnitEvents map[string]int64
	HelperOOMKills          int64
	HelperPeakMiB           float64 // the helper cgroup's memory.peak
}

// Footprint is the model's own memory. Never llama/ memory.current or
// memory.peak: with --load-mode none they include about 1.2 GiB of clean
// GGUF page cache (Question 4).
type Footprint struct {
	AnonMiB, FileMiB, RSSMiB, HWMMiB float64
}

// ProbeSample is one reading during the hold.
type ProbeSample struct {
	llama.MemSample
	LlamaSwapBytes int64
}

// Judge applies §4.3 item 1's rules to one measurement: no swap in the
// unit or llama/, no sustained major faults in llama/, no OOM events, PSI
// full avg10 below PSIKill and MemAvailable at or above CritMiB, all while
// the helper holds its whole limit.
func Judge(m Measurement, l llama.MemLimits) []Failure {
	if m.Err != nil {
		return []Failure{{m.ErrMetric, m.Err.Error()}}
	}
	var out []Failure
	add := func(metric, format string, a ...any) { out = append(out, Failure{metric, fmt.Sprintf(format, a...)}) }
	if len(m.Samples) == 0 {
		return []Failure{{"helper", "no samples were taken while the helper held its memory"}}
	}
	if m.HelperOOMKills > 0 {
		add("helper", "the helper was OOM-killed %d times inside its own %.0f MiB limit", m.HelperOOMKills, l.SandboxMemMiB)
	} else if m.HelperPeakMiB < l.SandboxMemMiB-16 {
		add("helper", "the helper reached only %.0f of %.0f MiB", m.HelperPeakMiB, l.SandboxMemMiB)
	}
	var maxUnitSwap, maxLlamaSwap int64
	minAvail, maxPSI := m.Samples[0].MemAvailableMiB, 0.0
	w := llama.MemoryWatchdog{Limits: l}
	thrash, faults0 := false, m.Samples[0].LlamaMajFaults
	for _, s := range m.Samples {
		maxUnitSwap = max(maxUnitSwap, s.UnitSwapBytes)
		maxLlamaSwap = max(maxLlamaSwap, s.LlamaSwapBytes)
		minAvail = min(minAvail, s.MemAvailableMiB)
		maxPSI = max(maxPSI, s.PSIFull10)
		if st, err := w.Observe(s.MemSample, true); err == nil && st.Thrashing {
			thrash = true
		}
	}
	if maxUnitSwap > 0 {
		add("unit_swap", "lightraild.service memory.swap.current reached %d bytes", maxUnitSwap)
	}
	if maxLlamaSwap > 0 {
		add("llama_swap", "llama/ memory.swap.current reached %d bytes", maxLlamaSwap)
	}
	if thrash {
		last := m.Samples[len(m.Samples)-1]
		add("llama_pgmajfault", "llama/ had more than %.0f major faults a second for %s (%d in the hold)",
			l.FaultRate, l.FaultSustain, last.LlamaMajFaults-faults0)
	}
	for _, ev := range []struct {
		name string
		m    map[string]int64
	}{{"llama/", m.LlamaEvents}, {"lightraild.service", m.UnitEvents}} {
		if ev.m["oom"] > 0 || ev.m["oom_kill"] > 0 {
			add("oom", "%s memory.events: oom %d, oom_kill %d", ev.name, ev.m["oom"], ev.m["oom_kill"])
		}
	}
	if maxPSI >= l.PSIKill {
		add("psi_full_avg10", "memory PSI full avg10 reached %.1f (limit %.0f)", maxPSI, l.PSIKill)
	}
	if minAvail < l.CritMiB {
		add("mem_available", "MemAvailable fell to %.0f MiB (limit %.0f)", minAvail, l.CritMiB)
	}
	return out
}

// Prober runs the RAM fit probe (§4.3 item 1). It needs §9.3's cgroup
// tree, so it runs inside lightraild.service (or a unit laid out like it).
type Prober struct {
	// Base holds the host settings: Bin, Host, Port, threads, SlotSavePath.
	// The probe sets the model, context and cache settings; speculation is
	// off, since it does not change the memory a context needs.
	Base   llama.ServerConfig
	Limits llama.MemLimits // CritMiB from [watchdog] mem_crit_mib, SandboxMemMiB 768
	// Measure loads one configuration, fills it and holds the helper.
	// Nil means the real probe (probe.go); tests replace it.
	Measure func(ctx context.Context, cfg llama.ServerConfig) Measurement
	Log     func(format string, args ...any)
}

func (p *Prober) logf(format string, args ...any) {
	if p.Log != nil {
		p.Log(format, args...)
	}
}

// Fit probes the model at path and returns the report; report.Err() says
// whether it fits. The error return is for a probe that could not run.
func (p *Prober) Fit(ctx context.Context, path string, o FitOptions) (FitReport, error) {
	if o.MinCtx <= 0 {
		o.MinCtx = 16384
	}
	m, err := ReadModel(path)
	if err != nil {
		return FitReport{}, err
	}
	steps := m.CtxSteps(o.MinCtx, o.AllowSmallCtx)
	if len(steps) == 0 {
		train, _ := m.number("context_length")
		return FitReport{}, fmt.Errorf("%w: trained context %d is below min_ctx %d; --allow-small-ctx onboards it for evaluation only",
			ErrNoFit, train, o.MinCtx)
	}
	settings, fallback := m.CacheSettings()
	useFallback := o.Settings == nil
	if o.Settings != nil {
		settings = o.Settings
	}

	var r FitReport
	best := map[CacheSetting]int{}
	probe := func(s CacheSetting) error {
		for _, c := range steps {
			run := p.one(ctx, m, path, s, c, o.SWAFull)
			if err := ctx.Err(); err != nil {
				return err
			}
			r.Runs = append(r.Runs, run)
			if run.Pass {
				best[s] = c
				return nil
			}
		}
		return nil
	}
	for _, s := range settings {
		if err := probe(s); err != nil {
			return r, err
		}
	}
	if useFallback && len(best) == 0 && !slices.Contains(settings, fallback) {
		p.logf("no setting passed; trying the fallback, %s", fallback)
		if err := probe(fallback); err != nil {
			return r, err
		}
	}
	for _, c := range best {
		r.Ctx = max(r.Ctx, c)
	}
	floor := o.MinCtx
	if r.Ctx < o.MinCtx {
		floor = r.Ctx
	}
	for _, run := range r.Runs {
		if run.Pass && run.Ctx >= floor {
			r.Passing = append(r.Passing, run)
		}
	}
	r.EvalOnly = len(r.Passing) > 0 && r.Ctx < o.MinCtx
	return r, nil
}

// one probes one setting at one context size: the arithmetic first, then a
// real load at the largest -ub the arithmetic allows.
func (p *Prober) one(ctx context.Context, m *Model, path string, s CacheSetting, c int, swaFull bool) ProbeRun {
	run := ProbeRun{Setting: s, Ctx: c}
	ubs := UBatches
	if s.FlashAttn {
		ubs = UBatches[:1] // no score buffer; llama-server's default
	}
	for _, ub := range ubs {
		f, err := m.Fit(s.options(c, ub, swaFull))
		if err != nil {
			run.UBatch = ub
			run.Failures = []Failure{{"cache_setting", err.Error()}}
			p.logf("%s at %d: refused: %v", s, c, err)
			return run
		}
		run.UBatch, run.Fit = ub, f
		if f.Possible() {
			break
		}
	}
	if !run.Fit.Possible() {
		run.Failures = []Failure{{"kv_arithmetic", fmt.Sprintf(
			"weights %.0f + KV %.0f + scores %.0f MiB at -ub %d leave %.0f of %d MiB", run.Fit.WeightsMiB, run.Fit.KVMiB,
			run.Fit.ScoreMiB, run.UBatch, run.Fit.LeftMiB, BudgetMiB)}}
		p.logf("%s at %d: rejected without loading: %s", s, c, run.Failures[0].Detail)
		return run
	}
	cfg := p.Base
	cfg.ModelPath, cfg.Ctx, cfg.UBatch, cfg.SwaFull = path, c, run.UBatch, swaFull
	cfg.KVTypeK, cfg.KVTypeV, cfg.FlashAttn = s.TypeK, s.TypeV, s.FlashAttn
	cfg.SpecType, cfg.SpecNgramModNMin, cfg.SpecNgramModNMax, cfg.DraftPath = "none", 0, 0, ""
	measure := p.Measure
	if measure == nil {
		measure = p.measure
	}
	start := time.Now()
	p.logf("%s at %d, -ub %d: loading (arithmetic leaves %.0f MiB for compute buffers)", s, c, run.UBatch, run.Fit.LeftMiB)
	meas := measure(ctx, cfg)
	run.Measured = &meas
	run.Failures = Judge(meas, p.Limits)
	run.Pass = len(run.Failures) == 0
	verdict := "passed"
	if !run.Pass {
		verdict = fmt.Sprintf("failed: %v", run.Failures)
	}
	p.logf("%s at %d: %s in %s (anon %.0f MiB, VmHWM %.0f MiB)", s, c, verdict, time.Since(start).Round(time.Second),
		meas.Full.AnonMiB, meas.Full.HWMMiB)
	return run
}
