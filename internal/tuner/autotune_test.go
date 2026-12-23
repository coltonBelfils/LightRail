package tuner

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// fakeServer stands in for llama-server under a fake clock. Rates come
// from rate(cfg, depth); ok(cfg, task, n) can fail a sample.
type fakeServer struct {
	now              time.Time
	cfg              *llama.ServerConfig
	events           []string
	soakEnd          time.Time
	edits            int
	rate             func(cfg llama.ServerConfig, depth int) (prompt, gen float64)
	ok               func(cfg llama.ServerConfig, task string, n int) bool
	refuse           func(cfg llama.ServerConfig) bool
	reread           func(cfg llama.ServerConfig, n int) bool // the edit evaluates its whole prompt
	timedEarly       bool
	warmedSinceStart bool
	timed            map[string]bool // "fa<on> ub<n> @<depth>" for each edit timed
}

func (f *fakeServer) Start(ctx context.Context, cfg llama.ServerConfig) error {
	if f.refuse != nil && f.refuse(cfg) {
		f.events = append(f.events, "refused")
		return errors.New("llama-server exited while loading")
	}
	f.cfg = &cfg
	f.now = f.now.Add(10 * time.Second)
	f.warmedSinceStart = false
	f.events = append(f.events, fmt.Sprintf("start t%d tb%d %s/%s fa%v ub%d %s %d/%d", cfg.ThreadsGen, cfg.ThreadsBatch,
		cfg.KVTypeK, cfg.KVTypeV, cfg.FlashAttn, cfg.UBatch, cfg.SpecType, cfg.SpecNgramModNMin, cfg.SpecNgramModNMax))
	return nil
}

func (f *fakeServer) Warm(ctx context.Context, d time.Duration) error {
	if f.soakEnd.IsZero() {
		f.soakEnd = f.now.Add(d)
	}
	f.now = f.now.Add(d)
	f.warmedSinceStart = true
	f.events = append(f.events, "warm "+d.String())
	return nil
}

func (f *fakeServer) Edit(ctx context.Context, task EditTask, depth int) (Sample, error) {
	if f.soakEnd.IsZero() || f.now.Before(f.soakEnd) || !f.warmedSinceStart {
		f.timedEarly = true
	}
	f.edits++
	if f.timed == nil {
		f.timed = map[string]bool{}
	}
	f.timed[fmt.Sprintf("fa%v ub%d @%d", f.cfg.FlashAttn, f.cfg.UBatch, depth)] = true
	p, g := f.rate(*f.cfg, depth)
	f.now = f.now.Add(time.Duration(float64(PromptTokens)/p*float64(time.Second) + 400/g*float64(time.Second)))
	n := PromptTokens
	if f.reread != nil && f.reread(*f.cfg, f.edits) {
		n, p = depth, 3*p // the average over a whole prompt flatters the cell
	}
	s := Sample{PromptN: n, PromptTPS: p, GenN: 400, GenTPS: g, OK: true}
	if f.ok != nil && !f.ok(*f.cfg, task.Name, f.edits) {
		s.OK, s.Why = false, "old_block not found"
	}
	return s, nil
}

func (f *fakeServer) Stop() error { return nil }

// baseRate: 8 threads best for generation, 6 for prefill; flash attention
// on is faster shallow, off is faster deep (§4.2); speculation per mode.
func baseRate(spec map[string]float64) func(llama.ServerConfig, int) (float64, float64) {
	return func(c llama.ServerConfig, depth int) (float64, float64) {
		gen := map[int]float64{8: 5.0, 6: 4.6, 5: 4.2, 4: 3.8}[c.ThreadsGen]
		prompt := map[int]float64{8: 17, 6: 18, 4: 14}[c.ThreadsBatch]
		if c.FlashAttn {
			if depth > 5000 {
				prompt, gen = prompt*0.5, gen*0.6
			} else {
				prompt *= 1.1
			}
		} else if depth > 5000 {
			prompt, gen = prompt*0.75, gen*0.8
		}
		prompt *= map[int]float64{512: 1.0, 256: 0.98, 128: 0.95}[c.UBatch]
		name := c.SpecType
		if c.SpecNgramModNMin > 0 {
			name += "-short"
		}
		if m, ok := spec[name]; ok {
			gen *= m
		}
		return prompt, gen
	}
}

func primaryFit() FitReport {
	return FitReport{Ctx: 16384, Passing: []ProbeRun{
		{Setting: CacheSetting{"q8_0", "q8_0", true}, Ctx: 16384, UBatch: 512, Pass: true},
		{Setting: CacheSetting{"q8_0", "f16", false}, Ctx: 16384, UBatch: 128, Pass: true},
	}}
}

func tuner(f *fakeServer, fit FitReport) *Autotuner {
	return &Autotuner{Runner: f, Fit: fit, Now: func() time.Time { return f.now },
		Base: llama.ServerConfig{Bin: "/usr/local/bin/llama-server", Host: "127.0.0.1", Port: 8081, ModelPath: "/m.gguf", Ctx: 16384, SlotSavePath: "/kv"}}
}

func TestTuneChoosesFastestValidCell(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(map[string]float64{"ngram-mod-short": 1.10, "ngram-simple": 1.02})}
	a := tuner(f, primaryFit())
	r, err := a.Tune(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	want := Cell{Ctx: 16384, Threads: 8, ThreadsBatch: 6, Setting: CacheSetting{"q8_0", "f16", false}, UBatch: 128,
		Spec: SpecMode{Type: "ngram-mod", NMin: 8, NMax: 16}}
	if r.Best != want {
		t.Errorf("best %s\nwant %s", r.Best, want)
	}
	tu := r.Tuning()
	if tu.SpecType != "ngram-mod" || tu.SpecNgramModNMin != 8 || tu.SpecNgramModNMax != 16 || tu.FlashAttn || tu.UBatch != 128 {
		t.Errorf("tuning %+v", tu)
	}
	if math.Abs(r.GenTPS-5.5) > 1e-9 || math.Abs(r.PromptTPS-18*0.95) > 1e-9 || tu.AvgGenTPS != r.GenTPS {
		t.Errorf("rates %v / %v, want the chosen cell's shallow rates 17.1 / 5.5", r.PromptTPS, r.GenTPS)
	}
	if f.timedEarly {
		t.Error("an edit was timed before the soak ended or right after a restart without rewarming")
	}
	// The soak comes first and lasts 5 minutes; every restart rewarms.
	if f.events[0][:5] != "start" || f.events[1] != "warm 5m0s" {
		t.Errorf("first events %v", f.events[:2])
	}
	for i, e := range f.events {
		if strings.HasPrefix(e, "start") && (i+1 >= len(f.events) || !strings.HasPrefix(f.events[i+1], "warm")) {
			t.Errorf("restart %d (%s) not followed by a warm-up", i, e)
		}
	}
	// -ub never exceeds what the fit probe passed; each cell at least 3 reps.
	for _, cr := range r.Cells {
		if !cr.Cell.Setting.FlashAttn && cr.Cell.UBatch > 128 {
			t.Errorf("flash-off cell at -ub %d above the probed 128", cr.Cell.UBatch)
		}
		for name, ss := range cr.Samples {
			if len(ss) < 3 {
				t.Errorf("%s %s: %d samples", cr.Cell, name, len(ss))
			}
		}
	}
	// Flash attention on won shallow but lost on the mean of both depths.
	var onShallow, offShallow float64
	for _, cr := range r.Cells {
		if cr.Depth == 1500 && cr.Cell.Spec.Type == "none" && cr.Cell.Threads == 8 && cr.Cell.ThreadsBatch == 6 {
			if cr.Cell.Setting.FlashAttn && cr.Cell.UBatch == 512 {
				onShallow = cr.TurnS
			}
			if !cr.Cell.Setting.FlashAttn {
				offShallow = cr.TurnS
			}
		}
	}
	if !(onShallow > 0 && onShallow < offShallow) {
		t.Errorf("shallow: on %.1f s, off %.1f s; the test wants on faster shallow", onShallow, offShallow)
	}
}

// A faster mode with two bad edits is not chosen.
func TestTuneSkipsFailingMode(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(map[string]float64{"ngram-mod-short": 1.5, "ngram-mod": 1.08})}
	n := 0
	f.ok = func(c llama.ServerConfig, task string, _ int) bool {
		if c.SpecType == "ngram-mod" && c.SpecNgramModNMin == 8 && task == "rename" {
			n++
			return n != 2 && n != 3 // two rename samples are broken
		}
		return true
	}
	r, err := tuner(f, primaryFit()).Tune(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if r.Best.Spec != (SpecMode{Type: "ngram-mod"}) {
		t.Errorf("spec %s, want ngram-mod (the fastest valid one)", r.Best.Spec)
	}
}

// A mode under the 5% margin is not chosen.
func TestTuneSpecMargin(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(map[string]float64{"ngram-mod-short": 1.04, "ngram-simple": 1.03})}
	r, err := tuner(f, primaryFit()).Tune(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if r.Best.Spec.Type != "none" || r.Tuning().SpecNgramModNMin != 0 {
		t.Errorf("spec %s, want none", r.Best.Spec)
	}
}

// Thread counts that fail are skipped; a setting llama-server refuses is a
// failed cell, not an error; if nothing is valid the error says why.
func TestTuneFailures(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(nil)}
	f.ok = func(c llama.ServerConfig, _ string, _ int) bool { return c.ThreadsGen != 8 }
	f.refuse = func(c llama.ServerConfig) bool { return c.FlashAttn && c.UBatch == 256 }
	r, err := tuner(f, primaryFit()).Tune(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if r.Best.Threads != 6 {
		t.Errorf("threads %d, want 6 (8 failed)", r.Best.Threads)
	}
	f = &fakeServer{now: time.Unix(0, 0), rate: baseRate(nil)}
	f.ok = func(llama.ServerConfig, string, int) bool { return false }
	_, err = tuner(f, primaryFit()).Tune(context.Background())
	if !errors.Is(err, ErrNoCell) || !strings.Contains(err.Error(), "old_block not found") {
		t.Errorf("err %v", err)
	}
	if _, err := tuner(f, FitReport{}).Tune(context.Background()); err == nil {
		t.Error("tuned with no passing fit setting")
	}
}

// A cache cell with too many bad edits at the shallow depth is not timed
// deep: it cannot be chosen, and a deep timing takes about an hour on the
// host.
func TestTuneSkipsDeepAfterShallowFailure(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(nil)}
	f.ok = func(c llama.ServerConfig, task string, _ int) bool {
		return !(c.FlashAttn && c.UBatch == 256 && task == "rename")
	}
	r, err := tuner(f, primaryFit()).Tune(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !f.timed["fatrue ub256 @1500"] || f.timed["fatrue ub256 @12000"] {
		t.Errorf("timed %v; want -ub 256 timed shallow only", f.timed)
	}
	if !f.timed["fatrue ub512 @12000"] || !f.timed["fafalse ub128 @12000"] {
		t.Errorf("timed %v; want the valid cells timed deep", f.timed)
	}
	if r.Best.Setting.FlashAttn && r.Best.UBatch == 256 {
		t.Errorf("best %s has bad edits", r.Best)
	}
}

// With each setting at its own context, the speed pick is the fastest
// cell and the accuracy pick the fastest at the largest context, from the
// same timings; each gets its own speculative step, and each cell runs at
// its setting's context.
func TestTunePicksSpeedAndAccuracy(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(map[string]float64{"ngram-mod-short": 1.10})}
	ctxs := map[string]int{}
	rate := f.rate
	f.rate = func(c llama.ServerConfig, depth int) (float64, float64) {
		ctxs[fmt.Sprint(c.FlashAttn)] = c.Ctx
		return rate(c, depth)
	}
	fit := FitReport{Ctx: 24576, Passing: []ProbeRun{
		{Setting: CacheSetting{"q8_0", "q8_0", true}, Ctx: 24576, UBatch: 512, Pass: true},
		{Setting: CacheSetting{"q8_0", "f16", false}, Ctx: 16384, UBatch: 128, Pass: true, SwaFull: true},
	}}
	a := tuner(f, fit)
	p, err := a.TunePicks(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if s := p.Speed.Best; s.Ctx != 16384 || s.Setting.FlashAttn || !s.SwaFull || s.Spec.NMin != 8 || !s.Config(a.Base).SwaFull || s.Config(a.Base).Ctx != 16384 {
		t.Errorf("speed %s (swa %v)", s, s.SwaFull)
	}
	if c := p.Accuracy.Best; c.Ctx != 24576 || !c.Setting.FlashAttn || c.UBatch != 512 || c.SwaFull || c.Config(a.Base).Ctx != 24576 {
		t.Errorf("accuracy %s", c)
	}
	if ctxs["true"] != 24576 || ctxs["false"] != 16384 {
		t.Errorf("contexts run %v", ctxs)
	}
	if p.Accuracy.GenTPS <= 0 || p.Speed.GenTPS <= 0 {
		t.Errorf("rates %v %v", p.Speed.GenTPS, p.Accuracy.GenTPS)
	}
	// Both picks' speculative steps ran: the accuracy cell was timed with
	// ngram-mod 8/16 too.
	found := false
	for _, cr := range p.Accuracy.Cells {
		if cr.Cell.Ctx == 24576 && cr.Cell.UBatch == 512 && cr.Cell.Spec.NMin == 8 {
			found = true
		}
	}
	if !found {
		t.Error("no speculative step for the accuracy pick")
	}
}

// When every setting passed at the same context, both picks are the same
// cell and the speculative step runs once.
func TestTunePicksSameCell(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(nil)}
	p, err := tuner(f, primaryFit()).TunePicks(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if p.Speed.Best != p.Accuracy.Best {
		t.Errorf("speed %s, accuracy %s", p.Speed.Best, p.Accuracy.Best)
	}
	edits := f.edits
	f2 := &fakeServer{now: time.Unix(0, 0), rate: baseRate(nil)}
	if _, err := tuner(f2, primaryFit()).Tune(context.Background()); err != nil || f2.edits != edits {
		t.Errorf("edits %d with both picks, %d for one (%v)", edits, f2.edits, err)
	}
}

func TestTuneDraftSimpleOnlyWithDraft(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(map[string]float64{"draft-simple": 1.3})}
	a := tuner(f, primaryFit())
	r, _ := a.Tune(context.Background())
	if r.Best.Spec.Type == "draft-simple" {
		t.Fatal("draft-simple tried without a draft model")
	}
	f = &fakeServer{now: time.Unix(0, 0), rate: baseRate(map[string]float64{"draft-simple": 1.3})}
	a = tuner(f, primaryFit())
	a.Base.DraftPath = "/m/draft.gguf"
	r, _ = a.Tune(context.Background())
	if r.Best.Spec.Type != "draft-simple" || r.Best.Config(a.Base).DraftPath != "/m/draft.gguf" {
		t.Errorf("with a draft: %s", r.Best.Spec)
	}
	if c := (Cell{Spec: SpecMode{Type: "none"}}).Config(a.Base); c.DraftPath != "" {
		t.Error("draft path kept for spec none")
	}
}

// A prompt speed measured over a re-read of the whole prompt is not the
// speed of new tokens: one such edit is left out of the cell's rate, and a
// cell with no other prompt speed is refused (LTRL-274).
func TestTuneRefusesReread(t *testing.T) {
	f := &fakeServer{now: time.Unix(0, 0), rate: baseRate(nil)}
	f.reread = func(c llama.ServerConfig, n int) bool {
		return c.FlashAttn && c.UBatch == 256 || n%6 == 1 // every cell's first edit too
	}
	a := tuner(f, primaryFit())
	r, err := a.Tune(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	refused := 0
	for _, c := range r.Cells {
		if c.Cell.Setting.FlashAttn && c.Cell.UBatch == 256 {
			refused++
			if c.OK || !strings.Contains(c.Why, "whole prompt") {
				t.Errorf("%s at %d: ok %v, why %q", c.Cell, c.Depth, c.OK, c.Why)
			}
		} else if !c.OK {
			t.Errorf("%s at %d refused for one re-read: %s", c.Cell, c.Depth, c.Why)
		}
	}
	if refused == 0 || r.Best.UBatch == 256 {
		t.Errorf("best %s, %d cells refused", r.Best, refused)
	}
	if r.PromptTPS > 20 {
		t.Errorf("prompt rate %.1f includes a re-read", r.PromptTPS)
	}
}

// One bad edit at a depth does not rule a cell out, and is left out of its
// rates; the second one does (LTRL-275).
func TestTuneAllowsOneBadEdit(t *testing.T) {
	for _, tc := range []struct {
		bad int // bad edits of the flash-off cell at each depth
		off bool
	}{{0, true}, {1, true}, {2, false}} {
		f := &fakeServer{now: time.Unix(0, 0)}
		n, last := 0, 0
		isBad := func(c llama.ServerConfig) bool { return !c.FlashAttn && c.SpecType == "none" && n <= tc.bad }
		f.rate = func(c llama.ServerConfig, depth int) (float64, float64) {
			if !c.FlashAttn && c.SpecType == "none" {
				if depth != last {
					n, last = 0, depth
				}
				n++
			}
			p, g := baseRate(nil)(c, depth)
			if isBad(c) {
				return 1000, 1000 // must not reach the cell's score
			}
			return p, g
		}
		f.ok = func(c llama.ServerConfig, _ string, _ int) bool { return !isBad(c) }
		var logs []string
		a := tuner(f, primaryFit())
		a.Log = func(format string, args ...any) { logs = append(logs, fmt.Sprintf(format, args...)) }
		r, err := a.Tune(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		if off := !r.Best.Setting.FlashAttn; off != tc.off {
			t.Errorf("%d bad edits: best %s, want flash attention off %v", tc.bad, r.Best, tc.off)
		}
		if tc.off && (r.PromptTPS > 100 || r.GenTPS > 100) {
			t.Errorf("%d bad edits: rates %.1f / %.1f include a bad edit", tc.bad, r.PromptTPS, r.GenTPS)
		}
		for _, c := range r.Cells {
			if !c.Cell.Setting.FlashAttn && c.OK && c.TurnS < 50 {
				t.Errorf("%d bad edits: %s at %d scored %.1f s with a bad edit's speed", tc.bad, c.Cell, c.Depth, c.TurnS)
			}
		}
		if logged := strings.Contains(strings.Join(logs, "\n"), "bad edit"); logged != (tc.bad > 0) {
			t.Errorf("%d bad edits: logged %v", tc.bad, logged)
		}
	}
}
