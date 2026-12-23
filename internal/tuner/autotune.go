package tuner

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// The throughput search (§4.3 item 2): after a heat soak, time edit turns
// across llama-server's settings and keep the fastest valid one.

// SpecMode is one --spec-type with its draft lengths.
type SpecMode struct {
	Type       string // none, ngram-simple, ngram-mod or draft-simple
	NMin, NMax int    // ngram-mod's --spec-ngram-mod-n-min/-max; 0 keeps the build's default (48/64)
}

func (s SpecMode) String() string {
	if s.NMin > 0 || s.NMax > 0 {
		return fmt.Sprintf("%s %d/%d", s.Type, s.NMin, s.NMax)
	}
	return s.Type
}

// SpecModes are the modes searched, none first. ngram-cache is left out:
// it was the slowest mode on both models in Question 5. draft-simple is
// added when a vocabulary-compatible draft model fits.
var SpecModes = []SpecMode{{Type: "none"}, {Type: "ngram-simple"}, {Type: "ngram-mod"}, {Type: "ngram-mod", NMin: 8, NMax: 16}}

// The search's axes (§4.3 item 2).
var (
	GenThreads   = []int{8, 6, 5, 4}
	BatchThreads = []int{8, 6, 4}
	// Depths are the context depths the cache settings are timed at: flash
	// attention's cost grows with depth on this CPU (§4.1).
	Depths = []int{1500, 12000}
)

// ShallowDepth is the depth every other axis is timed at.
const ShallowDepth = 1500

// SpecMargin is how much faster than none a speculative mode must be.
const SpecMargin = 0.05

// Cell is one point of the search.
type Cell struct {
	// Ctx is the context the cell's cache setting passed the fit probe at
	// (each setting is searched at its own, LTRL-265); 0 keeps Base.Ctx.
	Ctx                   int
	Threads, ThreadsBatch int
	Setting               CacheSetting
	UBatch                int
	Spec                  SpecMode
	// SwaFull is the setting's --swa-full from the restore check.
	SwaFull bool
}

func (c Cell) String() string {
	s := fmt.Sprintf("-t %d -tb %d, %s, -ub %d, spec %s", c.Threads, c.ThreadsBatch, c.Setting, c.UBatch, c.Spec)
	if c.Ctx > 0 {
		s = fmt.Sprintf("ctx %d, %s", c.Ctx, s)
	}
	return s
}

// Config returns base with the cell's settings.
func (c Cell) Config(base llama.ServerConfig) llama.ServerConfig {
	if c.Ctx > 0 {
		base.Ctx = c.Ctx
	}
	base.SwaFull = base.SwaFull || c.SwaFull
	base.ThreadsGen, base.ThreadsBatch = c.Threads, c.ThreadsBatch
	base.KVTypeK, base.KVTypeV, base.FlashAttn, base.UBatch = c.Setting.TypeK, c.Setting.TypeV, c.Setting.FlashAttn, c.UBatch
	base.SpecType, base.SpecNgramModNMin, base.SpecNgramModNMax = c.Spec.Type, c.Spec.NMin, c.Spec.NMax
	if c.Spec.Type != "draft-simple" {
		base.DraftPath = ""
	}
	return base
}

// EditTask is one timed edit turn.
type EditTask struct {
	Name string
	// Weight is the task's share of agent edit turns.
	Weight float64
	// OutputTokens is the action length the turn time is scored at, so that
	// cells are compared at the same work whatever each sample wrote.
	OutputTokens int
}

// Tasks are the two edits of §4.3 item 2: one that mostly copies the
// prompt (a whole function renamed), which is what n-gram drafting helps,
// and one that writes new code (a new test file). Agent edit turns in
// Question 5 were 145-607 tokens; both are weighted equally until
// lr model eval measures the real mix.
var Tasks = []EditTask{
	{Name: "rename", Weight: 0.5, OutputTokens: 400},
	{Name: "new-test", Weight: 0.5, OutputTokens: 400},
}

// PromptTokens is the code prefill each edit turn times (§4.3 item 2).
const PromptTokens = 512

// maxPromptN is the most prompt tokens an edit turn may evaluate for its
// prompt speed to count. Above it the server re-read cached context, and
// the average over a whole prompt is not the speed of new tokens at depth.
const maxPromptN = 2 * PromptTokens

// maxBadEdits is how many of a cell's edits at one depth may be wrong
// before the cell is refused (user decision, LTRL-275): at the model's own
// temperature a single wrong edit is often chance, not the setting.
const maxBadEdits = 1

// Sample is one timed edit turn.
type Sample struct {
	PromptN       int // prompt tokens evaluated, without the cached ones
	PromptTPS     float64
	GenN          int
	GenTPS        float64
	DraftN        int
	DraftAccepted int
	// OK means the turn produced a complete action of the right kind whose
	// old_block occurs in the file; Why says what was wrong otherwise.
	OK  bool
	Why string
}

// Runner is llama-server for the search. The real one is ServerRunner;
// tests use a fake.
type Runner interface {
	// Start (re)starts llama-server with cfg and waits until it is healthy.
	Start(ctx context.Context, cfg llama.ServerConfig) error
	// Warm keeps the model generating for d.
	Warm(ctx context.Context, d time.Duration) error
	// Edit runs one edit turn at about depth tokens of context and times it.
	Edit(ctx context.Context, task EditTask, depth int) (Sample, error)
	Stop() error
}

// CellResult is one cell at one depth.
type CellResult struct {
	Cell    Cell
	Depth   int
	Samples map[string][]Sample // by task name
	// TurnS is the weighted turn time in seconds, from each task's median
	// rates: PromptTokens/prompt_tps + OutputTokens/gen_tps. Lower is
	// better.
	TurnS float64
	OK    bool   // at most maxBadEdits samples were not OK
	Why   string // why not
}

// Autotuner runs the search.
type Autotuner struct {
	Runner Runner
	// Base holds what the search does not change: Bin, Host, Port, model,
	// ctx, SwaFull, SlotSavePath, DraftPath.
	Base llama.ServerConfig
	// Fit is the RAM probe's report: its Passing settings and their probed
	// -ub bound the cache-setting axis.
	Fit FitReport
	// DraftFits adds draft-simple when Base.DraftPath is set.
	Soak   time.Duration // before the first timing; default 5 min
	Rewarm time.Duration // after each restart; default 1 min
	Reps   int           // timings per task and cell; default 3, at least 3
	Tasks  []EditTask    // default Tasks
	Now    func() time.Time
	Log    func(format string, args ...any)

	results map[string]*CellResult
	running *llama.ServerConfig
	soaked  bool
}

// Picks are the search's two answers from the same timings (LTRL-265).
// Speed is the fastest valid cell over every passing setting, each at its
// own context. Accuracy is the fastest valid cell at the largest context
// any valid cell has. They are the same cell when one setting wins both.
type Picks struct {
	Speed, Accuracy TuneResult
}

// TuneResult is one pick of the search.
type TuneResult struct {
	Best      Cell
	Cells     []CellResult
	BestAt    map[int]CellResult // the chosen cell at each depth it was timed at
	GenTPS    float64            // the chosen cell's heat-soaked rates at ShallowDepth
	PromptTPS float64
}

func (a *Autotuner) logf(format string, args ...any) {
	if a.Log != nil {
		a.Log(format, args...)
	}
}

func (a *Autotuner) defaults() {
	if a.Soak <= 0 {
		a.Soak = 5 * time.Minute
	}
	if a.Rewarm <= 0 {
		a.Rewarm = time.Minute
	}
	a.Reps = max(a.Reps, 3)
	if a.Tasks == nil {
		a.Tasks = Tasks
	}
	if a.Now == nil {
		a.Now = time.Now
	}
	a.results = map[string]*CellResult{}
}

// ErrNoCell is returned when no cell ran without failing.
var ErrNoCell = errors.New("no setting produced valid edits")

// Tune runs the search and returns its speed pick.
func (a *Autotuner) Tune(ctx context.Context) (TuneResult, error) {
	p, err := a.TunePicks(ctx)
	return p.Speed, err
}

// TunePicks searches one axis at a time, each from the best cell so far:
// generation threads, prefill threads, then cache setting and -ub at both
// depths, then speculative mode. The cache step keeps two cells, the
// fastest (speed) and the fastest at the largest context (accuracy), and
// the speculative step runs for each. A cell with more than maxBadEdits
// bad edits at a depth is never chosen, however fast; a speculative mode
// is chosen only if it beats none by SpecMargin.
func (a *Autotuner) TunePicks(ctx context.Context) (Picks, error) {
	a.defaults()
	if len(a.Fit.Passing) == 0 {
		return Picks{}, errors.New("the RAM fit probe passed no setting")
	}
	defer a.Runner.Stop()
	first := a.Fit.Passing[0]
	cur := Cell{Ctx: first.Ctx, Threads: GenThreads[0], ThreadsBatch: BatchThreads[0], Setting: first.Setting,
		UBatch: first.UBatch, Spec: SpecModes[0], SwaFull: first.SwaFull}

	// pick keeps the fastest valid cell, or with largestCtx the fastest of
	// those at the largest context.
	pick := func(cands []Cell, depths []int, largestCtx bool) (Cell, error) {
		best, bestS := Cell{}, 0.0
		found := false
		for _, c := range cands {
			s, ok, err := a.score(ctx, c, depths)
			if err != nil {
				return Cell{}, err
			}
			if !ok {
				continue
			}
			better := !found
			if found && largestCtx && c.Ctx != best.Ctx {
				better = c.Ctx > best.Ctx
			} else if found {
				better = s < bestS
			}
			if better {
				best, bestS, found = c, s, true
			}
		}
		if !found {
			return Cell{}, fmt.Errorf("%w: %s", ErrNoCell, a.failures(cands, depths))
		}
		return best, nil
	}

	var err error
	// Generation threads.
	var cands []Cell
	for _, t := range GenThreads {
		c := cur
		c.Threads = t
		cands = append(cands, c)
	}
	if cur, err = pick(cands, []int{ShallowDepth}, false); err != nil {
		return Picks{}, err
	}
	// Prefill threads.
	cands = nil
	for _, t := range BatchThreads {
		c := cur
		c.ThreadsBatch = t
		cands = append(cands, c)
	}
	if cur, err = pick(cands, []int{ShallowDepth}, false); err != nil {
		return Picks{}, err
	}
	// Cache setting and -ub, at both depths, each setting at its own
	// context. The accuracy pick reuses the speed pick's timings.
	cands = nil
	for _, run := range a.Fit.Passing {
		for _, ub := range UBatches {
			if ub > run.UBatch {
				continue
			}
			c := cur
			c.Ctx, c.Setting, c.UBatch, c.SwaFull = run.Ctx, run.Setting, ub, run.SwaFull
			cands = append(cands, c)
		}
	}
	speed, err := pick(cands, Depths, false)
	if err != nil {
		return Picks{}, err
	}
	accuracy, err := pick(cands, Depths, true)
	if err != nil {
		return Picks{}, err
	}
	// Speculative mode, for each pick.
	if speed, err = a.spec(ctx, speed); err != nil {
		return Picks{}, err
	}
	if accuracy != speed {
		if accuracy, err = a.spec(ctx, accuracy); err != nil {
			return Picks{}, err
		}
	} else {
		accuracy = speed
	}
	p := Picks{Speed: a.result(speed), Accuracy: a.result(accuracy)}
	a.logf("speed: %s (%.1f / %.1f tok/s)", speed, p.Speed.PromptTPS, p.Speed.GenTPS)
	a.logf("accuracy: %s (%.1f / %.1f tok/s)", accuracy, p.Accuracy.PromptTPS, p.Accuracy.GenTPS)
	return p, nil
}

// spec picks cur's speculative mode: none unless a mode is faster by the
// margin.
func (a *Autotuner) spec(ctx context.Context, cur Cell) (Cell, error) {
	none := cur
	none.Spec = SpecModes[0]
	noneS, noneOK, err := a.score(ctx, none, []int{ShallowDepth})
	if err != nil {
		return Cell{}, err
	}
	modes := SpecModes[1:]
	if a.Base.DraftPath != "" {
		modes = append(slices.Clone(modes), SpecMode{Type: "draft-simple"})
	}
	best, bestS := none, noneS
	for _, m := range modes {
		c := cur
		c.Spec = m
		s, ok, err := a.score(ctx, c, []int{ShallowDepth})
		if err != nil {
			return Cell{}, err
		}
		gain := 1 - s/noneS
		switch {
		case !ok:
			a.logf("spec %s: not chosen, it failed: %s", m, a.results[key(c, ShallowDepth)].Why)
		case !noneOK:
			a.logf("spec %s: not compared, none failed", m)
		case gain < SpecMargin:
			a.logf("spec %s: %.1f%% faster than none, under the %.0f%% margin", m, 100*gain, 100*SpecMargin)
		case s < bestS:
			best, bestS = c, s
		}
	}
	if !noneOK && best == none {
		return Cell{}, fmt.Errorf("%w: spec none failed: %s", ErrNoCell, a.results[key(none, ShallowDepth)].Why)
	}
	return best, nil
}

// result gathers the timings of cur.
func (a *Autotuner) result(cur Cell) TuneResult {
	r := TuneResult{Best: cur, BestAt: map[int]CellResult{}}
	for _, cr := range a.results {
		r.Cells = append(r.Cells, *cr)
		if cr.Cell == cur {
			r.BestAt[cr.Depth] = *cr
		}
	}
	sort.Slice(r.Cells, func(i, j int) bool {
		return r.Cells[i].Cell.String()+fmt.Sprint(r.Cells[i].Depth) < r.Cells[j].Cell.String()+fmt.Sprint(r.Cells[j].Depth)
	})
	r.PromptTPS, r.GenTPS = rates(r.BestAt[ShallowDepth])
	return r
}

func key(c Cell, depth int) string { return fmt.Sprintf("%s@%d", c, depth) }

func (a *Autotuner) failures(cands []Cell, depths []int) string {
	var out []string
	for _, c := range cands {
		for _, d := range depths {
			if cr := a.results[key(c, d)]; cr != nil && !cr.OK {
				out = append(out, fmt.Sprintf("%s at %d: %s", c, d, cr.Why))
			}
		}
	}
	return strings.Join(out, "; ")
}

// score returns the mean weighted turn time over depths, and whether the
// cell was valid at every depth. Cells already timed are not timed again,
// and a cell that failed at one depth is not timed at the next: it cannot
// be chosen, and a deep timing takes about an hour on the host.
func (a *Autotuner) score(ctx context.Context, c Cell, depths []int) (float64, bool, error) {
	var sum float64
	for _, d := range depths {
		cr, err := a.measure(ctx, c, d)
		if err != nil {
			return 0, false, err
		}
		if !cr.OK {
			return 0, false, nil
		}
		sum += cr.TurnS
	}
	return sum / float64(len(depths)), true, nil
}

func (a *Autotuner) measure(ctx context.Context, c Cell, depth int) (*CellResult, error) {
	if cr := a.results[key(c, depth)]; cr != nil {
		return cr, nil
	}
	cfg := c.Config(a.Base)
	if a.running == nil || *a.running != cfg {
		if err := a.Runner.Start(ctx, cfg); err != nil {
			// A setting llama-server will not start with is a failed cell.
			cr := &CellResult{Cell: c, Depth: depth, Why: "start: " + err.Error(), TurnS: 0}
			a.results[key(c, depth)] = cr
			a.running = nil
			a.logf("%s: %s", c, cr.Why)
			return cr, ctx.Err()
		}
		a.running = &cfg
		warm := a.Rewarm
		if !a.soaked {
			warm = a.Soak
		}
		a.logf("%s: warming for %s", c, warm)
		if err := a.Runner.Warm(ctx, warm); err != nil {
			return nil, fmt.Errorf("warming: %w", err)
		}
		a.soaked = true
	}
	cr := &CellResult{Cell: c, Depth: depth, Samples: map[string][]Sample{}, OK: true}
	reread, bad := "", 0
	for rep := 0; rep < a.Reps; rep++ {
		for _, t := range a.Tasks {
			s, err := a.Runner.Edit(ctx, t, depth)
			if err != nil {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				s = Sample{Why: err.Error()}
			}
			if !s.OK {
				bad++
				a.logf("%s at %d: bad edit %d: %s: %s", c, depth, bad, t.Name, s.Why)
				if bad > maxBadEdits && cr.OK {
					cr.OK, cr.Why = false, fmt.Sprintf("%d bad edits, the last %s: %s", bad, t.Name, s.Why)
				}
			}
			if s.PromptN > maxPromptN {
				reread = fmt.Sprintf("%s re-read its whole prompt: %d tokens evaluated, want about %d", t.Name, s.PromptN, PromptTokens)
				a.logf("%s at %d: %s; its prompt speed is not used", c, depth, reread)
				s.PromptTPS = 0
			}
			cr.Samples[t.Name] = append(cr.Samples[t.Name], s)
		}
	}
	for _, t := range a.Tasks {
		p, g := medianRates(cr.Samples[t.Name])
		if p <= 0 || g <= 0 {
			if cr.OK {
				cr.OK, cr.Why = false, cmp.Or(reread, t.Name+": no rates")
			}
			continue
		}
		cr.TurnS += t.Weight * (PromptTokens/p + float64(t.OutputTokens)/g)
	}
	a.results[key(c, depth)] = cr
	a.logf("%s at %d: %.1f s per turn, ok %v %s", c, depth, cr.TurnS, cr.OK, cr.Why)
	return cr, nil
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	v = slices.Clone(v)
	slices.Sort(v)
	if len(v)%2 == 1 {
		return v[len(v)/2]
	}
	return (v[len(v)/2-1] + v[len(v)/2]) / 2
}

// medianRates are the median rates of the good edits.
func medianRates(ss []Sample) (prompt, gen float64) {
	var p, g []float64
	for _, s := range ss {
		if !s.OK {
			continue
		}
		if s.PromptTPS > 0 {
			p = append(p, s.PromptTPS)
		}
		if s.GenTPS > 0 {
			g = append(g, s.GenTPS)
		}
	}
	return median(p), median(g)
}

// rates are a cell's median prefill and generation rates over all tasks.
func rates(cr CellResult) (prompt, gen float64) {
	var all []Sample
	for _, ss := range cr.Samples {
		all = append(all, ss...)
	}
	return medianRates(all)
}

// Tuning is what the search writes into the profile (model_profiles).
type Tuning struct {
	ThreadsGen, ThreadsBatch int
	KVTypeK, KVTypeV         string
	FlashAttn                bool
	UBatch                   int
	SpecType                 string
	SpecNgramModNMin         int // 0 is stored as NULL
	SpecNgramModNMax         int
	AvgGenTPS, AvgPromptTPS  float64
}

// Tuning returns the chosen settings and heat-soaked rates.
func (r TuneResult) Tuning() Tuning {
	c := r.Best
	return Tuning{
		ThreadsGen: c.Threads, ThreadsBatch: c.ThreadsBatch,
		KVTypeK: c.Setting.TypeK, KVTypeV: c.Setting.TypeV, FlashAttn: c.Setting.FlashAttn, UBatch: c.UBatch,
		SpecType: c.Spec.Type, SpecNgramModNMin: c.Spec.NMin, SpecNgramModNMax: c.Spec.NMax,
		AvgGenTPS: r.GenTPS, AvgPromptTPS: r.PromptTPS,
	}
}
