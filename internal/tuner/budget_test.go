package tuner

import (
	"errors"
	"math"
	"testing"
)

// primaryRates are Qwen3-Coder UD-IQ3_XXS with the primary's settings, from
// §4.2's long-context table and Question 4's fill (2026-12-19).
var primaryRates = Rates{
	{1300, 18.4, 5.2}, {3200, 14.0, 4.4}, {5300, 11.7, 3.7}, {8500, 9.2, 3.0},
	{11800, 7.4, 2.5}, {14300, 6.4, 2.2}, {16100, 5.6, 2.0},
}

func near(t *testing.T, what string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %.1f, want %.1f ± %.1f", what, got, want, tol)
	}
}

// §4.3 item 4's worked estimate.
func TestEstimateMatchesTheSpec(t *testing.T) {
	e, err := EstimateRun(primaryRates, StandardWorkload(16384, 2700, 0))
	if err != nil {
		t.Fatal(err)
	}
	near(t, "mean turn (s)", e.TurnS, 157, 3)
	near(t, "turns (min)", e.TurnsS/60, 104, 2)
	if e.Compactions != 4 {
		t.Errorf("%d compactions, want 4", e.Compactions)
	}
	near(t, "compactions (min)", e.CompactionS/60, 21, 1.5)
	near(t, "cold prefill (min)", e.ColdPrefillS/60, 2.6, 0.3)
	near(t, "before tests (min)", e.BeforeTestsS()/60, 128, 3)
	if e.BeforeTestsS() <= 7200 {
		t.Error("40 turns fit 7,200 s; §4.3 item 4 says they do not")
	}
}

func TestVerificationIsAdded(t *testing.T) {
	w := StandardWorkload(16384, 2700, 0)
	w.BaselineS, w.VerifyEachS, w.Verifies, w.EvidenceS, w.AmendedBaselinesS = 60, 90, 3, 45, 30
	e, err := EstimateRun(primaryRates, w)
	if err != nil {
		t.Fatal(err)
	}
	if e.VerifyS != 60+3*90+45+30 || e.TotalS != e.BeforeTestsS()+e.VerifyS {
		t.Errorf("got %+v", e)
	}
}

func TestRatesAreReadAtDepth(t *testing.T) {
	p, g := primaryRates.at(1300)
	if p != 18.4 || g != 5.2 {
		t.Errorf("at a measured depth: %v %v", p, g)
	}
	p, _ = primaryRates.at((8500 + 11800) / 2.0)
	near(t, "interpolated prompt tok/s", p, (9.2+7.4)/2, 1e-9)
	if p, _ := primaryRates.at(0); p != 18.4 {
		t.Errorf("above the first depth: %v", p)
	}
	if p, _ := primaryRates.at(20000); p != 5.6 {
		t.Errorf("past the last depth: %v", p)
	}
	// Deeper turns are slower, so the same turn later in the log costs more.
	if a, b := primaryRates.seconds(2000, 600, true), primaryRates.seconds(12000, 600, true); a >= b {
		t.Errorf("600 tokens at 2,000: %.0f s, at 12,000: %.0f s", a, b)
	}
}

func TestNoBudgetWithoutMeasuredRates(t *testing.T) {
	w := StandardWorkload(16384, 2700, 0)
	for name, r := range map[string]Rates{
		"none":           nil,
		"one depth":      {{1300, 18.4, 5.2}},
		"zero rate":      {{1300, 18.4, 5.2}, {8000, 0, 3}},
		"NaN":            {{1300, 18.4, 5.2}, {8000, math.NaN(), 3}},
		"infinite":       {{1300, math.Inf(1), 5.2}, {8000, 9, 3}},
		"out of order":   {{8000, 9, 3}, {1300, 18.4, 5.2}},
		"same depth":     {{1300, 18.4, 5.2}, {1300, 9, 3}},
		"negative depth": {{-1, 18.4, 5.2}, {1300, 9, 3}},
	} {
		if _, err := EstimateRun(r, w); err == nil {
			t.Errorf("%s: an estimate was made", name)
		}
		if _, _, err := DefaultBudget(r, w); err == nil {
			t.Errorf("%s: a budget was derived", name)
		}
	}
	if _, err := EstimateRun(nil, w); !errors.Is(err, ErrNoRates) {
		t.Errorf("no rates: %v", err)
	}
}

func TestWorkloadMustFitTheLog(t *testing.T) {
	w := StandardWorkload(16384, 2700, 0)
	w.OutputTokens = 9000
	if _, err := EstimateRun(primaryRates, w); err == nil {
		t.Error("a turn larger than the log was estimated")
	}
	w = StandardWorkload(16384, 2700, 0)
	w.Turns = -1
	if _, err := EstimateRun(primaryRates, w); err == nil {
		t.Error("negative turns were estimated")
	}
}

func TestDefaultBudget(t *testing.T) {
	// The primary needs about 128 + 30 minutes: under the 10,800 s floor.
	turns, wall, err := DefaultBudget(primaryRates, StandardWorkload(16384, 2700, 0))
	if err != nil {
		t.Fatal(err)
	}
	if turns != 40 || wall != DefaultWallSeconds {
		t.Errorf("primary: %d turns, %d s", turns, wall)
	}
	// A model that is half as fast needs more, rounded up to 15 minutes, and
	// its derived budget covers its own estimate.
	slow := make(Rates, len(primaryRates))
	for i, r := range primaryRates {
		slow[i] = Rate{r.Depth, r.PromptTPS / 2, r.GenTPS / 2}
	}
	w := StandardWorkload(16384, 2700, 0)
	_, wall, err = DefaultBudget(slow, w)
	if err != nil {
		t.Fatal(err)
	}
	e, _ := EstimateRun(slow, w)
	if wall%900 != 0 || float64(wall) < e.BeforeTestsS()+TestAllowanceS || float64(wall) >= e.BeforeTestsS()+TestAllowanceS+900 {
		t.Errorf("slow model: %d s for an estimate of %.0f s plus %d s of tests", wall, e.BeforeTestsS(), TestAllowanceS)
	}
	// Thinking adds to every turn.
	_, thinking, _ := DefaultBudget(slow, StandardWorkload(16384, 2700, 300))
	if thinking <= wall {
		t.Errorf("300 thinking tokens a turn: %d s, without: %d s", thinking, wall)
	}
}
