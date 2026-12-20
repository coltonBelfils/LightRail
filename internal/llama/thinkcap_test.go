package llama

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/coltonBelfils/lightrail/internal/api"
)

// fakeVocab tokenizes trusted text roughly as the real models do: each
// special string is one token, every word and every other character one
// more.
type fakeVocab struct {
	ids  map[string]int
	text map[int]string
}

var fakeSpecialRE = regexp.MustCompile(`<\|[a-z_]+\|>|</?think>|\w+|[^\w]`)

func newFakeVocab() *fakeVocab { return &fakeVocab{ids: map[string]int{}, text: map[int]string{}} }

func (v *fakeVocab) TokenizeTrusted(_ context.Context, text string) ([]int, error) {
	var out []int
	for _, piece := range fakeSpecialRE.FindAllString(text, -1) {
		id, ok := v.ids[piece]
		if !ok {
			id = 1000 + len(v.ids)
			v.ids[piece], v.text[id] = id, piece
		}
		out = append(out, id)
	}
	return out, nil
}

func (v *fakeVocab) detok(ids []int) string {
	var b strings.Builder
	for _, id := range ids {
		b.WriteString(v.text[id])
	}
	return b.String()
}

// fakeRequester records each /completion request and answers it with the
// next scripted reply: text that it streams one fake token at a time,
// stopping with stopType unless the delta callback stops it first.
type fakeRequester struct {
	*fakeVocab
	replies []fakeReply
	sent    []Request
}

type fakeReply struct {
	text     string
	stopType string
}

func (f *fakeRequester) Complete(_ context.Context, req Request, onDelta func(Delta) error) (Result, error) {
	f.sent = append(f.sent, req)
	r := f.replies[0]
	f.replies = f.replies[1:]
	ids, _ := f.TokenizeTrusted(context.Background(), r.text)
	res := Result{StopType: r.stopType, Tokens: []int{}}
	for _, id := range ids {
		res.Tokens = append(res.Tokens, id)
		res.Text += f.text[id]
		if onDelta != nil {
			if err := onDelta(Delta{Tokens: []int{id}, Content: f.text[id]}); errors.Is(err, ErrStopStream) {
				res.StopType = StopClient
				return res, nil
			} else if err != nil {
				return Result{}, err
			}
		}
	}
	return res, nil
}

func fieldsJSON(t *testing.T, f map[string]any) map[string]any {
	t.Helper()
	b, err := json.Marshal(f)
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	json.Unmarshal(b, &out)
	return out
}

func grammarOf(t *testing.T, p Phase, o GrammarOptions) string {
	t.Helper()
	g, err := Grammar(p, o)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// The exact request of a one-request turn, for each family and phase.
func TestTurnRequests(t *testing.T) {
	sampling := map[string]any{"temperature": 0.2}
	prompt := []int{1, 2, 3}
	harmonyFields := func(think int) map[string]any {
		return map[string]any{
			"grammar_triggers":           []any{map[string]any{"type": 1.0, "value": "<|channel|>final<|message|>"}, map[string]any{"type": 1.0, "value": "<|constrain|>"}},
			"preserved_tokens":           []any{"<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|constrain|>"},
			"reasoning_budget_tokens":    float64(think),
			"reasoning_budget_start_tag": "<|channel|>analysis<|message|>",
			"reasoning_budget_end_tags":  []any{"<|end|><|start|>assistant<|channel|>final<|message|>", "<|constrain|>"},
			"reasoning_budget_message":   BudgetMessage,
			"grammar_lazy":               true,
			"temperature":                0.2,
		}
	}
	caps := DefaultCaps()
	for _, c := range []struct {
		name     string
		profile  ThinkProfile
		spec     TurnSpec
		prefill  string // text the turn adds before generating
		grammar  string
		nPredict int
		fields   map[string]any // besides grammar
	}{
		{
			name: "non-thinking act", profile: NonThinking,
			spec:    TurnSpec{Phase: PhaseAct, Think: caps.Think[CapAct], Action: caps.Action[CapAct], Sampling: sampling},
			grammar: grammarOf(t, PhaseAct, GrammarOptions{}), nPredict: 2048,
			fields: map[string]any{"grammar_lazy": false, "temperature": 0.2},
		},
		{
			name: "non-thinking review", profile: NonThinking,
			spec:    TurnSpec{Phase: PhaseReview, Options: GrammarOptions{Criteria: 2}, Think: 250, Action: 768},
			grammar: grammarOf(t, PhaseReview, GrammarOptions{Criteria: 2}), nPredict: 768,
			fields: map[string]any{"grammar_lazy": false},
		},
		{
			name: "think act", profile: ThinkTag,
			spec:    TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048, Sampling: sampling},
			grammar: grammarOf(t, PhaseAct, GrammarOptions{Header: ThinkHeader}), nPredict: 250 + 2048 + ForcedTokens,
			fields: map[string]any{
				"grammar_triggers":           []any{map[string]any{"type": 1.0, "value": "</think>"}},
				"preserved_tokens":           []any{"<think>", "</think>"},
				"reasoning_budget_tokens":    250.0,
				"reasoning_budget_start_tag": "<think>",
				"reasoning_budget_end_tags":  []any{"</think>"},
				"reasoning_budget_message":   BudgetMessage,
				"grammar_lazy":               true,
				"temperature":                0.2,
			},
		},
		{
			name: "harmony plan", profile: Harmony,
			spec:    TurnSpec{Phase: PhasePlan, Think: 1000, Action: 512, Sampling: sampling},
			grammar: grammarOf(t, PhasePlan, GrammarOptions{Header: HarmonyHeader}), nPredict: 1000 + 512 + ForcedTokens,
			fields: harmonyFields(1000),
		},
		{
			name: "harmony diagnose in a focus frame", profile: Harmony,
			spec:    TurnSpec{Phase: PhaseFocus, Options: GrammarOptions{FrameDepth: 2}, Think: 900, Action: 512, Sampling: sampling},
			grammar: grammarOf(t, PhaseFocus, GrammarOptions{Header: HarmonyHeader, FrameDepth: 2}), nPredict: 900 + 512 + ForcedTokens,
			fields: harmonyFields(900),
		},
		{
			name: "harmony review", profile: Harmony,
			spec:    TurnSpec{Phase: PhaseReview, Options: GrammarOptions{Criteria: 4}, Think: 250, Action: 768, Sampling: sampling},
			grammar: grammarOf(t, PhaseReview, GrammarOptions{Header: HarmonyHeader, Criteria: 4}), nPredict: 250 + 768 + ForcedTokens,
			fields: harmonyFields(250),
		},
		{
			name: "harmony zero-think commit_plan", profile: Harmony,
			spec:    TurnSpec{Phase: PhaseCommitPlan, Think: 0, Action: 512, Sampling: sampling},
			prefill: "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>",
			grammar: grammarOf(t, PhaseCommitPlan, GrammarOptions{}), nPredict: 512,
			fields: map[string]any{"grammar_lazy": false, "temperature": 0.2},
		},
		{
			name: "think zero-think", profile: ThinkTag,
			spec:    TurnSpec{Phase: PhaseAct, Think: 0, Action: 2048},
			prefill: "<think></think>",
			grammar: grammarOf(t, PhaseAct, GrammarOptions{}), nPredict: 2048,
			fields: map[string]any{"grammar_lazy": false},
		},
		{
			name: "client budget zero-think", profile: ThinkPrefilled,
			spec:    TurnSpec{Phase: PhaseAct, Think: 0, Action: 2048},
			prefill: "<think></think>",
			grammar: grammarOf(t, PhaseAct, GrammarOptions{}), nPredict: 2048,
			fields: map[string]any{"grammar_lazy": false},
		},
		{
			name: "harmony eval baseline", profile: Harmony,
			spec:    TurnSpec{Phase: PhaseAct, Think: -1, Action: 4096},
			grammar: grammarOf(t, PhaseAct, GrammarOptions{Header: HarmonyHeader}), nPredict: 4096,
			fields: func() map[string]any { f := harmonyFields(-1); delete(f, "temperature"); return f }(),
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &fakeRequester{fakeVocab: newFakeVocab(), replies: []fakeReply{{`{"tool": "rollback_attempt", "args": {}}`, "eos"}}}
			tr, err := c.profile.RunTurn(context.Background(), f, prompt, c.spec, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(f.sent) != 1 {
				t.Fatalf("%d requests", len(f.sent))
			}
			req := f.sent[0]
			prefill, _ := f.TokenizeTrusted(context.Background(), c.prefill)
			if !slices.Equal(req.Prompt, append(slices.Clone(prompt), prefill...)) {
				t.Errorf("prompt %v (%q), want the prompt plus %q", req.Prompt, f.detok(req.Prompt[3:]), c.prefill)
			}
			if req.NPredict != c.nPredict {
				t.Errorf("n_predict %d, want %d", req.NPredict, c.nPredict)
			}
			if req.Fields["grammar"] != c.grammar {
				t.Errorf("grammar\n%s\nwant\n%s", req.Fields["grammar"], c.grammar)
			}
			got := fieldsJSON(t, req.Fields)
			delete(got, "grammar")
			if !reflect.DeepEqual(got, c.fields) {
				t.Errorf("fields\n got %v\nwant %v", got, c.fields)
			}
			if c.spec.Think == 0 {
				if _, ok := got["grammar_triggers"]; ok {
					t.Error("a zero-think turn sent triggers")
				}
			}
			if !strings.HasPrefix(f.detok(tr.Tokens), c.prefill) || len(tr.Requests) != 1 || tr.Forced {
				t.Errorf("turn %+v", tr)
			}
		})
	}
}

// A client_budget turn is two requests; phase 2's prompt is phase 1's plus
// what the model wrote and what the client appended, nothing else.
func TestClientBudgetTurn(t *testing.T) {
	prompt := []int{1, 2, 3}
	action := `{"tool": "ready_to_verify", "args": {}}`
	for _, c := range []struct {
		name   string
		think  string // phase 1's stream
		stop   string
		forced bool
		added  string // what phase 2 sees after the prompt
	}{
		{"natural", "the cache is LRU</think> and more", "eos", false, "<think>the cache is LRU</think>"},
		{"forced", "the cache is LRU and", "limit", true, "<think>the cache is LRU and" + BudgetMessage + "</think>"},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &fakeRequester{fakeVocab: newFakeVocab(), replies: []fakeReply{{c.think, c.stop}, {action, "eos"}}}
			var streamed strings.Builder
			tr, err := ThinkPrefilled.RunTurn(context.Background(), f, prompt,
				TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048, Sampling: map[string]any{"temperature": 0.7}},
				func(d Delta) error { streamed.WriteString(d.Content); return nil })
			if err != nil {
				t.Fatal(err)
			}
			if len(f.sent) != 2 || len(tr.Requests) != 2 || tr.Forced != c.forced {
				t.Fatalf("%d requests, forced %v", len(f.sent), tr.Forced)
			}
			p1, p2 := f.sent[0], f.sent[1]
			start, _ := f.TokenizeTrusted(context.Background(), "<think>")
			if !slices.Equal(p1.Prompt, append(slices.Clone(prompt), start...)) || p1.NPredict != 250 {
				t.Errorf("phase 1: prompt %q, n_predict %d", f.detok(p1.Prompt[3:]), p1.NPredict)
			}
			if !reflect.DeepEqual(p1.Fields, map[string]any{"temperature": 0.7}) {
				t.Errorf("phase 1 fields %v", p1.Fields)
			}
			if got := f.detok(p2.Prompt[3:]); got != c.added || !slices.Equal(p2.Prompt[:3], prompt) {
				t.Errorf("phase 2 prompt adds %q, want %q", got, c.added)
			}
			if p2.NPredict != 2048 || p2.Fields["grammar_lazy"] != false || p2.Fields["grammar"] != grammarOf(t, PhaseAct, GrammarOptions{}) {
				t.Errorf("phase 2: n_predict %d, fields %v", p2.NPredict, p2.Fields)
			}
			for _, k := range []string{"grammar_triggers", "reasoning_budget_tokens", "reasoning_budget_message"} {
				if _, ok := p2.Fields[k]; ok {
					t.Errorf("phase 2 sent %s", k)
				}
			}
			if got := f.detok(tr.Tokens); got != c.added+action {
				t.Errorf("turn tokens %q", got)
			}
			if strings.Contains(streamed.String(), " and more") {
				t.Error("phase 1 ran past </think>")
			}
		})
	}
}

func TestThinkProfileCheck(t *testing.T) {
	ctx := context.Background()
	v := newFakeVocab()
	for _, p := range []ThinkProfile{NonThinking, ThinkTag, ThinkPrefilled, Harmony} {
		if err := p.Check(ctx, v); err != nil {
			t.Errorf("%+v: %v", p, err)
		}
	}
	withEnd := Harmony
	withEnd.EndTags = append(slices.Clone(Harmony.EndTags), "<|end|>")
	notSuffix := Harmony
	notSuffix.Triggers = append(slices.Clone(Harmony.Triggers), Trigger{Type: TriggerWord, Value: "<|channel|>final"})
	notPreserved := ThinkTag
	notPreserved.Preserved = []string{"<think>"}
	noTriggers := ThinkTag
	noTriggers.Triggers = nil
	tokenTrigger := ThinkTag
	tokenTrigger.Triggers = []Trigger{{Type: TriggerToken, Value: "</think>"}}
	stray := NonThinking
	stray.EndTags = []string{"</think>"}
	for name, p := range map[string]ThinkProfile{
		"harmony with <|end|>":       withEnd,
		"trigger ending no end tag":  notSuffix,
		"one-token trigger not kept": notPreserved,
		"lazy without triggers":      noTriggers,
		"token trigger":              tokenTrigger,
		"end tag without start":      stray,
	} {
		if err := p.Check(ctx, v); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := withEnd.Check(ctx, v); err == nil || !strings.Contains(err.Error(), "<|end|>") {
		t.Errorf("harmony with <|end|>: %v", err)
	}
}

func TestResolveCaps(t *testing.T) {
	n := func(v int) *int { return &v }
	c, err := ResolveCaps(nil, nil)
	if err != nil || !reflect.DeepEqual(c, DefaultCaps()) {
		t.Fatalf("%+v %v", c, err)
	}
	profile := &api.PhaseCaps{MaxPlanTurns: 6, MaxThinkTokens: api.PhaseTokens{Plan: n(1500), Act: n(400)}}
	task := &api.PhaseCaps{MaxPlanTurns: 12, MaxThinkTokens: api.PhaseTokens{Act: n(0)}, MaxActionTokens: api.PhaseTokens{Review: n(900)}}
	c, err = ResolveCaps(profile, task)
	if err != nil {
		t.Fatal(err)
	}
	if c.MaxPlanTurns != 12 || c.MaxActTurns != 10 || c.Think[CapPlan] != 1500 || c.Think[CapAct] != 0 ||
		c.Think[CapDiagnose] != 900 || c.Action[CapReview] != 900 || c.Action[CapAct] != 2048 {
		t.Errorf("%+v", c)
	}
	if DefaultCaps().Think[CapAct] != 250 {
		t.Error("ResolveCaps changed the defaults")
	}
	// ACT at the default 2,048 action tokens leaves 2,560 - 2,048 - 32 =
	// 480 think tokens.
	if _, err := ResolveCaps(&api.PhaseCaps{MaxThinkTokens: api.PhaseTokens{Act: n(480)}}); err != nil {
		t.Errorf("480: %v", err)
	}
	if _, err := ResolveCaps(&api.PhaseCaps{MaxThinkTokens: api.PhaseTokens{Act: n(481)}}); err == nil {
		t.Error("481 think tokens in ACT fit Zone 3")
	}
}

func TestStopStreamKeepsWhatArrived(t *testing.T) {
	fs := newFakeServer(t, raw(
		`{"content":"a","tokens":[1],"stop":false,"tokens_predicted":1}`,
		`{"content":"</think>","tokens":[2],"stop":false,"tokens_predicted":2}`,
		`{"content":"b","tokens":[3],"stop":false,"tokens_predicted":3}`,
	))
	fs.hold = true
	res, err := NewClient(fs.URL, nil).Complete(context.Background(), Request{Prompt: []int{9}, NPredict: 10}, func(d Delta) error {
		if d.Content == "</think>" {
			return ErrStopStream
		}
		return nil
	})
	if err != nil || !slices.Equal(res.Tokens, []int{1, 2}) || res.StopType != StopClient || res.Text != "a</think>" {
		t.Errorf("%+v %v", res, err)
	}
}
