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
			"grammar_triggers":           []any{map[string]any{"type": 1.0, "value": "<|channel|>final<|message|>"}, map[string]any{"type": 1.0, "value": "<|constrain|>"}, map[string]any{"type": 1.0, "value": "<|channel|>commentary to"}},
			"preserved_tokens":           []any{"<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|constrain|>"},
			"reasoning_budget_tokens":    float64(think),
			"reasoning_budget_start_tag": "<|channel|>analysis<|message|>",
			"reasoning_budget_end_tags":  []any{"<|end|><|start|>assistant<|channel|>final<|message|>", "<|constrain|>", "<|channel|>commentary to"},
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
			reply := `{"tool": "rollback_attempt", "args": {}}`
			if c.profile.Thinking() && c.spec.Think != 0 {
				reply = c.profile.StartTag + "fine" + c.profile.EndTags[0] + reply
			}
			f := &fakeRequester{fakeVocab: newFakeVocab(), replies: []fakeReply{{reply, "eos"}}}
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
			if !strings.HasPrefix(f.detok(tr.Tokens), c.prefill) || len(tr.Requests) != 1 || tr.Forced || tr.Unarmed != nil {
				t.Errorf("turn %+v", tr)
			}
			if a, err := tr.Action(); err != nil || string(a) != `{"tool": "rollback_attempt", "args": {}}` {
				t.Errorf("action %s, %v", a, err)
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

// zeroThinkReply is a server's answer to the guard's zero-think retry.
var zeroThinkReply = raw(
	`{"content":"{\"tool\": \"rollback_attempt\", \"args\": {}}","tokens":[77],"stop":false,"tokens_predicted":1}`,
	`{"content":"","tokens":[],"stop":true,"stop_type":"eos","tokens_predicted":1}`,
)

// The Layer 0 captures where the guard fired: the request is abandoned at
// token 16 and the turn retried once as zero-think, keeping nothing of the
// first request.
func TestGuardAbortsUnarmedCaptures(t *testing.T) {
	// The profile the gpt-oss capture ran with. Its "commentary to=" header
	// is a trigger since LTRL-272.
	captured := Harmony
	captured.EndTags, captured.Triggers = Harmony.EndTags[:2], Harmony.Triggers[:2]
	for _, c := range []struct {
		fixture string
		profile ThinkProfile
	}{
		{"glm-unarmed-guarded", ThinkTag}, // GLM as a <think> model that never wrote <think>
		{"gpt-oss-skip-analysis-unarmed", captured},
	} {
		t.Run(c.fixture, func(t *testing.T) {
			fx := loadFixture(t, c.fixture)
			fs := newFakeServer(t, nil)
			fs.queue = [][]json.RawMessage{fx.chunks, zeroThinkReply}
			fs.hold = true
			client := NewClient(fs.URL, fx.eog)
			prompt := []int{1, 2, 3}
			tr, err := c.profile.RunTurn(context.Background(), client, prompt, TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if tr.Unarmed == nil || !slices.Equal(tr.Unarmed.Tokens, fx.expect[:GuardTokens]) {
				t.Fatalf("unarmed %+v, want the capture's first %d tokens", tr.Unarmed, GuardTokens)
			}
			if len(fs.bodies) != 2 || len(tr.Requests) != 1 {
				t.Fatalf("%d requests sent, %d kept", len(fs.bodies), len(tr.Requests))
			}
			first, retry := fs.bodies[0], fs.bodies[1]
			if first["grammar_lazy"] != true || retry["grammar_lazy"] != false {
				t.Errorf("lazy: first %v, retry %v", first["grammar_lazy"], retry["grammar_lazy"])
			}
			for _, k := range []string{"grammar_triggers", "reasoning_budget_tokens", "reasoning_budget_start_tag"} {
				if _, ok := retry[k]; ok {
					t.Errorf("the retry sent %s", k)
				}
			}
			closed, _ := client.TokenizeTrusted(context.Background(), c.profile.ClosedThink())
			wantPrompt := append(slices.Clone(prompt), closed...)
			if got := intsOf(retry["prompt"]); !slices.Equal(got, wantPrompt) {
				t.Errorf("retry prompt %v, want %v (never the start tag alone)", got, wantPrompt)
			}
			if !slices.Equal(tr.Tokens, append(closed, 77)) {
				t.Errorf("turn tokens %v", tr.Tokens)
			}
			if a, err := tr.Action(); err != nil || string(a) != `{"tool": "rollback_attempt", "args": {}}` {
				t.Errorf("action %s, %v", a, err)
			}
		})
	}
}

func intsOf(v any) []int {
	var out []int
	for _, x := range v.([]any) {
		out = append(out, int(x.(float64)))
	}
	return out
}

// The armed capture runs to the end, and its action follows
// <|constrain|>json<|message|>.
func TestGuardPassesArmedCapture(t *testing.T) {
	fx := loadFixture(t, "gpt-oss-constrain-caught")
	fs := newFakeServer(t, fx.chunks)
	tr, err := Harmony.RunTurn(context.Background(), NewClient(fs.URL, fx.eog), []int{1}, TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if tr.Unarmed != nil || len(fs.bodies) != 1 || tr.Truncated {
		t.Fatalf("%+v", tr)
	}
	a, err := tr.Action()
	if err != nil || !strings.HasPrefix(string(a), "{") {
		t.Errorf("action %s, %v (text %q)", a, err, tr.Last().Text)
	}
}

// The header that failed gpt-oss's tuning cells (LTRL-272) is an answer
// header; a commentary note before the answer is not.
func TestActionAfterRecipientHeader(t *testing.T) {
	const action = `{"tool": "rollback_attempt", "args": {}}`
	const think = "<|channel|>analysis<|message|>Need create pad_test.go.<|end|><|start|>assistant"
	for _, c := range []struct {
		text string
		ok   bool
	}{
		{think + "<|channel|>commentary to=repo_browser.edit code<|message|>" + action, true},
		{think + "<|channel|>commentary to=assistant <|constrain|>json<|message|>" + action, true},
		{think + "<|channel|>commentary<|message|>A note.<|end|><|start|>assistant<|channel|>final<|message|>" + action, true},
		{think + "<|channel|>commentary<|message|>" + action, false},
		{think + "<|channel|>commentary to=repo_browser.edit code<|message|>" + action + " and more", false},
	} {
		fs := newFakeServer(t, append(chunkStream(c.text), stopChunk("eos", 1)))
		tr, err := Harmony.RunTurn(context.Background(), NewClient(fs.URL, nil), []int{1}, TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048}, nil)
		if err != nil {
			t.Fatal(err)
		}
		a, err := tr.Action()
		if (err == nil) != c.ok || (c.ok && string(a) != action) {
			t.Errorf("%q: action %s, %v", c.text, a, err)
		}
	}
}

func chunkStream(pieces ...string) []json.RawMessage {
	var out []json.RawMessage
	for i, p := range pieces {
		b, _ := json.Marshal(map[string]any{"content": p, "tokens": []int{100 + i}, "stop": false, "tokens_predicted": i + 1})
		out = append(out, b)
	}
	return out
}

func stopChunk(stopType string, predicted int) json.RawMessage {
	b, _ := json.Marshal(map[string]any{"content": "", "tokens": []int{}, "stop": true, "stop_type": stopType, "tokens_predicted": predicted})
	return b
}

// A "{" in the first 16 tokens is not a start tag or a trigger.
func TestGuardIgnoresBrace(t *testing.T) {
	pieces := []string{"{", `"`, "tool", `"`, ":"}
	for len(pieces) < 20 {
		pieces = append(pieces, " x")
	}
	fs := newFakeServer(t, nil)
	fs.queue = [][]json.RawMessage{chunkStream(pieces...), zeroThinkReply}
	fs.hold = true
	tr, err := ThinkTag.RunTurn(context.Background(), NewClient(fs.URL, nil), []int{1}, TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if tr.Unarmed == nil || len(tr.Unarmed.Tokens) != GuardTokens || len(fs.bodies) != 2 {
		t.Errorf("unarmed %+v, %d requests", tr.Unarmed, len(fs.bodies))
	}
}

// A start tag or trigger in time lets the request run; a short unarmed
// reply is retried like a long one.
func TestGuardEdges(t *testing.T) {
	late := []string{}
	for range GuardTokens - 1 {
		late = append(late, "a")
	}
	late = append(late, "</think>", `{"tool": "rollback_attempt", "args": {}}`)
	fs := newFakeServer(t, append(chunkStream(late...), stopChunk("eos", len(late))))
	tr, err := ThinkTag.RunTurn(context.Background(), NewClient(fs.URL, nil), []int{1}, TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048}, nil)
	if err != nil || tr.Unarmed != nil || len(fs.bodies) != 1 {
		t.Fatalf("trigger at token 16: %+v %v", tr, err)
	}
	if a, err := tr.Action(); err != nil || string(a) != `{"tool": "rollback_attempt", "args": {}}` {
		t.Errorf("action %s, %v", a, err)
	}

	short := newFakeServer(t, nil)
	short.queue = [][]json.RawMessage{append(chunkStream("Sure", "!"), stopChunk("eos", 2)), zeroThinkReply}
	tr, err = Harmony.RunTurn(context.Background(), NewClient(short.URL, nil), []int{1}, TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048}, nil)
	if err != nil || tr.Unarmed == nil || len(short.bodies) != 2 {
		t.Errorf("short unarmed reply: %+v %v", tr, err)
	}

	// Non-lazy requests have no guard.
	plain := newFakeServer(t, append(chunkStream(late...), stopChunk("eos", len(late))))
	if tr, err := NonThinking.RunTurn(context.Background(), NewClient(plain.URL, nil), []int{1}, TurnSpec{Phase: PhaseAct, Action: 2048}, nil); err != nil || tr.Unarmed != nil {
		t.Errorf("non-thinking: %+v %v", tr, err)
	}
}

// An action cut off at n_predict or inside a character is reported as
// truncated and never returned as an action.
func TestTruncatedTurns(t *testing.T) {
	cut := chunkStream(`{"tool": "edit", "args": {"op": "create", "path": "a.go", "content": "pack`)
	for _, stream := range [][]json.RawMessage{
		append(slices.Clone(cut), stopChunk("limit", 1)),
		append(slices.Clone(cut), stopChunk("eos", 3)), // two IDs never sent: cut mid-character
	} {
		fs := newFakeServer(t, stream)
		tr, err := NonThinking.RunTurn(context.Background(), NewClient(fs.URL, nil), []int{1}, TurnSpec{Phase: PhaseAct, Action: 2048}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !tr.Truncated {
			t.Errorf("not truncated: %+v", tr.Last())
		}
		if a, err := tr.Action(); !errors.Is(err, ErrTruncated) || a != nil {
			t.Errorf("action %s, err %v", a, err)
		}
	}
	// A complete action is not truncated, whatever came before it.
	ok := chunkStream("<|channel|>analysis<|message|>x<|constrain|>", "json<|message|>", ` {"tool": "rollback_attempt", "args": {}}`)
	fs := newFakeServer(t, append(ok, stopChunk("eos", 3)))
	tr, err := Harmony.RunTurn(context.Background(), NewClient(fs.URL, nil), []int{1}, TurnSpec{Phase: PhaseAct, Think: 250, Action: 2048}, nil)
	if err != nil || tr.Truncated {
		t.Fatalf("%+v %v", tr, err)
	}
	if a, err := tr.Action(); err != nil || string(a) != `{"tool": "rollback_attempt", "args": {}}` {
		t.Errorf("action %s, %v", a, err)
	}
}
