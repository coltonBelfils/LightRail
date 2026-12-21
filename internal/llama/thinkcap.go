package llama

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strings"

	"github.com/coltonBelfils/lightrail/internal/api"
)

// The think-cap (§4.4): llama-server caps a thinking model's reasoning
// inside one request and arms the phase grammar when it ends; a profile
// whose template prefills the start tag gets a two-request turn instead.

// BudgetMessage is forced in front of the first end tag when the reasoning
// budget runs out. It must never be empty: at the pin, llama-server builds
// the forced sequence inside this field's handler.
const BudgetMessage = "\n[Budget reached: commit to a concrete action now.]"

// ForcedTokens is what a turn reserves for the forced sequence (message
// plus first end tag), in n_predict and in Zone 3's check.
const ForcedTokens = 32

// Zone3Tokens is the size of Zone 3, which must hold any one turn (§5.1).
const Zone3Tokens = 2560

// LLM phases, as budget.phase_caps names them.
const (
	CapPlan     = "plan"
	CapAct      = "act"
	CapDiagnose = "diagnose"
	CapReview   = "review"
)

// Caps are a run's effective phase caps (§8), fixed when it starts.
type Caps struct {
	MaxPlanTurns        int
	MaxActTurns         int
	MaxFrameTurns       int
	MaxFailedHypotheses int
	Think               map[string]int // by Cap* phase
	Action              map[string]int
}

// DefaultCaps are §8's and §4.4's defaults.
func DefaultCaps() Caps {
	return Caps{
		MaxPlanTurns: 8, MaxActTurns: 10, MaxFrameTurns: 10, MaxFailedHypotheses: 3,
		Think:  map[string]int{CapPlan: 1000, CapAct: 250, CapDiagnose: 900, CapReview: 250},
		Action: map[string]int{CapPlan: 512, CapAct: 2048, CapDiagnose: 512, CapReview: 768},
	}
}

// ResolveCaps applies the model profile's phase_caps_json and then the
// task's budget.phase_caps over the defaults; nil layers are skipped. It
// refuses caps that a turn could not fit in Zone 3, which submission
// reports as invalid_budget.
func ResolveCaps(layers ...*api.PhaseCaps) (Caps, error) {
	c := DefaultCaps()
	for _, l := range layers {
		if l == nil {
			continue
		}
		for _, f := range []struct {
			v   int
			dst *int
		}{
			{l.MaxPlanTurns, &c.MaxPlanTurns}, {l.MaxActTurns, &c.MaxActTurns},
			{l.MaxFrameTurns, &c.MaxFrameTurns}, {l.MaxFailedHypotheses, &c.MaxFailedHypotheses},
		} {
			if f.v != 0 {
				*f.dst = f.v
			}
		}
		for _, t := range []struct {
			src api.PhaseTokens
			dst map[string]int
		}{{l.MaxThinkTokens, c.Think}, {l.MaxActionTokens, c.Action}} {
			for phase, v := range map[string]*int{CapPlan: t.src.Plan, CapAct: t.src.Act, CapDiagnose: t.src.Diagnose, CapReview: t.src.Review} {
				if v != nil {
					t.dst[phase] = *v
				}
			}
		}
	}
	for _, phase := range []string{CapPlan, CapAct, CapDiagnose, CapReview} {
		think, action := c.Think[phase], c.Action[phase]
		if think < 0 || action < 1 {
			return Caps{}, fmt.Errorf("phase caps: %s think %d, action %d", phase, think, action)
		}
		if n := think + action + ForcedTokens; n > Zone3Tokens {
			return Caps{}, fmt.Errorf("phase caps: a %s turn needs %d + %d + %d = %d tokens, more than Zone 3's %d",
				phase, think, action, ForcedTokens, n, Zone3Tokens)
		}
	}
	for name, v := range map[string]int{"max_plan_turns": c.MaxPlanTurns, "max_act_turns": c.MaxActTurns,
		"max_frame_turns": c.MaxFrameTurns, "max_failed_hypotheses": c.MaxFailedHypotheses} {
		if v < 1 {
			return Caps{}, fmt.Errorf("phase caps: %s %d", name, v)
		}
	}
	return c, nil
}

// Trigger is one server_grammar_trigger.
type Trigger struct {
	Type  int    `json:"type"` // TriggerWord or TriggerToken
	Value string `json:"value"`
	Token *int   `json:"token,omitempty"`
}

const (
	TriggerToken = 0
	TriggerWord  = 1
)

// ThinkProfile is a model profile's think-cap settings (model_profiles'
// think_start_tag, think_end_tags_json, grammar_triggers_json,
// preserved_tokens_json and client_budget).
type ThinkProfile struct {
	StartTag     string    // "" for a non-thinking model
	EndTags      []string  // the first is forced
	Triggers     []Trigger // nil for a client_budget profile
	Preserved    []string
	ClientBudget bool
}

// The profiles §4.4's table gives for each family.
var (
	// NonThinking is for models such as the primary, Qwen3-Coder.
	NonThinking = ThinkProfile{}
	// ThinkTag is for <think> models that generate <think> themselves.
	ThinkTag = ThinkProfile{
		StartTag:  "<think>",
		EndTags:   []string{"</think>"},
		Triggers:  []Trigger{{Type: TriggerWord, Value: "</think>"}},
		Preserved: []string{"<think>", "</think>"},
	}
	// ThinkPrefilled is for <think> models whose template prefills <think>,
	// such as GLM-4.7-Flash.
	ThinkPrefilled = ThinkProfile{
		StartTag:     "<think>",
		EndTags:      []string{"</think>"},
		Preserved:    []string{"<think>", "</think>"},
		ClientBudget: true,
	}
	// Harmony is for gpt-oss, the escalation secondary (gpt-oss-constrain in
	// Layer 0 Question 3b, plus the tool-call header, LTRL-272).
	Harmony = ThinkProfile{
		StartTag: "<|channel|>analysis<|message|>",
		EndTags:  []string{"<|end|><|start|>assistant<|channel|>final<|message|>", constrainTag, recipientTag},
		Triggers: []Trigger{
			{Type: TriggerWord, Value: "<|channel|>final<|message|>"},
			{Type: TriggerWord, Value: constrainTag},
			{Type: TriggerWord, Value: recipientTag},
		},
		Preserved: []string{"<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|constrain|>"},
	}
)

// Thinking reports whether the model reasons before it acts.
func (p ThinkProfile) Thinking() bool { return p.StartTag != "" }

// Header is the lazy grammar's root prefix for a thinking turn.
func (p ThinkProfile) Header() Header {
	if !p.Thinking() || p.ClientBudget {
		return Header{}
	}
	vals := make([]string, len(p.Triggers))
	for i, t := range p.Triggers {
		vals[i] = t.Value
	}
	return TriggerHeader(vals...)
}

// ClosedThink is the already-closed thinking block a zero-think turn
// prefills.
func (p ThinkProfile) ClosedThink() string {
	if !p.Thinking() {
		return ""
	}
	return p.StartTag + p.EndTags[0]
}

// Tokenizer is the part of Client that profile checks need.
type Tokenizer interface {
	TokenizeTrusted(ctx context.Context, text string) ([]int, error)
}

// Check applies §4.4's profile rules, with the loaded model's tokenizer:
//   - no end tag may match before the end of the forced sequence (message
//     plus first end tag), or forcing would stop early;
//   - in a lazy profile every trigger must be the end of an end tag, so it
//     also ends the budget;
//   - a WORD trigger that is one token must be in preserved_tokens.
func (p ThinkProfile) Check(ctx context.Context, tok Tokenizer) error {
	if !p.Thinking() {
		if len(p.EndTags)+len(p.Triggers) > 0 || p.ClientBudget {
			return errors.New("think profile: end tags, triggers or client_budget without a start tag")
		}
		return nil
	}
	if len(p.EndTags) == 0 || slices.Contains(p.EndTags, "") {
		return errors.New("think profile: a thinking model needs non-empty end tags")
	}
	forced, err := tok.TokenizeTrusted(ctx, BudgetMessage+p.EndTags[0])
	if err != nil {
		return err
	}
	if len(forced) > ForcedTokens {
		return fmt.Errorf("think profile: the forced sequence is %d tokens, more than the %d reserved", len(forced), ForcedTokens)
	}
	for _, tag := range p.EndTags {
		seq, err := tok.TokenizeTrusted(ctx, tag)
		if err != nil {
			return err
		}
		for i := 0; i+len(seq) < len(forced); i++ {
			if slices.Equal(forced[i:i+len(seq)], seq) {
				return fmt.Errorf("think profile: end tag %q matches at token %d of the %d-token forced sequence, so forcing would stop early",
					tag, i+len(seq), len(forced))
			}
		}
	}
	if p.ClientBudget {
		if len(p.Triggers) > 0 {
			return errors.New("think profile: a client_budget profile uses no triggers")
		}
		return nil
	}
	if len(p.Triggers) == 0 {
		return errors.New("think profile: a lazy profile needs grammar triggers")
	}
	for _, t := range p.Triggers {
		if t.Type != TriggerWord {
			return fmt.Errorf("think profile: trigger %q: only WORD triggers are supported", t.Value)
		}
		ends := false
		for _, tag := range p.EndTags {
			ends = ends || strings.HasSuffix(tag, t.Value)
		}
		if t.Value == "" || !ends {
			return fmt.Errorf("think profile: trigger %q is not the end of an end tag, so it would not end the budget", t.Value)
		}
		ids, err := tok.TokenizeTrusted(ctx, t.Value)
		if err != nil {
			return err
		}
		if len(ids) == 1 && !slices.Contains(p.Preserved, t.Value) {
			return fmt.Errorf("think profile: trigger %q is one token and must be in preserved_tokens", t.Value)
		}
	}
	return nil
}

// TurnSpec is one model turn.
type TurnSpec struct {
	Phase   Phase          // the grammar
	Options GrammarOptions // Header is set from the profile
	// Think is the turn's MaxThinkTokens: 0 for a zero-think turn, -1 only
	// for an unconstrained evaluation baseline. Ignored for a non-thinking
	// model.
	Think    int
	Action   int            // MaxActionTokens, at least 1
	Sampling map[string]any // temperature, top_p, ...
}

// Requester is the part of Client a turn needs.
type Requester interface {
	Tokenizer
	Complete(ctx context.Context, req Request, onDelta func(Delta) error) (Result, error)
}

// TurnResult is a finished turn.
type TurnResult struct {
	// Tokens is everything the turn added after the prompt, in order: any
	// prefilled thinking text, the generated IDs and, in a two-request turn,
	// the text the client appended. The arena appends exactly these.
	Tokens []int
	// Requests are the /completion results: one, or two for a
	// client_budget turn.
	Requests []Result
	// Forced means a client_budget turn reached its cap and the client
	// appended the budget message.
	Forced bool
	// Unarmed is the request the guard abandoned, if it fired; the turn was
	// then retried once as a zero-think turn, and nothing of it is kept.
	Unarmed *Result
	// Truncated means generation stopped before the action was complete:
	// at n_predict, or inside a character. The engine rewinds the turn
	// (§4.4); Action refuses it.
	Truncated bool

	lazy     bool
	triggers []string
}

// Last is the result of the request that produced the action.
func (r TurnResult) Last() Result { return r.Requests[len(r.Requests)-1] }

// GuardTokens is how many generated tokens a lazy thinking request gets to
// show its start tag or a trigger (§4.4's unarmed start-tag guard).
const GuardTokens = 16

// ErrTruncated is Action's error for a turn cut off before its action
// ended.
var ErrTruncated = errors.New("the action was cut off before it ended")

// Action returns the turn's JSON action (or REVIEW's array): the text after
// the answer header the grammar started with, checked to be one complete
// JSON value. It never returns a truncated action.
func (r TurnResult) Action() ([]byte, error) {
	if r.Truncated {
		return nil, ErrTruncated
	}
	text := r.Last().Text
	if !r.lazy {
		if t := strings.TrimSpace(text); json.Valid([]byte(t)) {
			return []byte(t), nil
		}
		return nil, fmt.Errorf("the turn's output is not one JSON value: %.200q", text)
	}
	// The grammar starts at the first trigger after which the rest is one
	// JSON value. A trigger may also appear earlier, inside the thinking,
	// or later, inside the action's strings.
	for i := 0; i < len(text); i++ {
		for _, trig := range r.triggers {
			if !strings.HasPrefix(text[i:], trig) {
				continue
			}
			rest := text[i+len(trig):]
			switch trig {
			case constrainTag:
				rest = ctypeRE.ReplaceAllString(rest, "")
			case recipientTag:
				rest = recipientRE.ReplaceAllString(rest, "")
			}
			if t := strings.TrimSpace(rest); json.Valid([]byte(t)) {
				return []byte(t), nil
			}
		}
	}
	return nil, fmt.Errorf("no trigger is followed by one JSON value: %.200q", text)
}

// ctypeRE is Harmony's optional content type after <|constrain|>.
var ctypeRE = regexp.MustCompile(`^[a-zA-Z]{1,8}<\|message\|>`)

// recipientRE is the rest of a tool-call header after recipientTag, as the
// grammar's recipient rule.
var recipientRE = regexp.MustCompile(`^=[a-zA-Z0-9_.-]{1,64}(?: ?<\|constrain\|>)?(?: ?[a-zA-Z]{1,8})?<\|message\|>`)

// request builds one grammar request: lazy, with the budget fields, for a
// thinking turn in one request; from token 0 otherwise.
func (p ThinkProfile) request(prompt []int, s TurnSpec) (Request, error) {
	if s.Action < 1 {
		return Request{}, fmt.Errorf("turn: MaxActionTokens %d", s.Action)
	}
	if s.Think < -1 {
		return Request{}, fmt.Errorf("turn: MaxThinkTokens %d", s.Think)
	}
	lazy := p.Thinking() && !p.ClientBudget && s.Think != 0
	opts := s.Options
	opts.Header = Header{}
	if lazy {
		opts.Header = p.Header()
	}
	grammar, err := Grammar(s.Phase, opts)
	if err != nil {
		return Request{}, err
	}
	fields := maps.Clone(s.Sampling)
	if fields == nil {
		fields = map[string]any{}
	}
	fields["grammar"] = grammar
	fields["grammar_lazy"] = lazy
	n := s.Action
	if lazy {
		fields["grammar_triggers"] = p.Triggers
		fields["preserved_tokens"] = p.Preserved
		fields["reasoning_budget_tokens"] = s.Think
		fields["reasoning_budget_start_tag"] = p.StartTag
		fields["reasoning_budget_end_tags"] = p.EndTags
		fields["reasoning_budget_message"] = BudgetMessage
		if s.Think > 0 {
			n = s.Think + s.Action + ForcedTokens
		}
	}
	return Request{Prompt: prompt, NPredict: n, Fields: fields}, nil
}

// RunTurn runs one turn. prompt ends with the assistant's start (§4.4:
// before the start tag). onDelta sees the generated chunks, as Complete's.
func (p ThinkProfile) RunTurn(ctx context.Context, c Requester, prompt []int, s TurnSpec, onDelta func(Delta) error) (TurnResult, error) {
	var tr TurnResult
	appendTrusted := func(text string) error {
		if text == "" {
			return nil
		}
		ids, err := c.TokenizeTrusted(ctx, text)
		if err != nil {
			return err
		}
		tr.Tokens = append(tr.Tokens, ids...)
		return nil
	}
	if !p.Thinking() || s.Think == 0 {
		// Zero-think: an already-closed thinking block, then the grammar
		// from token 0.
		if p.Thinking() {
			if err := appendTrusted(p.ClosedThink()); err != nil {
				return tr, err
			}
		}
		return tr, p.send(ctx, c, prompt, s, onDelta, &tr)
	}
	if !p.ClientBudget {
		return p.guarded(ctx, c, prompt, s, onDelta)
	}

	// Client-side budget. Phase 1: <think> prefilled, no grammar, stop at
	// the end tag or the cap.
	if err := appendTrusted(p.StartTag); err != nil {
		return tr, err
	}
	end := p.EndTags[0]
	var text strings.Builder
	phase1 := Request{Prompt: concat(prompt, tr.Tokens), NPredict: max(s.Think, 1), Fields: maps.Clone(s.Sampling)}
	if s.Think < 0 {
		phase1.NPredict = s.Action
	}
	res, err := c.Complete(ctx, phase1, func(d Delta) error {
		text.WriteString(d.Content)
		if onDelta != nil {
			if err := onDelta(d); err != nil {
				return err
			}
		}
		if strings.Contains(text.String(), end) {
			return ErrStopStream
		}
		return nil
	})
	if err != nil {
		return tr, err
	}
	tr.Requests = append(tr.Requests, res)
	tr.Tokens = append(tr.Tokens, res.Tokens...)
	if !strings.Contains(res.Text, end) {
		// The cap came first: the client closes the thinking block itself.
		tr.Forced = true
		if err := appendTrusted(BudgetMessage + end); err != nil {
			return tr, err
		}
	}
	// Phase 2: the same tokens plus phase 1's and the client's, with the
	// grammar from token 0.
	s2 := s
	s2.Think = 0
	return tr, p.send(ctx, c, prompt, s2, onDelta, &tr)
}

// guarded sends a lazy thinking request under the unarmed start-tag guard:
// if neither the start tag nor a trigger shows within GuardTokens generated
// tokens, the budget and the grammar are both unarmed, so the request is
// abandoned and the turn retried once as a zero-think turn. A "{" does not
// count; it also starts unconstrained answers. A reply that ends sooner
// without arming is retried the same way. The retry never prefills the
// start tag, which would arm nothing.
func (p ThinkProfile) guarded(ctx context.Context, c Requester, prompt []int, s TurnSpec, onDelta func(Delta) error) (TurnResult, error) {
	var (
		tr     TurnResult
		text   strings.Builder
		n      int
		fired  bool
		passed bool
	)
	guard := func(d Delta) error {
		if !passed && d.Progress == nil {
			n += len(d.Tokens)
			text.WriteString(d.Content)
			if p.armed(text.String()) {
				passed = true
			} else if n >= GuardTokens {
				fired = true
				return ErrStopStream
			}
		}
		if onDelta != nil {
			return onDelta(d)
		}
		return nil
	}
	if err := p.send(ctx, c, prompt, s, guard, &tr); err != nil {
		return tr, err
	}
	// A reply that ended unarmed inside the first GuardTokens tokens was
	// just as unconstrained.
	if !fired && !passed && !p.armed(tr.Last().Text) {
		fired = true
	}
	if !fired {
		return tr, nil
	}
	unarmed := tr.Last()
	s.Think = 0
	retry, err := p.RunTurn(ctx, c, prompt, s, onDelta)
	retry.Unarmed = &unarmed
	return retry, err
}

// armed reports whether text holds the start tag or a trigger.
func (p ThinkProfile) armed(text string) bool {
	if strings.Contains(text, p.StartTag) {
		return true
	}
	for _, t := range p.Triggers {
		if strings.Contains(text, t.Value) {
			return true
		}
	}
	return false
}

// send makes one grammar request after prompt and the turn's tokens so far.
func (p ThinkProfile) send(ctx context.Context, c Requester, prompt []int, s TurnSpec, onDelta func(Delta) error, tr *TurnResult) error {
	req, err := p.request(concat(prompt, tr.Tokens), s)
	if err != nil {
		return err
	}
	res, err := c.Complete(ctx, req, onDelta)
	if err != nil {
		return err
	}
	tr.Requests = append(tr.Requests, res)
	tr.Tokens = append(tr.Tokens, res.Tokens...)
	tr.lazy, _ = req.Fields["grammar_lazy"].(bool)
	tr.triggers = nil
	if tr.lazy {
		for _, t := range p.Triggers {
			tr.triggers = append(tr.triggers, t.Value)
		}
	}
	tr.Truncated = res.StopType == "limit" || res.CutMidChar
	return nil
}

func concat(a, b []int) []int {
	return append(slices.Clip(a), b...)
}
