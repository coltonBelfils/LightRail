package main

import (
	"context"
	"fmt"
	"io"
	"regexp"
	"strings"
)

var (
	canaryRE = regexp.MustCompile(`\{\s*"grammar"`)
	actionRE = regexp.MustCompile(`\{\s*"action"`)
)

// Think-cap mode (-thinkcap): Question 3b (§4.4, §13 item 0.3). Each probe
// is one request in a fresh conversation. The grammar is a canary: it forces
// {"grammar": "on", ...}, which the model is never asked for, so the canary
// in the output proves the grammar was active and a normal
// {"action": ...} proves it was not.

const canaryGBNF = `
canary ::= "{" ws "\"grammar\"" ws ":" ws "\"on\"" ws "," ws "\"text\"" ws ":" ws string ws "}"
` + actionGBNF

func canaryGrammar(p Profile, lazy bool) string {
	if lazy {
		return "root ::= " + p.header() + " ws canary\n" + p.HeaderRules + canaryGBNF
	}
	return "root ::= ws canary\n" + canaryGBNF
}

// Probe is one think-cap experiment.
type Probe struct {
	Name    string
	System  string // replaces systemText when set
	User    string
	Think   int    // reasoning_budget_tokens
	Prefill string // trusted text appended after the assistant start
	// Request changes.
	ZeroThink    bool // no budget fields, grammar from token 0 (§4.4 zero-think turns)
	NoPreserved  bool // omit preserved_tokens
	BanConstrain bool // logit_bias bans <|constrain|> (gpt-oss)
	BanAnalysis  bool // logit_bias bans the token "analysis", so gpt-oss must skip the analysis channel
	ExtraEndTag  string
	Guard        bool // abandon the request when the strict guard fires
	// ClientBudget: Prefill holds the start tag; the client stops the
	// stream after Think tokens or at the end tag, appends the budget
	// message and end tag if needed, and sends a second request with the
	// grammar from token 0. For models whose template prefills <think>.
	ClientBudget bool
	Repeat       int
}

// ProbeResult is one line of the .thinkcap.jsonl log.
type ProbeResult struct {
	Turn
	Canary         bool   `json:"canary"`          // the grammar was active
	Action         bool   `json:"action"`          // a normal {"action": ...}: the grammar was not active
	Forced         bool   `json:"forced"`          // the budget message appears
	StartGenerated bool   `json:"start_generated"` // the model wrote the start tag
	TriggerSeen    bool   `json:"trigger_seen"`    // the output contains the trigger
	ThinkTokens    int    `json:"think_tokens"`    // tokens after the start tag, up to the forced message or end tag; -1 if none
	GuardSpec      bool   `json:"guard_spec"`      // §4.4's guard: no start tag and no "{" in the first 16 tokens
	GuardStrict    bool   `json:"guard_strict"`    // no start tag and no trigger in the first 16 tokens
	Header         string `json:"header"`          // the output up to the first "{"
	Error          string `json:"error,omitempty"`
	// ClientBudget: the second request's prompt_n and new tokens.
	Phase2PromptN int `json:"phase2_prompt_n,omitempty"`
	Phase2New     int `json:"phase2_new,omitempty"`
}

// harmonyProbes are gpt-oss's. With dual (gpt-oss-dual), only the probes
// that the second trigger can change run, and the trigger rate uses 20
// one-turn conversations.
func harmonyProbes(dual bool) []Probe {
	reason := "Is 2^100 larger than 10^30? Work it out step by step before answering."
	var ps []Probe
	ps = append(ps,
		Probe{Name: "forced-budget", User: reason, Think: 24, Repeat: 3},
		Probe{Name: "forced-budget-ban", User: reason, Think: 24, BanConstrain: true, Repeat: 3},
		Probe{Name: "skip-analysis", User: "What is 7 times 8?", Think: 250, Repeat: 4,
			System: systemText + " Do not use the analysis channel: reply in the final channel immediately."},
		Probe{Name: "unarmed-commentary", User: "Name a sorting algorithm.", Think: 250, Guard: true, Repeat: 3,
			System: systemText + " Before anything else, write a one-line plan in the commentary channel."},
		Probe{Name: "prefilled-start-tag", User: reason, Think: 24, Prefill: "<|channel|>analysis<|message|>", Repeat: 2},
		Probe{Name: "zero-think", User: reason, ZeroThink: true, Repeat: 2,
			Prefill: "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"},
		Probe{Name: "end-tag-interrupts", User: reason, Think: 24, ExtraEndTag: "<|end|>", Repeat: 2},
	)
	ps = append(ps, Probe{Name: "skip-analysis-forced", User: "What is 7 times 8?", Think: 250, BanAnalysis: true, Repeat: 3})
	if dual {
		ps = []Probe{ps[0], ps[2], ps[3], ps[len(ps)-1]}
		for k := range 2 {
			for i, u := range userTurns {
				ps = append(ps, Probe{Name: fmt.Sprintf("natural-%d", k*10+i+1), User: u, Think: 250, Repeat: 1})
			}
		}
		return ps
	}
	// The trigger rate: each default user turn as a fresh one-turn
	// conversation, with and without the <|constrain|> ban.
	for i, u := range userTurns {
		ps = append(ps,
			Probe{Name: fmt.Sprintf("natural-%d", i+1), User: u, Think: 250, Repeat: 1},
			Probe{Name: fmt.Sprintf("natural-ban-%d", i+1), User: u, Think: 250, BanConstrain: true, Repeat: 1})
	}
	return ps
}

func thinkProbes() []Probe {
	reason := "Is 2^100 larger than 10^30? Work it out step by step before answering."
	ps := []Probe{
		{Name: "forced-budget", User: reason, Think: 24, Repeat: 2},
		{Name: "forced-budget-no-preserved", User: reason, Think: 24, NoPreserved: true, Repeat: 1},
		{Name: "unarmed-guarded", User: reason, Think: 24, Guard: true, Repeat: 1},
		{Name: "skip-think", User: "What is 7 times 8? Do not think, answer at once.", Think: 250, Repeat: 2},
		{Name: "prefilled-start-tag", User: reason, Think: 24, Prefill: "<think>", Repeat: 2},
		{Name: "zero-think", User: reason, ZeroThink: true, Prefill: "<think></think>", Repeat: 2},
		{Name: "client-budget", User: reason, Think: 24, Prefill: "<think>", ClientBudget: true, Repeat: 3},
		{Name: "client-budget-natural", User: "What is 7 times 8?", Think: 400, Prefill: "<think>", ClientBudget: true, Repeat: 2},
	}
	for i, u := range userTurns[:5] {
		ps = append(ps, Probe{Name: fmt.Sprintf("natural-%d", i+1), User: u, Think: 400, Repeat: 1})
	}
	return ps
}

type thinkcapRun struct {
	client   *Client
	profile  Profile
	action   int
	log      io.Writer
	chunkLog io.Writer
	n        int
	only     string // run only the probes whose name starts with this
}

func (r *thinkcapRun) run(ctx context.Context) error {
	probes := thinkProbes()
	if r.profile.Family == "harmony" {
		probes = harmonyProbes(len(r.profile.Triggers) > 0)
	}
	if err := r.checkEndTags(ctx); err != nil {
		return err
	}
	for _, pr := range probes {
		if r.only != "" && !strings.HasPrefix(pr.Name, r.only) {
			continue
		}
		for k := 0; k < max(pr.Repeat, 1); k++ {
			if err := r.one(ctx, pr); err != nil {
				return fmt.Errorf("%s: %w", pr.Name, err)
			}
		}
	}
	return nil
}

// checkEndTags applies §4.4's rule: no end tag may match before the end of
// the forced sequence (message + first end tag). It prints the verdict for
// the profile and for the profile plus a bare <|end|> (or </think>).
func (r *thinkcapRun) checkEndTags(ctx context.Context) error {
	p := r.profile
	sets := [][]string{p.EndTags}
	if p.Family == "harmony" {
		sets = append(sets, append(append([]string{}, p.EndTags...), "<|end|>"))
	}
	for _, tags := range sets {
		forced, err := r.client.Tokenize(ctx, budgetMessage+tags[0], true)
		if err != nil {
			return err
		}
		verdict := "ok"
		for _, tag := range tags {
			seq, err := r.client.Tokenize(ctx, tag, true)
			if err != nil {
				return err
			}
			if i := indexSeq(forced, seq); i >= 0 && i+len(seq) < len(forced) {
				verdict = fmt.Sprintf("REJECT: %q ends at token %d of %d of the forced sequence", tag, i+len(seq), len(forced))
			}
		}
		fmt.Printf("end tags %q: %s\n", tags, verdict)
	}
	return nil
}

func indexSeq(s, sub []int) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		match := true
		for j := range sub {
			if s[i+j] != sub[j] {
				match = false
				break
			}
		}
		if match {
			return i
		}
	}
	return -1
}

func (r *thinkcapRun) one(ctx context.Context, pr Probe) error {
	p := r.profile
	s, err := NewSession(ctx, r.client, p, r.chunkLog)
	if err != nil {
		return err
	}
	if pr.System != "" {
		s.System = pr.System
	}
	if err := s.OpenConversation(ctx); err != nil {
		return err
	}
	if err := s.AddUser(ctx, pr.User); err != nil {
		return err
	}
	if pr.Prefill != "" {
		if err := s.trusted(ctx, pr.Prefill); err != nil {
			return err
		}
	}
	var ban []int
	if pr.BanConstrain {
		ids, err := r.client.Tokenize(ctx, "<|constrain|>", true)
		if err != nil || len(ids) != 1 {
			return fmt.Errorf("<|constrain|> is %v: %v", ids, err)
		}
		ban = append(ban, ids[0])
	}
	if pr.BanAnalysis {
		// <|channel|>analysis<|message|> is three tokens; ban the middle one.
		ids, err := r.client.Tokenize(ctx, p.StartTag, true)
		if err != nil || len(ids) != 3 {
			return fmt.Errorf("start tag is %v: %v", ids, err)
		}
		ban = append(ban, ids[1])
	}
	s.Edit = func(body map[string]any) {
		body["grammar"] = canaryGrammar(p, !pr.ZeroThink)
		if pr.ZeroThink {
			body["grammar_lazy"] = false
			for _, k := range []string{"grammar_triggers", "preserved_tokens", "reasoning_budget_tokens",
				"reasoning_budget_start_tag", "reasoning_budget_end_tags", "reasoning_budget_message"} {
				delete(body, k)
			}
			body["n_predict"] = r.action
		}
		if pr.NoPreserved {
			delete(body, "preserved_tokens")
		}
		if len(ban) > 0 {
			var lb [][]any
			for _, id := range ban {
				lb = append(lb, []any{id, false})
			}
			body["logit_bias"] = lb
		}
		if pr.ExtraEndTag != "" {
			body["reasoning_budget_end_tags"] = append(append([]string{}, p.EndTags...), pr.ExtraEndTag)
		}
	}
	res := ProbeResult{ThinkTokens: -1}
	decided := false
	s.Guard = func(tokens []int, text string) bool {
		if decided || len(tokens) < 16 {
			return false
		}
		decided = true
		res.GuardSpec = !strings.Contains(text, p.StartTag) && !strings.Contains(text, "{")
		res.GuardStrict = unarmed(p, text)
		return pr.Guard && res.GuardStrict
	}
	if pr.ClientBudget {
		return r.clientBudget(ctx, pr, s)
	}
	r.n++
	t, err := s.Generate(ctx, r.n, pr.Think, r.action)
	if err != nil {
		// A refused request is a result (e.g. no preserved_tokens).
		res.Turn = Turn{Turn: r.n, Probe: pr.Name}
		res.Error = err.Error()
		fmt.Printf("%-22s ERROR %s\n", pr.Name, err)
		line, merr := MarshalLine(res)
		if merr != nil {
			return merr
		}
		_, werr := r.log.Write(line)
		return werr
	}
	t.Probe = pr.Name
	res.Turn = t
	if !decided { // fewer than 16 tokens
		res.GuardSpec = !strings.Contains(t.Text, p.StartTag) && !strings.Contains(t.Text, "{")
		res.GuardStrict = unarmed(p, t.Text)
	}
	res.Canary = canaryRE.MatchString(t.Text)
	res.Action = actionRE.MatchString(t.Text)
	res.Forced = strings.Contains(t.Text, "[Budget reached")
	res.StartGenerated = strings.Contains(t.Text, p.StartTag)
	res.TriggerSeen = containsAny(t.Text, p.triggers())
	res.Header, _, _ = strings.Cut(t.Text, "{")
	if startSeq, err := r.client.Tokenize(ctx, p.StartTag, true); err == nil {
		if i := indexSeq(t.Tokens, startSeq); i >= 0 {
			// The server tokenizes the message on its own, then appends
			// the end tag: the forced sequence starts with exactly these.
			endSeq, _ := r.client.Tokenize(ctx, budgetMessage, true)
			if !res.Forced {
				endSeq, _ = r.client.Tokenize(ctx, p.EndTags[0], true)
			}
			rest := t.Tokens[i+len(startSeq):]
			if j := indexSeq(rest, endSeq); j >= 0 {
				res.ThinkTokens = j
			}
		}
	}
	line, err := MarshalLine(res)
	if err != nil {
		return err
	}
	if _, err := r.log.Write(line); err != nil {
		return err
	}
	head := res.Header
	if len(head) > 110 {
		head = head[:50] + " … " + head[len(head)-55:]
	}
	fmt.Printf("%-22s gen %4d stop %-5s canary %-5v action %-5v forced %-5v start %-5v trigger %-5v think %4d guard spec/strict %v/%v | %q\n",
		pr.Name, t.NTokens, t.StopType, res.Canary, res.Action, res.Forced, res.StartGenerated, res.TriggerSeen,
		res.ThinkTokens, res.GuardSpec, res.GuardStrict, head)
	return nil
}

// unarmed is §4.4's unarmed start-tag guard, corrected by Question 3b: it
// fires when neither the start tag (which arms the budget) nor a trigger
// (which arms a lazy grammar) has appeared. §4.4 also accepts "{", but a
// "{" written before any trigger is outside the grammar.
func unarmed(p Profile, text string) bool {
	return !strings.Contains(text, p.StartTag) && !containsAny(text, p.triggers())
}

func containsAny(s string, subs []string) bool {
	for _, sub := range subs {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}

// clientBudget runs a ClientBudget probe: two requests, the first free
// thinking after a prefilled start tag, the second the action under a
// grammar active from token 0.
func (r *thinkcapRun) clientBudget(ctx context.Context, pr Probe, s *Session) error {
	p := r.profile
	end := p.EndTags[0]
	s.Edit = func(body map[string]any) {
		for _, k := range []string{"grammar", "grammar_lazy", "grammar_triggers", "preserved_tokens", "reasoning_budget_tokens",
			"reasoning_budget_start_tag", "reasoning_budget_end_tags", "reasoning_budget_message"} {
			delete(body, k)
		}
		body["n_predict"] = pr.Think
	}
	s.Guard = func(_ []int, text string) bool { return strings.Contains(text, end) }
	r.n++
	t1, err := s.Generate(ctx, r.n, pr.Think, r.action)
	if err != nil {
		return err
	}
	if t1.Aborted {
		s.tokens = append(s.tokens, t1.Tokens...) // Generate keeps nothing from an abandoned request
	}
	forced := !strings.Contains(t1.Text, end)
	if forced {
		if err := s.trusted(ctx, budgetMessage+end); err != nil {
			return err
		}
	}
	s.Guard = nil
	s.Edit = func(body map[string]any) {
		for _, k := range []string{"grammar_triggers", "preserved_tokens", "reasoning_budget_tokens",
			"reasoning_budget_start_tag", "reasoning_budget_end_tags", "reasoning_budget_message"} {
			delete(body, k)
		}
		body["grammar"] = canaryGrammar(p, false)
		body["grammar_lazy"] = false
		body["n_predict"] = r.action
	}
	r.n++
	t2, err := s.Generate(ctx, r.n, 0, r.action)
	if err != nil {
		return err
	}
	res := ProbeResult{Turn: t2, ThinkTokens: len(t1.Tokens), Forced: forced,
		Phase2PromptN: t2.PromptN, Phase2New: t2.NewTokens}
	res.Turn.Probe = pr.Name
	res.Turn.Text = t1.Text + "\u2016" + t2.Text // ‖ marks the second request
	res.Canary = canaryRE.MatchString(t2.Text)
	res.Action = actionRE.MatchString(t2.Text)
	res.TriggerSeen = !forced
	res.Header = t1.Text
	line, err := MarshalLine(res)
	if err != nil {
		return err
	}
	if _, err := r.log.Write(line); err != nil {
		return err
	}
	tail := t1.Text
	if r := []rune(tail); len(r) > 60 {
		tail = string(r[len(r)-60:])
	}
	fmt.Printf("%-22s think %4d (%s) forced %-5v | phase 2: new %3d prompt_n %3d gen %3d stop %s canary %v action %v | %q ‖ %q\n",
		pr.Name, len(t1.Tokens), t1.StopType, forced, t2.NewTokens, t2.PromptN, t2.NTokens, t2.StopType,
		res.Canary, res.Action, tail, t2.Text)
	return nil
}
