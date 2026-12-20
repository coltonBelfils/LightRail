package tuner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/coltonBelfils/lightrail/internal/api"
	"github.com/coltonBelfils/lightrail/internal/llama"
)

// Capability checks and the profile's think-cap and cap fields (§4.3 item
// 3). They run against a llama-server that has the model loaded with the
// settings the profile will use.

// ErrRefused means the model failed a capability check; the error names
// the check and what was measured.
var ErrRefused = errors.New("model refused")

// ReuseAllowance is how many tokens past the appended ones a turn may
// evaluate before prompt-cache reuse counts as failed (Layer 0 Question 1
// measured 0 extra on a normal turn, and 5 for a checkpointed rewind).
const ReuseAllowance = 32

// StartTagTokens is how far a start-tag probe looks: a thinking model that
// writes no start tag within it on repeated probes has a template that
// prefills it, so it gets client_budget (§4.3 item 3, §4.4).
const StartTagTokens = llama.GuardTokens

// Checker runs the capability checks.
type Checker struct {
	Client *llama.Client
	Vocab  *llama.Vocab
	Format Format
	Thinks bool // DetectFormat's thinks
	// SlotDir is llama-server's --slot-save-path.
	SlotDir string
	// SWA is true for a sliding-window or hybrid model. If its restore check
	// fails, SWAFull, when set, restarts llama-server with --swa-full and
	// returns the new client; the check is then repeated once (§4.3 item 3).
	SWA     bool
	SWAFull func(ctx context.Context) (*llama.Client, error)

	StartProbes int // start-tag probes; default 3
	Turns       int // probe turns; default 10
	// Think and Action are the probe turns' caps; default ACT's (§4.4),
	// with Action at most 1,024 as in item 2.
	Think, Action int
	Sampling      map[string]any
	Log           func(format string, args ...any)
}

// ProbeTurn is one probe turn of the grammar and answer-header check.
type ProbeTurn struct {
	Ask      string `json:"ask"`
	Tool     string `json:"tool,omitempty"`
	Forced   bool   `json:"forced,omitempty"`  // the think budget ran out
	Guarded  bool   `json:"guarded,omitempty"` // the unarmed guard retried it
	PromptN  int    `json:"prompt_n"`          // of a prefill-only request before the turn
	Appended int    `json:"appended"`          // tokens added since the server's cache; -1 on the first turn
	Err      string `json:"err,omitempty"`
}

// RestoreCheck is the Zone 1 save and restore check.
type RestoreCheck struct {
	Zone1     int  `json:"zone1"`
	Restored  int  `json:"restored"`
	PromptLen int  `json:"prompt_len"`
	PromptN   int  `json:"prompt_n"`
	SwaFull   bool `json:"swa_full"`
}

// Capabilities is what the checks found, and the profile fields from it.
type Capabilities struct {
	Format      string             `json:"format"`
	Think       llama.ThinkProfile `json:"-"`
	StartProbes []string           `json:"start_probes,omitempty"` // the first tokens of each start-tag probe
	Leaks       llama.LeakReport   `json:"-"`
	Turns       []ProbeTurn        `json:"turns"`
	Rewind      ProbeTurn          `json:"rewind"`
	Restore     RestoreCheck       `json:"restore"`
	PhaseCaps   api.PhaseCaps      `json:"phase_caps"`
}

// ProfileFields are the model_profiles columns the checks decide, ready to
// store: think_start_tag (nil for a non-thinking model), the three JSON
// arrays, client_budget, phase_caps_json and swa_full.
type ProfileFields struct {
	ThinkStartTag       *string
	ThinkEndTagsJSON    *string
	GrammarTriggersJSON *string
	PreservedTokensJSON *string
	ClientBudget        bool
	PhaseCapsJSON       string
	SwaFull             bool
}

// Fields returns the profile columns.
func (c Capabilities) Fields() (ProfileFields, error) {
	f := ProfileFields{ClientBudget: c.Think.ClientBudget, SwaFull: c.Restore.SwaFull}
	js := func(v any) (*string, error) {
		var b strings.Builder
		e := json.NewEncoder(&b)
		e.SetEscapeHTML(false) // keep "<|end|>" readable in the row
		err := e.Encode(v)
		s := strings.TrimSuffix(b.String(), "\n")
		return &s, err
	}
	caps, err := js(c.PhaseCaps)
	if err != nil {
		return f, err
	}
	f.PhaseCapsJSON = *caps
	if !c.Think.Thinking() {
		return f, nil
	}
	start := c.Think.StartTag
	f.ThinkStartTag = &start
	if f.ThinkEndTagsJSON, err = js(c.Think.EndTags); err != nil {
		return f, err
	}
	if len(c.Think.Triggers) > 0 {
		if f.GrammarTriggersJSON, err = js(c.Think.Triggers); err != nil {
			return f, err
		}
	}
	f.PreservedTokensJSON, err = js(c.Think.Preserved)
	return f, err
}

// DefaultPhaseCaps is §8's and §4.4's defaults as a profile's
// phase_caps_json.
func DefaultPhaseCaps() api.PhaseCaps {
	d := llama.DefaultCaps()
	tokens := func(m map[string]int) api.PhaseTokens {
		v := func(k string) *int { n := m[k]; return &n }
		return api.PhaseTokens{Plan: v(llama.CapPlan), Act: v(llama.CapAct), Diagnose: v(llama.CapDiagnose), Review: v(llama.CapReview)}
	}
	return api.PhaseCaps{
		MaxPlanTurns: d.MaxPlanTurns, MaxActTurns: d.MaxActTurns, MaxFrameTurns: d.MaxFrameTurns,
		MaxFailedHypotheses: d.MaxFailedHypotheses,
		MaxThinkTokens:      tokens(d.Think), MaxActionTokens: tokens(d.Action),
	}
}

func (k *Checker) logf(format string, args ...any) {
	if k.Log != nil {
		k.Log(format, args...)
	}
}

func refused(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrRefused, fmt.Sprintf(format, args...))
}

// Check runs every check in order and stops at the first refusal.
func (k *Checker) Check(ctx context.Context) (Capabilities, error) {
	if k.StartProbes == 0 {
		k.StartProbes = 3
	}
	if k.Turns == 0 {
		k.Turns = 10
	}
	if k.Think == 0 {
		k.Think = llama.DefaultCaps().Think[llama.CapAct]
	}
	if k.Action == 0 {
		k.Action = 1024
	}
	c := Capabilities{Format: k.Format.Name, PhaseCaps: DefaultPhaseCaps()}
	if err := k.Format.SetEOG(ctx, k.Client); err != nil {
		return c, err
	}

	// The think-cap profile.
	var err error
	if c.Think, c.StartProbes, err = k.thinkProfile(ctx); err != nil {
		return c, err
	}
	if err := c.Think.Check(ctx, k.Client); err != nil {
		return c, refused("%v", err)
	}
	k.logf("think profile: start %q, client_budget %v", c.Think.StartTag, c.Think.ClientBudget)

	// Special-token leaks through SafeTokenizer.
	if c.Leaks, err = llama.ScanLeaks(ctx, k.Client, k.Vocab); err != nil {
		return c, err
	}
	k.logf("leak scan: %d specials, %d leak with parse_special false, %d through SafeTokenizer",
		c.Leaks.Specials, len(c.Leaks.PlainLeaks), len(c.Leaks.Refused))
	if n := len(c.Leaks.Refused); n > 0 {
		p := c.Leaks.Refused[0]
		return c, refused("special-token leak: %d texts still yield special tokens through SafeTokenizer, the first %q (%s)", n, p.Text, p.Err)
	}

	// Grammar, answer headers and prompt-cache reuse, in one conversation.
	pre, err := k.turns(ctx, &c)
	if err != nil {
		return c, err
	}
	if err := k.rewind(ctx, &c, pre); err != nil {
		return c, err
	}

	// Zone 1 save and restore.
	c.Restore, err = k.restore(ctx)
	if errors.Is(err, ErrRefused) && k.SWA && k.SWAFull != nil {
		k.logf("restore failed (%v); retrying with --swa-full", err)
		if k.Client, err = k.SWAFull(ctx); err != nil {
			return c, err
		}
		if err := k.Format.SetEOG(ctx, k.Client); err != nil {
			return c, err
		}
		c.Restore, err = k.restore(ctx)
		c.Restore.SwaFull = true
	}
	return c, err
}

// thinkProfile picks the §4.4 family. A thinking <think> model that never
// writes <think> itself within StartTagTokens has a template that prefills
// it: client_budget.
func (k *Checker) thinkProfile(ctx context.Context) (llama.ThinkProfile, []string, error) {
	switch {
	case k.Format.Name == HarmonyChat.Name:
		return llama.Harmony, nil, nil
	case !k.Thinks:
		return llama.NonThinking, nil, nil
	}
	prompt, err := k.Client.TokenizeTrusted(ctx, k.Format.Prompt(probeSystem, startProbeAsk))
	if err != nil {
		return llama.ThinkProfile{}, nil, err
	}
	var seen []string
	wrote := 0
	for i := 0; i < k.StartProbes; i++ {
		res, err := k.Client.Complete(ctx, llama.Request{Prompt: prompt, NPredict: StartTagTokens,
			Fields: mergeFields(k.Sampling, map[string]any{"seed": i + 1})}, nil)
		if err != nil {
			return llama.ThinkProfile{}, nil, err
		}
		seen = append(seen, res.Text)
		if strings.Contains(res.Text, llama.ThinkTag.StartTag) {
			wrote++
		}
	}
	k.logf("start-tag probes: %d of %d wrote %q", wrote, k.StartProbes, llama.ThinkTag.StartTag)
	if wrote == 0 {
		return llama.ThinkPrefilled, seen, nil
	}
	return llama.ThinkTag, seen, nil
}

func mergeFields(a, b map[string]any) map[string]any {
	out := map[string]any{}
	for k, v := range a {
		out[k] = v
	}
	for k, v := range b {
		out[k] = v
	}
	return out
}

const probeSystem = `You are a coding agent working in a Go repository. Answer with exactly one JSON action: {"tool": ..., "args": {...}}. ` +
	`Tools: code_read {"path", "lines": "a-b"}, code_search {"query", "kind": "text"|"refs"|"files"}, ` +
	`edit {"op": "replace_text", "path", "old_block", "new_block"} or {"op": "create", "path", "content"}, ready_to_verify {}.`

const startProbeAsk = "Which file defines the function pool? Find it."

// probeAsks are the probe conversation's user messages, a mix of ACT
// actions; they cycle when Turns is larger.
var probeAsks = []string{
	"Read lines 1-40 of internal/store/sqlite.go.",
	"Find every caller of the function pool.",
	"In internal/store/sqlite.go, replace the line `q.Set(\"_busy_timeout\", \"5000\")` with `q.Set(\"_busy_timeout\", \"10000\")`.",
	"Create internal/tuner/pad_test.go with a table-driven test TestPad256 for pad256, covering 0, 1, 255 and 256.",
	"The edits are done. Ask for the tests to run.",
	"Search the files for any name matching *_test.go under internal/store.",
	"Read lines 40-80 of internal/tuner/fit.go.",
	"In internal/tuner/fit.go, replace `return (n + 255) / 256 * 256` with `return (n + 255) &^ 255`.",
	"Find where the text \"cache_size\" appears.",
	"Everything is in place. Ask to verify, with the targeted test TestPad256.",
}

// turns runs the probe conversation. Every action must parse (grammar
// adherence); in a lazy thinking profile every natural answer header must
// arm the grammar, which it does only if it holds a trigger that is also
// an end tag; and every turn must evaluate only what was appended. It
// returns the last turn's pre-turn prompt, for the rewind check.
func (k *Checker) turns(ctx context.Context, c *Capabilities) ([]int, error) {
	prompt, err := k.Client.TokenizeTrusted(ctx, k.Format.System(probeSystem))
	if err != nil {
		return nil, err
	}
	cached := -1 // tokens of prompt the server holds; -1: not known
	var pre []int
	for i := 0; i < k.Turns; i++ {
		ask := probeAsks[i%len(probeAsks)]
		msg, err := k.Client.TokenizeTrusted(ctx, k.Format.UserStart+ask+k.Format.UserEnd)
		if err != nil {
			return nil, err
		}
		prompt = append(prompt, msg...)
		pre = slices.Clone(prompt)
		// Reuse is measured by a prefill-only request: a client_budget turn's
		// first request is stopped by the client and carries no timings.
		pt := ProbeTurn{Ask: ask, Appended: -1}
		if cached >= 0 {
			res, err := k.Client.Complete(ctx, llama.Request{Prompt: prompt, NPredict: 1}, nil)
			if err != nil {
				return nil, fmt.Errorf("probe turn %d: %w", i+1, err)
			}
			pt.PromptN, pt.Appended = res.Timings.PromptN, len(prompt)-cached
		}
		tr, err := c.Think.RunTurn(ctx, k.Client, prompt, llama.TurnSpec{Phase: llama.PhaseAct, Think: k.Think, Action: k.Action,
			Sampling: mergeFields(k.Sampling, map[string]any{"seed": i + 1})}, nil)
		if err != nil {
			return nil, fmt.Errorf("probe turn %d: %w", i+1, err)
		}
		pt.Guarded = tr.Unarmed != nil
		pt.Forced = tr.Forced || strings.Contains(tr.Last().Text, strings.TrimSpace(llama.BudgetMessage))
		pt.Tool, err = actionTool(tr)
		if err != nil {
			pt.Err = err.Error()
		}
		c.Turns = append(c.Turns, pt)
		k.logf("probe turn %d: tool %q forced %v guarded %v prompt_n %d appended %d %s", i+1, pt.Tool, pt.Forced, pt.Guarded, pt.PromptN, pt.Appended, pt.Err)
		switch {
		case err != nil && c.Think.Header().Lazy() && !pt.Forced && !pt.Guarded:
			return nil, refused("answer header: probe turn %d's natural answer did not arm the grammar (%v); its output: %.300q", i+1, err, tr.Last().Text)
		case err != nil:
			return nil, refused("grammar: probe turn %d gave no valid action: %v", i+1, err)
		case pt.Appended >= 0 && pt.PromptN > pt.Appended+ReuseAllowance:
			return nil, refused("prompt-cache reuse: probe turn %d evaluated prompt_n %d tokens, but only %d were appended (allowance %d)",
				i+1, pt.PromptN, pt.Appended, ReuseAllowance)
		}
		prompt = append(prompt, tr.Tokens...)
		// The server holds the prompt and every generated token but the last
		// one sampled; a stripped EOG was that one.
		cached = len(prompt)
		if !tr.Last().EOGStripped {
			cached--
		}
		closeIDs, err := k.Client.TokenizeTrusted(ctx, k.Format.Close)
		if err != nil {
			return nil, err
		}
		prompt = append(prompt, closeIDs...)
	}
	return pre, nil
}

func actionTool(tr llama.TurnResult) (string, error) {
	raw, err := tr.Action()
	if err != nil {
		return "", err
	}
	var a struct {
		Tool string          `json:"tool"`
		Args json.RawMessage `json:"args"`
	}
	if err := json.Unmarshal(raw, &a); err != nil {
		return "", fmt.Errorf("action %.200q: %w", raw, err)
	}
	if a.Tool == "" {
		return "", fmt.Errorf("action %.200q has no tool", raw)
	}
	return a.Tool, nil
}

const rewindNotice = "[Previous action truncated at n_predict; emit a smaller edit.]"

// rewind resends the last pre-turn prompt with a truncation notice, as a
// rewound turn would (§4.4): only the notice may be evaluated. Sliding-
// window models pass only with llama-server's context checkpoints.
func (k *Checker) rewind(ctx context.Context, c *Capabilities, pre []int) error {
	notice, err := k.Client.TokenizeTrusted(ctx, k.Format.NoticeOpen+rewindNotice+k.Format.NoticeClose)
	if err != nil {
		return err
	}
	res, err := k.Client.Complete(ctx, llama.Request{Prompt: append(slices.Clip(pre), notice...), NPredict: 1}, nil)
	if err != nil {
		return err
	}
	c.Rewind = ProbeTurn{Ask: "rewind", PromptN: res.Timings.PromptN, Appended: len(notice)}
	k.logf("rewind: prompt_n %d for a %d-token notice", c.Rewind.PromptN, len(notice))
	if c.Rewind.PromptN > len(notice)+ReuseAllowance {
		return refused("prompt-cache reuse: a rewound turn evaluated prompt_n %d tokens, but the notice is %d (allowance %d)",
			c.Rewind.PromptN, len(notice), ReuseAllowance)
	}
	return nil
}

// zone1Frame stands in for a task frame: Zone 1 is the system message with
// the frame (§5.1).
const zone1Frame = "\n\n# Task frame\n\nGoal: make the SQLite pool's busy timeout configurable.\n" +
	"Files: internal/store/sqlite.go (pool, Open), internal/store/sqlite_test.go.\n" +
	"Constraints: keep the default at 5000 ms; no new dependencies; every exported name documented.\n" +
	"Acceptance: go test ./internal/store passes; a test sets the timeout to 100 ms and reads it back with PRAGMA busy_timeout.\n"

// memIndex is a KVIndex for the restore check's one file.
type memIndex struct {
	mu    sync.Mutex
	files []llama.KVFile
}

func (m *memIndex) AddKVFile(_ context.Context, f llama.KVFile) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.files = append(m.files, f)
	return nil
}

func (m *memIndex) FindKVFile(_ context.Context, key llama.KVKey) (llama.KVFile, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for i := len(m.files) - 1; i >= 0; i-- {
		if m.files[i].Key == key {
			return m.files[i], true, nil
		}
	}
	return llama.KVFile{}, false, nil
}

func (m *memIndex) RunKVFiles(context.Context, string) ([]llama.KVFile, error) { return nil, nil }

func (m *memIndex) RemoveKVFiles(_ context.Context, names ...string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.files = slices.DeleteFunc(m.files, func(f llama.KVFile) bool { return slices.Contains(names, f.Name) })
	return nil
}

var restoreSeq atomic.Int64

// restore saves Zone 1 after a prefill-only request, lets other text take
// the slot, restores it and appends a compaction-like message: the next
// request must evaluate only what follows the restored tokens (Layer 0
// Question 2).
func (k *Checker) restore(ctx context.Context) (RestoreCheck, error) {
	var rc RestoreCheck
	zone1, err := k.Client.TokenizeTrusted(ctx, k.Format.System(probeSystem+zone1Frame))
	if err != nil {
		return rc, err
	}
	rc.Zone1 = len(zone1)
	if _, err := k.Client.Complete(ctx, llama.Request{Prompt: zone1, NPredict: 1}, nil); err != nil {
		return rc, err
	}
	name := fmt.Sprintf("onboard-restore-%d-%d.bin", os.Getpid(), restoreSeq.Add(1))
	defer os.Remove(filepath.Join(k.SlotDir, name))
	slots := &llama.Slots{Client: k.Client, Dir: k.SlotDir, Index: &memIndex{}}
	key := llama.KVKey{ModelID: "onboarding", PrefixHash: name}
	if _, err := slots.Save(ctx, name, "", key, len(zone1)); err != nil {
		return rc, refused("Zone 1 save: %v", err)
	}
	other, err := k.Client.TokenizeTrusted(ctx, k.Format.Prompt("You are a helpful assistant.", "In one sentence, what is a goroutine?"))
	if err != nil {
		return rc, err
	}
	if _, err := k.Client.Complete(ctx, llama.Request{Prompt: other, NPredict: 8}, nil); err != nil {
		return rc, err
	}
	f, miss, err := slots.Restore(ctx, key)
	if err != nil {
		return rc, err
	}
	if miss != llama.MissNone {
		return rc, refused("Zone 1 restore: %s", miss)
	}
	rc.Restored = f.NTokens
	block, err := k.Client.TokenizeTrusted(ctx, k.Format.UserStart+compactionBlock+k.Format.UserEnd)
	if err != nil {
		return rc, err
	}
	prompt := append(slices.Clip(zone1), block...)
	res, err := k.Client.Complete(ctx, llama.Request{Prompt: prompt, NPredict: 1}, nil)
	if err != nil {
		return rc, err
	}
	rc.PromptLen, rc.PromptN = len(prompt), res.Timings.PromptN
	want := len(prompt) - rc.Restored
	k.logf("restore: %d tokens restored; prompt_n %d of %d, %d expected", rc.Restored, rc.PromptN, rc.PromptLen, want)
	if rc.PromptN > want+2 {
		return rc, refused("Zone 1 restore: after restoring %d tokens the next request evaluated prompt_n %d, not %d", rc.Restored, rc.PromptN, want)
	}
	return rc, nil
}

// compactionBlock stands in for §5.1's compaction block, appended right
// after Zone 1.
const compactionBlock = "[Compacted history]\nplan: 1. add a BusyTimeout option  2. thread it through pool  3. test it\n" +
	"interfaces: func pool(path string, params url.Values, cacheKiB, size int) *sql.DB\n" +
	"graveyard: (none)\nContinue: read internal/store/sqlite.go."
