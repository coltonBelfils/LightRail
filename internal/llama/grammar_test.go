package llama

import (
	"flag"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite the golden grammars in testdata/grammar")

type grammarCase struct {
	name  string
	phase Phase
	opts  GrammarOptions
}

func grammarCases() []grammarCase {
	headers := []struct {
		name string
		h    Header
	}{{"plain", Header{}}, {"think", ThinkHeader}, {"harmony", HarmonyHeader}}
	var out []grammarCase
	for _, h := range headers {
		for _, c := range []grammarCase{
			{"plan", PhasePlan, GrammarOptions{}},
			{"focus", PhaseFocus, GrammarOptions{FrameDepth: 1}},
			{"focus-deepest", PhaseFocus, GrammarOptions{FrameDepth: MaxFrameDepth}},
			{"act", PhaseAct, GrammarOptions{}},
			{"commit-plan", PhaseCommitPlan, GrammarOptions{}},
			{"review-3", PhaseReview, GrammarOptions{Criteria: 3}},
		} {
			c.name += "." + h.name
			c.opts.Header = h.h
			out = append(out, c)
		}
	}
	return out
}

func mustGrammar(t *testing.T, p Phase, o GrammarOptions) gGrammar {
	t.Helper()
	src, err := Grammar(p, o)
	if err != nil {
		t.Fatal(err)
	}
	g, err := parseGBNF(src)
	if err != nil {
		t.Fatalf("%s\n%s", err, src)
	}
	return g
}

// The golden files are what llama-server is sent; go test -update rewrites
// them after a deliberate change.
func TestGrammarGolden(t *testing.T) {
	for _, c := range grammarCases() {
		t.Run(c.name, func(t *testing.T) {
			got, err := Grammar(c.phase, c.opts)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := parseGBNF(got); err != nil {
				t.Fatalf("%v\n%s", err, got)
			}
			path := filepath.Join("testdata", "grammar", c.name+".gbnf")
			if *update {
				if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte(got), 0o644); err != nil {
					t.Fatal(err)
				}
				return
			}
			want, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("%v (run go test -update)", err)
			}
			if got != string(want) {
				t.Errorf("grammar differs from %s (go test -update after a deliberate change)\n got:\n%s", path, got)
			}
		})
	}
}

// The tool sets must be the §8.1 table's, read from the spec itself.
func TestToolsMatchSpecTable(t *testing.T) {
	spec, err := os.ReadFile("../../LIGHTRAIL_SPEC.md")
	if err != nil {
		t.Fatal(err)
	}
	_, table, ok := strings.Cut(string(spec), "### 8.1 Phase Tool Sets")
	if !ok {
		t.Fatal("no §8.1 in the spec")
	}
	table, _, _ = strings.Cut(table, "| **Total**")
	cols := map[string][]string{} // column -> tools
	names := []string{"plan", "focus", "act"}
	name := regexp.MustCompile("^\\| `([a-z_]+)\\(")
	for _, line := range strings.Split(table, "\n") {
		m := name.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		cells := strings.Split(strings.ReplaceAll(line, `\|`, "/"), "|")
		// | tool | replaces | PLAN | focus | ACT |
		for i, col := range names {
			if strings.Contains(cells[3+i], "✓") {
				cols[col] = append(cols[col], m[1])
			}
		}
	}
	for col, p := range map[string]Phase{"plan": PhasePlan, "focus": PhaseFocus, "act": PhaseAct} {
		got, err := Tools(p, GrammarOptions{FrameDepth: 1})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, cols[col]) {
			t.Errorf("%s: tools %v, spec %v", col, got, cols[col])
		}
		if len(got) > 6 {
			t.Errorf("%s: %d tools", col, len(got))
		}
	}
	deepest, _ := Tools(PhaseFocus, GrammarOptions{FrameDepth: MaxFrameDepth})
	if slices.Contains(deepest, "push_focus") || len(deepest) != 5 {
		t.Errorf("deepest frame: %v", deepest)
	}
	if only, _ := Tools(PhaseCommitPlan, GrammarOptions{}); !slices.Equal(only, []string{"commit_plan"}) {
		t.Errorf("forced commit_plan turn: %v", only)
	}
}

func TestPhaseGrammarsAcceptTheirActions(t *testing.T) {
	read := `{"tool": "code_read", "args": {"path": "internal/cache/lru.go", "outline": true}}`
	readSym := `{"tool":"code_read","args":{"path":"lru.go","symbol":"LRU.Get"}}`
	readLines := `{"tool": "code_read", "args": {"path": "lru.go", "lines": [10, 170]}}`
	search := `{"tool": "code_search", "args": {"query": "Evict", "kind": "refs"}}`
	searchGlob := `{"tool": "code_search", "args": {"query": "*.sql", "kind": "files", "path_glob": "migrations/**"}}`
	lookup := `{"tool": "lookup", "args": {"source": "doc", "query": "sync.Map", "lang": "go"}}`
	probe := `{"tool": "run_probe", "args": {"inspect_id": "go-test-list", "args": {"pkg": "./cache", "n": 3, "deep": [true, null, -1.5e3]}}}`
	scratch := `{"tool": "run_probe", "args": {"code": "package main\nfunc main() { println(\"hi\") }", "lang": "go"}}`
	push := `{"tool": "push_focus", "args": {"goal": "find who calls Evict", "max_turns": 3}}`
	pop := `{"tool": "pop_focus", "args": {"summary": "only Put calls it", "pin_to_interfaces": ["func (c *LRU) Evict()"]}}`
	commit := `{"tool": "commit_plan", "args": {"hypothesis": "Evict skips the tail", "target_files": ["lru.go"], "planned_edits": ["fix the loop bound"]}, "note": {"slot": "plan", "text": "fix Evict"}}`
	edits := []string{
		`{"tool": "edit", "args": {"op": "replace_text", "path": "lru.go", "old_block": "i < n-1", "new_block": "i < n"}}`,
		`{"tool": "edit", "args": {"op": "replace_symbol", "path": "lru.go", "symbol_path": "LRU.Evict", "new_source": "func (c *LRU) Evict() {}"}}`,
		`{"tool": "edit", "args": {"op": "insert_after", "path": "lru.go", "anchor_symbol": "LRU.Evict", "new_source": "func x() {}"}}`,
		`{"tool": "edit", "args": {"op": "create", "path": "lru_test.go", "content": "package cache\n"}}`,
		`{"tool": "edit", "args": {"op": "delete", "path": "old.go"}}`,
	}
	bank := `{"tool": "bank_apply", "args": {"id": "go-table-test", "args": {"target_path": "x_test.go", "mode": "create", "params": {}}}}`
	rollback := `{"tool": "rollback_attempt", "args": {}}`
	ready := `{"tool": "ready_to_verify", "args": {}}`
	readyTests := `{"tool": "ready_to_verify", "args": {"targeted_tests": ["TestEvict", "TestLRU/.*"]}}`

	common := []string{read, readSym, readLines, search, searchGlob}
	for _, c := range []struct {
		name   string
		phase  Phase
		opts   GrammarOptions
		accept []string
		reject []string
	}{
		{
			name: "plan", phase: PhasePlan,
			accept: append(slices.Clone(common), lookup, probe, scratch, push, commit),
			reject: append(slices.Clone(edits), pop, bank, rollback, ready),
		},
		{
			name: "focus", phase: PhaseFocus, opts: GrammarOptions{FrameDepth: 2},
			accept: append(slices.Clone(common), lookup, probe, scratch, push, pop),
			reject: append(slices.Clone(edits), commit, bank, ready),
		},
		{
			name: "focus-deepest", phase: PhaseFocus, opts: GrammarOptions{FrameDepth: 3},
			accept: []string{read, pop},
			reject: []string{push, commit},
		},
		{
			name: "focus-frames-used-up", phase: PhaseFocus, opts: GrammarOptions{FrameDepth: 1, NoPushFocus: true},
			accept: []string{read, pop},
			reject: []string{push},
		},
		{
			name: "act", phase: PhaseAct,
			accept: append(append(slices.Clone(common), edits...), bank, rollback, ready, readyTests),
			reject: []string{lookup, probe, push, pop, commit},
		},
		{
			name: "commit-plan", phase: PhaseCommitPlan,
			accept: []string{commit},
			reject: []string{read, push, ready},
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			g := mustGrammar(t, c.phase, c.opts)
			for _, s := range c.accept {
				if !g.accepts(s) {
					t.Errorf("rejected %s", s)
				}
			}
			for _, s := range c.reject {
				if g.accepts(s) {
					t.Errorf("accepted %s", s)
				}
			}
		})
	}
}

func TestGrammarRejectsMalformedActions(t *testing.T) {
	act := mustGrammar(t, PhaseAct, GrammarOptions{})
	plan := mustGrammar(t, PhasePlan, GrammarOptions{})
	for _, c := range []struct {
		g    gGrammar
		text string
	}{
		{act, `{"tool": "edit", "args": {"op": "replace_text", "path": "a.go", "old_block": "x"}}`},                          // no new_block
		{act, `{"tool": "edit", "args": {"op": "create", "path": "a.go", "old_block": "x", "new_block": "y"}}`},              // create's shape is path + content
		{act, `{"tool": "edit", "args": {"op": "rename", "path": "a.go"}}`},                                                  // no such op
		{act, `{"tool": "edit", "args": {"path": "a.go", "op": "delete"}}`},                                                  // keys out of order
		{act, `{"tool": "rollback_attempt", "args": {}} `},                                                                   // nothing may follow the action
		{act, `{"tool": "rollback_attempt", "args": {}}{"tool": "rollback_attempt", "args": {}}`},                            // one action per turn
		{act, `{"tool": "rollback_attempt"}`},                                                                                // args is required
		{act, `{"tool": "ready_to_verify", "args": {"targeted_tests": "TestX"}}`},                                            // a list, not a string
		{act, "{\"tool\": \"edit\", \"args\": {\"op\": \"delete\", \"path\": \"a\nb.go\"}}"},                                 // raw newline in a string
		{plan, `{"tool": "code_read", "args": {"path": "a.go"}}`},                                                            // outline, symbol or lines
		{plan, `{"tool": "code_read", "args": {"path": "a.go", "lines": [0, 10]}}`},                                          // lines start at 1
		{plan, `{"tool": "code_search", "args": {"query": "x", "kind": "regex"}}`},                                           // no such kind
		{plan, `{"tool": "push_focus", "args": {"goal": "x", "max_turns": 6}}`},                                              // 1 to 5
		{plan, `{"tool": "commit_plan", "args": {"hypothesis": "h", "target_files": [], "planned_edits": ["e"]}}`},           // at least one file
		{plan, `{"tool": "code_read", "args": {"path": "a.go", "outline": true}, "note": {"slot": "scratch", "text": "x"}}`}, // no such slot
		{plan, "```json\n" + `{"tool": "code_read", "args": {"path": "a.go", "outline": true}}`},                             // no fence
	} {
		if c.g.accepts(c.text) {
			t.Errorf("accepted %s", c.text)
		}
	}
	// JSON escapes are fine, \u included.
	if !act.accepts(`{"tool": "edit", "args": {"op": "create", "path": "a.go", "content": "a\"b\\c\n\t\u00e9 ✓"}}`) {
		t.Error("rejected escaped content")
	}
}

func TestReviewGrammar(t *testing.T) {
	g := mustGrammar(t, PhaseReview, GrammarOptions{Criteria: 3})
	entry := func(id, status, ev string) string {
		return `{"id": ` + id + `, "status": "` + status + `", "evidence": "` + ev + `"}`
	}
	ok := "[" + entry("1", "met", "lru_test.go:40 TestEvict") + ", " + entry("2", "unverified", "") + ", " + entry("3", "unmet", "no test") + "]"
	if !g.accepts(ok) {
		t.Errorf("rejected %s", ok)
	}
	for _, bad := range []string{
		"[" + entry("1", "met", "a") + ", " + entry("2", "met", "b") + "]",                                                                 // too few
		"[" + entry("1", "met", "a") + ", " + entry("2", "met", "b") + ", " + entry("3", "met", "c") + ", " + entry("4", "met", "d") + "]", // too many
		"[" + entry("2", "met", "a") + ", " + entry("1", "met", "b") + ", " + entry("3", "met", "c") + "]",                                 // out of order
		"[" + entry("1", "done", "a") + ", " + entry("2", "met", "b") + ", " + entry("3", "met", "c") + "]",                                // no such status
		"[" + entry("1", "met", strings.Repeat("x", 121)) + ", " + entry("2", "met", "b") + ", " + entry("3", "met", "c") + "]",            // evidence too long
	} {
		if g.accepts(bad) {
			t.Errorf("accepted %s", bad)
		}
	}
	if !g.accepts("[" + entry("1", "met", strings.Repeat("x", 120)) + ", " + entry("2", "met", "b") + ", " + entry("3", "met", "c") + "]") {
		t.Error("rejected 120 characters of evidence")
	}
	for _, n := range []int{0, MaxCriteria + 1} {
		if _, err := Grammar(PhaseReview, GrammarOptions{Criteria: n}); err == nil {
			t.Errorf("%d criteria accepted", n)
		}
	}
	twelve := mustGrammar(t, PhaseReview, GrammarOptions{Criteria: MaxCriteria})
	var es []string
	for i := 1; i <= MaxCriteria; i++ {
		es = append(es, entry(strconv.Itoa(i), "met", "ok"))
	}
	if !twelve.accepts("[" + strings.Join(es, ",") + "]") {
		t.Error("rejected 12 entries")
	}
}

// A lazy grammar starts with what llama-server replays: the trigger.
func TestLazyRoots(t *testing.T) {
	action := `{"tool": "rollback_attempt", "args": {}}`
	think := mustGrammar(t, PhaseAct, GrammarOptions{Header: ThinkHeader})
	harmony := mustGrammar(t, PhaseAct, GrammarOptions{Header: HarmonyHeader})
	plain := mustGrammar(t, PhaseAct, GrammarOptions{})
	for _, c := range []struct {
		g      gGrammar
		text   string
		accept bool
	}{
		{think, "</think>\n\n" + action, true},
		{think, action, false},
		{harmony, "<|channel|>final<|message|>" + action, true},
		{harmony, "<|constrain|>json<|message|>" + action, true}, // the model's own header
		{harmony, "<|constrain|>" + action, true},                // "<|constrain|>{" seen in Question 3b
		{harmony, "<|constrain|>javascript<|message|>" + action, false},
		{harmony, "<|channel|>commentary to=repo_browser.edit code<|message|>" + action, true}, // seen in LTRL-97
		{harmony, "<|channel|>commentary to=assistant <|constrain|>json<|message|>" + action, true},
		{harmony, "<|channel|>commentary to=assistant<|message|>" + action, true},
		{harmony, "<|channel|>commentary to=repo_browser.edit code<|message|>I will edit it.", false},
		{harmony, "<|channel|>commentary<|message|>" + action, false}, // a note, never a trigger
		{harmony, action, false},
		{plain, " " + action, true},
		{plain, "</think>" + action, false},
	} {
		if got := c.g.accepts(c.text); got != c.accept {
			t.Errorf("accepts(%q) = %v", c.text, got)
		}
	}
	if !ThinkHeader.Lazy() || !HarmonyHeader.Lazy() || (Header{}).Lazy() {
		t.Error("Lazy")
	}
}

func TestGrammarOptionErrors(t *testing.T) {
	for _, d := range []int{0, MaxFrameDepth + 1} {
		if _, err := Grammar(PhaseFocus, GrammarOptions{FrameDepth: d}); err == nil {
			t.Errorf("frame depth %d accepted", d)
		}
	}
	if _, err := Grammar("orient", GrammarOptions{}); err == nil {
		t.Error("ORIENT has no grammar")
	}
}
