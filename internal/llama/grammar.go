package llama

import (
	"fmt"
	"strconv"
	"strings"
)

// The phase grammars (§4.4, §8.1). Every model turn is one JSON action,
//
//	{"tool": <name>, "args": {...}, "note"?: {"slot": ..., "text": ...}}
//
// whose tool must be one of its phase's at most 6. REVIEW instead answers
// with one entry per acceptance criterion. Keys come in the order written
// here; a grammar ends right after the closing bracket, so the model can
// only stop with its end-of-generation token.

// Phase names a grammar.
type Phase string

const (
	PhasePlan       Phase = "plan"        // PLAN and DIAGNOSE
	PhaseFocus      Phase = "focus"       // inside a focus frame (§5.2)
	PhaseAct        Phase = "act"         // ACT
	PhaseCommitPlan Phase = "commit_plan" // the forced last turn of a PLAN or DIAGNOSE visit (§8)
	PhaseReview     Phase = "review"      // REVIEW
)

// Header is what a lazy grammar's root starts with: one of the profile's
// trigger headers, because llama-server replays the matched trigger into
// the grammar (§4.4). The zero Header is for grammar_lazy false (zero-think
// turns, non-thinking models, phase 2 of a client-side budget).
type Header struct {
	alternatives []string // GBNF expressions
	rules        []string
}

// Lazy reports whether the header is for a lazy grammar.
func (h Header) Lazy() bool { return len(h.alternatives) > 0 }

// ThinkHeader is for <think> models: the trigger is </think>.
var ThinkHeader = TriggerHeader("</think>")

// HarmonyHeader is for gpt-oss. The answer header is either the forced
// sequence's <|channel|>final<|message|> or the model's own <|constrain|>,
// optionally followed by a content type ("json<|message|>"), or a tool-call
// header, "<|channel|>commentary to=repo_browser.edit code<|message|>"; a
// longer header is forced into one of these forms.
var HarmonyHeader = TriggerHeader("<|channel|>final<|message|>", constrainTag, recipientTag)

const (
	constrainTag = "<|constrain|>"
	// recipientTag starts a commentary message addressed to a tool. It stops
	// before "=", which the tokenizer may merge with the recipient's name.
	// Commentary without a recipient is a note before the answer, so it is
	// not a trigger (LTRL-272).
	recipientTag = "<|channel|>commentary to"
)

// TriggerHeader is a header that accepts any of the given trigger texts.
// Harmony's <|constrain|> may be followed by a content type, and its
// commentary recipient by the rest of that header.
func TriggerHeader(triggers ...string) Header {
	var h Header
	for _, t := range triggers {
		switch t {
		case constrainTag:
			h.alternatives = append(h.alternatives, gbnfLiteral(t)+" ctype?")
			h.rules = append(h.rules, `ctype ::= [a-zA-Z]{1,8} `+gbnfLiteral("<|message|>"))
		case recipientTag:
			h.alternatives = append(h.alternatives, gbnfLiteral(t)+" recipient")
			h.rules = append(h.rules, `recipient ::= "=" [a-zA-Z0-9_.-]{1,64} (" "? `+gbnfLiteral(constrainTag)+
				`)? (" "? [a-zA-Z]{1,8})? `+gbnfLiteral("<|message|>"))
		default:
			h.alternatives = append(h.alternatives, gbnfLiteral(t))
		}
	}
	return h
}

// GrammarOptions qualify a phase.
type GrammarOptions struct {
	Header Header
	// FrameDepth is the focus frame's depth (1 for the first child of the
	// root frame). push_focus is offered only below depth 3.
	FrameDepth int
	// NoPushFocus drops push_focus, once a visit's MaxFrameTurns are used up.
	NoPushFocus bool
	// Criteria is REVIEW's number of acceptance criteria, 1 to 12.
	Criteria int
}

// MaxFrameDepth is the deepest a focus frame can be.
const MaxFrameDepth = 3

// MaxCriteria is the most acceptance criteria a task may have (§8.1).
const MaxCriteria = 12

// field is one key of an argument object. expr is a GBNF expression.
type field struct {
	name     string
	expr     string
	optional bool
}

// tool is one tool and the argument shapes it accepts, as alternatives.
type tool struct {
	name   string
	shapes [][]field
}

func req(name, expr string) field { return field{name: name, expr: expr} }
func opt(name, expr string) field { return field{name: name, expr: expr, optional: true} }

// enum is a GBNF choice between JSON strings.
func enum(values ...string) string {
	q := make([]string, len(values))
	for i, v := range values {
		q[i] = gbnfLiteral(strconv.Quote(v))
	}
	return "(" + strings.Join(q, " | ") + ")"
}

// The tools of §8.1, with their argument shapes (§5.2, §6, §7).
var (
	toolCodeRead = tool{"code_read", [][]field{
		{req("path", "string"), req("outline", `"true"`)},
		{req("path", "string"), req("symbol", "string")},
		{req("path", "string"), req("lines", "line-range")},
	}}
	toolCodeSearch = tool{"code_search", [][]field{
		{req("query", "string"), req("kind", enum("text", "refs", "files")), opt("path_glob", "string")},
	}}
	toolLookup = tool{"lookup", [][]field{
		{req("source", enum("doc", "bank")), req("query", "string"), opt("lang", "string")},
	}}
	toolRunProbe = tool{"run_probe", [][]field{
		{req("inspect_id", "string"), req("args", "object")},
		{req("code", "string"), opt("lang", "string")},
	}}
	toolPushFocus = tool{"push_focus", [][]field{
		{req("goal", "string"), opt("max_turns", "[1-5]")},
	}}
	toolPopFocus = tool{"pop_focus", [][]field{
		{req("summary", "string"), opt("pin_to_interfaces", "strings")},
	}}
	toolCommitPlan = tool{"commit_plan", [][]field{
		{req("hypothesis", "string"), req("target_files", "strings1"), req("planned_edits", "strings1")},
	}}
	toolEdit = tool{"edit", [][]field{
		{req("op", enum("replace_text")), req("path", "string"), req("old_block", "string"), req("new_block", "string")},
		{req("op", enum("replace_symbol")), req("path", "string"), req("symbol_path", "string"), req("new_source", "string")},
		{req("op", enum("insert_after")), req("path", "string"), req("anchor_symbol", "string"), req("new_source", "string")},
		{req("op", enum("create")), req("path", "string"), req("content", "string")},
		{req("op", enum("delete")), req("path", "string")},
	}}
	toolBankApply = tool{"bank_apply", [][]field{
		{req("id", "string"), req("args", "object")},
	}}
	toolRollbackAttempt = tool{"rollback_attempt", [][]field{{}}}
	toolReadyToVerify   = tool{"ready_to_verify", [][]field{
		{opt("targeted_tests", "strings")},
	}}
)

// phaseTools returns the tools a phase offers, in the §8.1 table's order.
func phaseTools(p Phase, o GrammarOptions) ([]tool, error) {
	switch p {
	case PhasePlan:
		return []tool{toolCodeRead, toolCodeSearch, toolLookup, toolRunProbe, toolPushFocus, toolCommitPlan}, nil
	case PhaseFocus:
		if o.FrameDepth < 1 || o.FrameDepth > MaxFrameDepth {
			return nil, fmt.Errorf("grammar: focus frame depth %d, want 1 to %d", o.FrameDepth, MaxFrameDepth)
		}
		ts := []tool{toolCodeRead, toolCodeSearch, toolLookup, toolRunProbe}
		if o.FrameDepth < MaxFrameDepth && !o.NoPushFocus {
			ts = append(ts, toolPushFocus)
		}
		return append(ts, toolPopFocus), nil
	case PhaseAct:
		return []tool{toolCodeRead, toolCodeSearch, toolEdit, toolBankApply, toolRollbackAttempt, toolReadyToVerify}, nil
	case PhaseCommitPlan:
		return []tool{toolCommitPlan}, nil
	}
	return nil, fmt.Errorf("grammar: phase %q has no tools", p)
}

// Tools returns the names of the tools a phase's grammar allows.
func Tools(p Phase, o GrammarOptions) ([]string, error) {
	ts, err := phaseTools(p, o)
	if err != nil {
		return nil, err
	}
	names := make([]string, len(ts))
	for i, t := range ts {
		names[i] = t.name
	}
	return names, nil
}

// Grammar returns the GBNF grammar for a phase.
func Grammar(p Phase, o GrammarOptions) (string, error) {
	var b strings.Builder
	root := "action"
	if p == PhaseReview {
		root = "review"
	}
	if o.Header.Lazy() {
		fmt.Fprintf(&b, "root ::= (%s) ws %s\n", strings.Join(o.Header.alternatives, " | "), root)
		for _, r := range o.Header.rules {
			b.WriteString(r + "\n")
		}
	} else {
		fmt.Fprintf(&b, "root ::= ws %s\n", root)
	}
	used := map[string]bool{"string": true}
	if p == PhaseReview {
		if o.Criteria < 1 || o.Criteria > MaxCriteria {
			return "", fmt.Errorf("grammar: %d acceptance criteria, want 1 to %d", o.Criteria, MaxCriteria)
		}
		writeReview(&b, o.Criteria)
	} else {
		ts, err := phaseTools(p, o)
		if err != nil {
			return "", err
		}
		writeAction(&b, ts, used)
	}
	writeCommon(&b, used)
	return b.String(), nil
}

func writeAction(b *strings.Builder, ts []tool, used map[string]bool) {
	alts := make([]string, len(ts))
	for i, t := range ts {
		alts[i] = "tool-" + ruleName(t.name)
	}
	fmt.Fprintf(b, "action ::= \"{\" ws %s ws \":\" ws (%s) (ws \",\" ws note)? ws \"}\"\n",
		gbnfLiteral(`"tool"`), strings.Join(alts, " | "))
	for _, t := range ts {
		var shapes []string
		for _, s := range t.shapes {
			shapes = append(shapes, objectExpr(s, used))
		}
		fmt.Fprintf(b, "tool-%s ::= %s ws \",\" ws %s ws \":\" ws %s\n",
			ruleName(t.name), gbnfLiteral(strconv.Quote(t.name)), gbnfLiteral(`"args"`), choice(shapes))
	}
	fmt.Fprintf(b, "note ::= %s ws \":\" ws \"{\" ws %s ws \":\" ws %s ws \",\" ws %s ws \":\" ws string ws \"}\"\n",
		gbnfLiteral(`"note"`), gbnfLiteral(`"slot"`), enum("plan", "interfaces", "invariants"), gbnfLiteral(`"text"`))
}

// objectExpr is a JSON object with the fields in order. Optional fields
// must follow a required one, unless the object has just one field.
func objectExpr(fs []field, used map[string]bool) string {
	if len(fs) == 0 {
		return `"{" ws "}"`
	}
	kv := func(f field) string {
		for _, r := range []string{"line-range", "object", "strings", "strings1"} {
			if strings.Contains(f.expr, r) {
				used[r] = true
			}
		}
		return fmt.Sprintf(`%s ws ":" ws %s`, gbnfLiteral(strconv.Quote(f.name)), f.expr)
	}
	if fs[0].optional {
		if len(fs) != 1 {
			panic("grammar: an object's first field is optional")
		}
		return fmt.Sprintf(`"{" ws (%s)? ws "}"`, kv(fs[0]))
	}
	parts := []string{`"{" ws ` + kv(fs[0])}
	for _, f := range fs[1:] {
		if f.optional {
			parts = append(parts, fmt.Sprintf(`(ws "," ws %s)?`, kv(f)))
		} else {
			parts = append(parts, `ws "," ws `+kv(f))
		}
	}
	return strings.Join(parts, " ") + ` ws "}"`
}

func choice(alts []string) string {
	if len(alts) == 1 {
		return alts[0]
	}
	return "(" + strings.Join(alts, " | ") + ")"
}

// writeReview writes REVIEW's answer: exactly n entries, ids 1 to n in
// order, evidence at most 120 characters (§8.1).
func writeReview(b *strings.Builder, n int) {
	entries := make([]string, n)
	for i := range entries {
		entries[i] = fmt.Sprintf("review-%d", i+1)
	}
	fmt.Fprintf(b, "review ::= \"[\" ws %s ws \"]\"\n", strings.Join(entries, ` ws "," ws `))
	for i := range n {
		fmt.Fprintf(b, "review-%d ::= \"{\" ws %s ws \":\" ws \"%d\" ws \",\" ws %s ws \":\" ws status ws \",\" ws %s ws \":\" ws evidence ws \"}\"\n",
			i+1, gbnfLiteral(`"id"`), i+1, gbnfLiteral(`"status"`), gbnfLiteral(`"evidence"`))
	}
	fmt.Fprintf(b, "status ::= %s\n", enum("met", "unmet", "unverified"))
	b.WriteString(`evidence ::= "\"" char{0,120} "\""` + "\n")
}

func writeCommon(b *strings.Builder, used map[string]bool) {
	if used["line-range"] {
		b.WriteString(`line-range ::= "[" ws int ws "," ws int ws "]"` + "\n")
		b.WriteString(`int ::= [1-9] [0-9]{0,6}` + "\n")
	}
	if used["strings"] || used["strings1"] {
		b.WriteString(`strings ::= "[" ws (string (ws "," ws string)*)? ws "]"` + "\n")
		b.WriteString(`strings1 ::= "[" ws string (ws "," ws string)* ws "]"` + "\n")
	}
	if used["object"] {
		b.WriteString(`object ::= "{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}"` + "\n")
		b.WriteString(`array ::= "[" ws (value (ws "," ws value)*)? ws "]"` + "\n")
		b.WriteString(`value ::= object | array | string | number | "true" | "false" | "null"` + "\n")
		b.WriteString(`number ::= "-"? ("0" | [1-9] [0-9]{0,15}) ("." [0-9]{1,15})? ([eE] [-+]? [0-9]{1,3})?` + "\n")
	}
	b.WriteString(`string ::= "\"" char* "\""` + "\n")
	b.WriteString(`char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bnfrt] | "u" [0-9a-fA-F]{4})` + "\n")
	b.WriteString(`ws ::= [ \t\n]{0,2}` + "\n")
}

// ruleName turns a tool name into a GBNF rule name.
func ruleName(s string) string { return strings.ReplaceAll(s, "_", "-") }

// gbnfLiteral quotes s as a GBNF string literal.
func gbnfLiteral(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\t':
			b.WriteString(`\t`)
		case '\r':
			b.WriteString(`\r`)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}
