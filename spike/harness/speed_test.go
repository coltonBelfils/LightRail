package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCheckEdit(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.go")
	if err := os.WriteFile(path, []byte("package a\n\nfunc f() {}\n\nfunc g() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	task := speedTask{Path: path}
	for _, c := range []struct {
		text          string
		grammar, once bool
	}{
		{`{"action": "edit", "path": "a.go", "old_block": "func f() {}", "new_block": "func f() { return }"}`, true, true},
		{`{"action": "edit", "path": "b_test.go", "old_block": "", "new_block": "package a"}`, true, true},
		{`{"action": "edit", "path": "a.go", "old_block": "func f() {}"`, false, false},
		{`no action`, false, false},
	} {
		g, o := checkEdit(profiles["qwen3-coder"], task, c.text)
		if g != c.grammar || o != c.once {
			t.Errorf("%q: grammar %v once %v, want %v %v", c.text, g, o, c.grammar, c.once)
		}
	}
}

func TestCheckEditSkipsThinking(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.go")
	if err := os.WriteFile(path, []byte("package a\n\nfunc f() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	p := profiles["gpt-oss-constrain"]
	for _, text := range []string{
		"<|channel|>analysis<|message|>Old block:\n```\nfunc f() {}\n```<|end|><|start|>assistant<|channel|>final<|message|>" +
			`{"action":"edit","path":"a.go","old_block":"func f() {}","new_block":"func f() { return }"}`,
		"<|channel|>analysis<|message|>Use {braces}.<|end|><|start|>assistant<|channel|>final <|constrain|>json<|message|>" +
			`{"action":"edit","path":"a.go","old_block":"func f() {}","new_block":"x"}`,
	} {
		if g, o := checkEdit(p, speedTask{Path: path}, text); !g || !o {
			t.Errorf("grammar %v once %v for %q", g, o, text)
		}
	}
	if g, _ := checkEdit(p, speedTask{Path: path}, `<|channel|>analysis<|message|>{"action":"edit"}`); g {
		t.Error("an action inside thinking counted")
	}
}

func TestEditGrammarRoot(t *testing.T) {
	if g := editGrammar(profiles["qwen3-coder"]); !strings.HasPrefix(g, "root ::= ws action\n") {
		t.Errorf("qwen root: %q", g[:40])
	}
	g := editGrammar(profiles["gpt-oss-constrain"])
	if !strings.HasPrefix(g, `root ::= ("<|channel|>final<|message|>" | "<|constrain|>" ctype?) ws action`) || !strings.Contains(g, "ctype ::=") {
		t.Errorf("gpt-oss root: %q", g[:120])
	}
}

func TestSpecModesFrom(t *testing.T) {
	ms, err := specModesFrom("none, ngram-mod-short")
	if err != nil || len(ms) != 2 || ms[1].Args[len(ms[1].Args)-1] != "16" {
		t.Fatalf("%v %v", ms, err)
	}
	if _, err := specModesFrom("eagle"); err == nil {
		t.Error("unknown mode accepted")
	}
}
