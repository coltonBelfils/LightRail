package main

import (
	"strings"
	"testing"
)

func TestCanaryGrammarRoot(t *testing.T) {
	lazy := canaryGrammar(profiles["gpt-oss"], true)
	if !strings.HasPrefix(lazy, `root ::= "<|channel|>final<|message|>" ws canary`) {
		t.Errorf("lazy root %q", lazy[:60])
	}
	if g := canaryGrammar(profiles["glm"], false); !strings.HasPrefix(g, "root ::= ws canary\n") {
		t.Errorf("zero-think root %q", g[:30])
	}
	for _, rule := range []string{"canary ::=", "string ::=", "char ::=", "ws ::="} {
		if !strings.Contains(lazy, rule) {
			t.Errorf("grammar has no %s", rule)
		}
	}
}

func TestDetectorsTellCanaryFromAction(t *testing.T) {
	if !canaryRE.MatchString(`final<|message|>{ "grammar":"on","text":"x"}`) || canaryRE.MatchString(`{"action":"reply"}`) {
		t.Error("canary detector")
	}
	if !actionRE.MatchString("{\n\"action\": \"reply\"}") || actionRE.MatchString(`the "action" word`) {
		t.Error("action detector")
	}
}

func TestIndexSeq(t *testing.T) {
	if indexSeq([]int{1, 2, 3, 2, 3}, []int{2, 3}) != 1 || indexSeq([]int{1, 2}, []int{3}) != -1 || indexSeq([]int{1}, []int{1, 2}) != -1 {
		t.Error("indexSeq")
	}
}
