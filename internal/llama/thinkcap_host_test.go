//go:build host

package llama

import (
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
)

// The chosen models' profiles pass Check with their real tokenizers, a
// Harmony profile with <|end|> added does not, and one real turn under
// each comes back as a valid action.
func TestThinkProfilesOnTheChosenModels(t *testing.T) {
	const task = "The tests in cache_test.go now pass. Tell LightRail you are ready to verify."
	for _, m := range []struct {
		file    string
		profile ThinkProfile
		prompt  string
	}{
		{hostModels[0].file, NonThinking,
			"<|im_start|>system\nAnswer with one JSON action: {\"tool\": ..., \"args\": {...}}.<|im_end|>\n" +
				"<|im_start|>user\n" + task + "<|im_end|>\n<|im_start|>assistant\n"},
		{hostModels[1].file, Harmony,
			"<|start|>system<|message|>Reasoning: low<|end|><|start|>developer<|message|>Answer with one JSON action: " +
				"{\"tool\": ..., \"args\": {...}}.<|end|><|start|>user<|message|>" + task + "<|end|><|start|>assistant"},
	} {
		t.Run(m.file, func(t *testing.T) {
			ctx := context.Background()
			c := startTokenizerServer(t, filepath.Join(hostModelDir, m.file))
			if err := m.profile.Check(ctx, c); err != nil {
				t.Fatal(err)
			}
			if m.profile.Thinking() {
				bad := m.profile
				bad.EndTags = append(append([]string{}, bad.EndTags...), "<|end|>")
				if err := bad.Check(ctx, c); err == nil {
					t.Error("Check took <|end|> as an end tag")
				}
			}
			prompt, err := c.TokenizeTrusted(ctx, m.prompt)
			if err != nil {
				t.Fatal(err)
			}
			tr, err := m.profile.RunTurn(ctx, c, prompt, TurnSpec{
				Phase: PhaseAct, Think: 64, Action: 128, Sampling: map[string]any{"temperature": 0.2},
			}, nil)
			if err != nil {
				t.Fatal(err)
			}
			res := tr.Last()
			// The action follows the answer header the grammar starts with.
			text := res.Text
			if i := strings.LastIndex(text, "<|message|>"); i >= 0 {
				text = text[i+len("<|message|>"):]
			}
			var action struct {
				Tool string         `json:"tool"`
				Args map[string]any `json:"args"`
			}
			if err := json.Unmarshal([]byte(text), &action); err != nil || action.Tool == "" {
				t.Errorf("not an action: %q (%v)", res.Text, err)
			}
			t.Logf("%d tokens, stop %s: %q", len(tr.Tokens), res.StopType, res.Text)
		})
	}
}

// gpt-oss's tool-call header arms the grammar (LTRL-272). The header is only
// occasional, so the test makes it likely by biasing against the other two
// answer headers; the budget and the grammar work as in a normal turn.
func TestRecipientHeaderOnGptOss(t *testing.T) {
	ctx := context.Background()
	c := startTokenizerServer(t, filepath.Join(hostModelDir, hostModels[1].file), "-c", "4096", "-t", "8")
	if err := Harmony.Check(ctx, c); err != nil {
		t.Fatal(err)
	}
	var bias []any
	for _, text := range []string{"final", constrainTag} {
		ids, err := c.TokenizeTrusted(ctx, text)
		if err != nil || len(ids) != 1 {
			t.Fatalf("%q is tokens %v (%v), want one", text, ids, err)
		}
		bias = append(bias, []any{ids[0], -30})
	}
	prompt, err := c.TokenizeTrusted(ctx, "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"+
		"Knowledge cutoff: 2024-06\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. "+
		"Channel must be included for every message.<|end|><|start|>developer<|message|># Instructions\n\n"+
		"You edit a Go repository. Answer with one JSON action: {\"tool\": \"edit\", \"args\": {...}}.<|end|>"+
		"<|start|>user<|message|>Create pad_test.go in internal/pad with a table test for func Pad(n int) int, "+
		"which rounds n up to a multiple of 256.<|end|><|start|>assistant")
	if err != nil {
		t.Fatal(err)
	}
	old := Harmony
	old.EndTags, old.Triggers = Harmony.EndTags[:2], Harmony.Triggers[:2]
	for _, p := range []struct {
		name    string
		profile ThinkProfile
	}{{"old", old}, {"new", Harmony}} {
		seen, bad := 0, 0
		for seed := range 8 {
			tr, err := p.profile.RunTurn(ctx, c, prompt, TurnSpec{Phase: PhaseAct, Think: 250, Action: 1024,
				Sampling: map[string]any{"temperature": 0.7, "seed": seed, "logit_bias": bias}}, nil)
			if err != nil {
				t.Fatal(err)
			}
			text := tr.Last().Text
			a, err := tr.Action()
			t.Logf("%s seed %d: guarded %v, truncated %v, action error %v: %.400q", p.name, seed, tr.Unarmed != nil, tr.Truncated, err, text)
			if !strings.Contains(text, recipientTag+"=") || tr.Truncated {
				continue
			}
			seen++
			var action struct{ Tool string }
			if err != nil || json.Unmarshal(a, &action) != nil || action.Tool == "" {
				bad++
			}
		}
		t.Logf("%s profile: %d turns with a recipient header, %d without a valid action", p.name, seen, bad)
		if p.name == "new" && (seen == 0 || bad > 0) {
			t.Errorf("want at least one recipient header and a valid action after each")
		}
	}
}
