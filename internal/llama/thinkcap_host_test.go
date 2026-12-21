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
