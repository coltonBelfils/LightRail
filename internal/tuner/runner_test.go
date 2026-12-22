package tuner

import (
	"context"
	"strings"
	"testing"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

func TestEditFixtures(t *testing.T) {
	for _, task := range Tasks {
		if _, ok := editFixtures[task.Name]; !ok {
			t.Errorf("task %q has no fixture", task.Name)
		}
	}
	start := strings.Index(renameFile, "// pool opens")
	oldFn := renameFile[start:]
	newFn := strings.NewReplacer("params", "query", "cacheKiB", "cacheKB").Replace(oldFn)
	cases := []struct {
		task string
		args map[string]any
		ok   bool
	}{
		{"rename", map[string]any{"op": "replace_text", "old_block": oldFn, "new_block": newFn}, true},
		{"rename", map[string]any{"op": "replace_text", "old_block": "q.Set(", "new_block": newFn}, false},
		{"rename", map[string]any{"op": "replace_text", "old_block": oldFn, "new_block": oldFn}, false},
		{"rename", map[string]any{"op": "create", "path": "x.go", "content": newFn}, false},
		{"new-test", map[string]any{"op": "create", "path": "internal/tuner/pad_test.go", "content": "package tuner\n\nfunc TestPad256(t *testing.T) {}\n"}, true},
		{"new-test", map[string]any{"op": "create", "path": "internal/tuner/pad.go", "content": "func TestPad256"}, false},
		{"new-test", map[string]any{"op": "replace_text", "old_block": "x", "new_block": "y"}, false},
	}
	for i, c := range cases {
		err := editFixtures[c.task].check(c.args)
		if (err == nil) != c.ok {
			t.Errorf("case %d (%s): err %v, want ok=%v", i, c.task, err, c.ok)
		}
	}
}

// Edit turns use the model's sampling, and the same seeds at each depth,
// whatever ran before at another depth (LTRL-273).
func TestEditSampling(t *testing.T) {
	var got []map[string]any
	header := harmonyReply("<|start|>assistant<|channel|>final<|message|>")
	_, c, _ := newFakeLlama(t, "<|return|>", func(prompt string, body map[string]any) string {
		if _, ok := body["seed"]; ok { // not the untimed prefix reads
			got = append(got, body)
		}
		return header(prompt, body)
	})
	r := (&Onboarder{}).runner(HarmonyChat, llama.Harmony)
	r.client, r.filler, r.turns = c, map[int][]int{}, map[int]int{}
	for _, depth := range []int{1500, 1500, 3000, 3000} {
		if _, err := r.Edit(context.Background(), Tasks[0], depth); err != nil {
			t.Fatal(err)
		}
	}
	if len(got) != 4 {
		t.Fatalf("%d requests", len(got))
	}
	for i, seed := range []float64{1, 2, 1, 2} {
		b := got[i]
		if b["seed"] != seed || b["temperature"] != 0.2 || b["top_p"] != 0.95 || b["top_k"] != 40.0 ||
			b["repeat_penalty"] != 1.1 || b["repeat_last_n"] != 128.0 {
			t.Errorf("request %d: seed %v, temperature %v, top_p %v, top_k %v, repeat_penalty %v over %v", i, b["seed"],
				b["temperature"], b["top_p"], b["top_k"], b["repeat_penalty"], b["repeat_last_n"])
		}
	}
}

// Every edit turn times only the tokens after the filler, on a
// sliding-window model at every -ub, also right after the depth changes
// (LTRL-274).
func TestEditTimesOnlyNewTokens(t *testing.T) {
	for _, ub := range []int{0, 128, 256, 512} { // 0: no sliding window
		f, c, _ := newFakeLlama(t, "<|return|>", harmonyReply("<|start|>assistant<|channel|>final<|message|>"))
		f.swaUBatch, f.maxCkpts = ub, tunerCheckpoints
		r := (&Onboarder{}).runner(HarmonyChat, llama.Harmony)
		r.client, r.filler, r.turns = c, map[int][]int{}, map[int]int{}
		for _, depth := range []int{1500, 1500, 12000, 12000} {
			for _, task := range Tasks {
				s, err := r.Edit(context.Background(), task, depth)
				if err != nil {
					t.Fatal(err)
				}
				// The fake splits words into more tokens than a real model.
				body := max(PromptTokens, len(f.tokenize(editFixtures[task.Name].file+editFixtures[task.Name].ask, true)))
				if s.PromptN < body || s.PromptN > body+60 {
					t.Errorf("-ub %d, %s at %d: timed %d prompt tokens, want about %d", ub, task.Name, depth, s.PromptN, body)
				}
			}
		}
	}
}
