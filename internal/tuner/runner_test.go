package tuner

import (
	"strings"
	"testing"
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
