//go:build host

package llama

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A real save and restore with the pinned llama-server, and a truncated
// file reported as a miss.
func TestSlotsOnThePinnedServer(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	c := startTokenizerServer(t, filepath.Join(hostModelDir, hostModels[0].file), "--slot-save-path", dir)
	prompt, err := c.TokenizeTrusted(ctx, "<|im_start|>user\n"+strings.Repeat("Count the words in this sentence. ", 8)+"<|im_end|>\n<|im_start|>assistant\n")
	if err != nil {
		t.Fatal(err)
	}
	res, err := c.Complete(ctx, Request{Prompt: prompt, NPredict: 1, Fields: map[string]any{"temperature": 0}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	// The slot holds the prompt; the one generated token was sampled but
	// never evaluated.
	idx := &memIndex{}
	s := &Slots{Client: c, Dir: dir, Index: idx}
	key := KVKey{ModelID: "qwen", LlamaCommit: testCommit, CtxSize: 512, KVTypeK: "f16", KVTypeV: "f16", PrefixHash: "h"}
	n := len(prompt) + len(res.Tokens) - 1
	if _, err := s.Save(ctx, "host_test.bin", "r1", key, n); err != nil {
		t.Fatalf("save (%d prompt + %d generated tokens): %v", len(prompt), len(res.Tokens), err)
	}
	f, miss, err := s.Restore(ctx, key)
	if err != nil || miss != MissNone {
		t.Fatalf("restore: %q %v", miss, err)
	}
	// The restored slot serves the same prompt from cache.
	again, err := c.Complete(ctx, Request{Prompt: prompt, NPredict: 1, Fields: map[string]any{"temperature": 0}}, nil)
	if err != nil || again.Timings.PromptN > 1 {
		t.Errorf("after restore: prompt_n %d (cache_n %d), %v", again.Timings.PromptN, again.Timings.CacheN, err)
	}
	path := filepath.Join(dir, f.Name)
	b, _ := os.ReadFile(path)
	if err := os.WriteFile(path, b[:len(b)/2], 0o644); err != nil {
		t.Fatal(err)
	}
	// Restore must catch it: the pinned server crashes on it.
	if _, miss, err := s.Restore(ctx, key); err != nil || miss != MissGone {
		t.Errorf("truncated file: %q %v", miss, err)
	}
	if err := c.Health(ctx); err != nil {
		t.Errorf("the server did not survive: %v", err)
	}
}
