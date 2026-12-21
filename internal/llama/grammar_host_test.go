//go:build host

package llama

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

// llama-server at the pin parses every golden grammar: each request
// generates one token under it. Harmony grammars go to gpt-oss, whose
// vocabulary has their preserved tokens; the rest to Qwen3-Coder.
func TestLlamaServerAcceptsEveryGrammar(t *testing.T) {
	for _, m := range []struct {
		file   string
		header string
		lazy   map[string]any
	}{
		{hostModels[0].file, "plain", nil},
		{hostModels[0].file, "think", map[string]any{
			"grammar_triggers": []map[string]any{{"type": 1, "value": "</think>"}},
			"preserved_tokens": []string{"<think>", "</think>"},
		}},
		{hostModels[1].file, "harmony", map[string]any{
			"grammar_triggers": []map[string]any{{"type": 1, "value": "<|channel|>final<|message|>"}, {"type": 1, "value": "<|constrain|>"}, {"type": 1, "value": "<|channel|>commentary to"}},
			"preserved_tokens": []string{"<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|constrain|>"},
		}},
	} {
		t.Run(m.header, func(t *testing.T) {
			c := startTokenizerServer(t, filepath.Join(hostModelDir, m.file))
			ctx := context.Background()
			prompt, err := c.TokenizeTrusted(ctx, "Reply with one JSON action.\n")
			if err != nil {
				t.Fatal(err)
			}
			// A broken grammar must fail, or the loop below proves nothing.
			bad := map[string]any{"grammar": "root ::= undefined-rule\n", "grammar_lazy": false}
			if _, err := c.Complete(ctx, Request{Prompt: prompt, NPredict: 1, Fields: bad}, nil); err == nil {
				t.Fatal("llama-server took a grammar with an undefined rule")
			}
			for _, gc := range grammarCases() {
				if !strings.HasSuffix(gc.name, "."+m.header) {
					continue
				}
				src, err := Grammar(gc.phase, gc.opts)
				if err != nil {
					t.Fatal(err)
				}
				fields := map[string]any{"grammar": src, "grammar_lazy": m.lazy != nil, "temperature": 0}
				for k, v := range m.lazy {
					fields[k] = v
				}
				if _, err := c.Complete(ctx, Request{Prompt: prompt, NPredict: 1, Fields: fields}, nil); err != nil {
					t.Errorf("%s: %v", gc.name, err)
				}
			}
		})
	}
}
