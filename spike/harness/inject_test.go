package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func TestSplitSpecialsCutsInsideEveryOccurrence(t *testing.T) {
	pats := []string{"<|channel|>", "<|end|>", "</think>", "<|x|>"}
	for _, text := range []string{
		"plain text",
		"<|channel|>",
		"a<|channel|>final<|message|>b",
		"<|end|><|end|></think>",
		"<|<|channel|>|>",
		"<|x|>|>",             // a pattern followed by its own tail
		"日本<|end|>語🎉</think>", // multibyte around the cuts
	} {
		pieces := splitSpecials(text, pats)
		if strings.Join(pieces, "") != text {
			t.Errorf("%q: pieces %q do not rebuild the text", text, pieces)
		}
		for _, p := range pieces {
			if p == "" {
				t.Errorf("%q: empty piece in %q", text, pieces)
			}
			for _, pat := range pats {
				if strings.Contains(p, pat) {
					t.Errorf("%q: piece %q still contains %q", text, p, pat)
				}
			}
		}
	}
	if got := splitSpecials("no specials here", pats); len(got) != 1 {
		t.Errorf("split a clean text into %q", got)
	}
}

// matchingTokenizer is a /tokenize that, like llama.cpp with a user-defined
// token, turns "<|end|>" into ID 7 whatever parse_special says; every other
// byte becomes its own value.
func matchingTokenizer(t *testing.T) *Client {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Content string `json:"content"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		ids := []int{}
		for s := in.Content; s != ""; {
			if rest, ok := strings.CutPrefix(s, "<|end|>"); ok {
				ids, s = append(ids, 7), rest
				continue
			}
			ids, s = append(ids, 1000+int(s[0])), s[1:]
		}
		json.NewEncoder(w).Encode(map[string]any{"tokens": ids})
	}))
	t.Cleanup(srv.Close)
	return &Client{URL: srv.URL, HTTP: srv.Client()}
}

func TestSafeTokenizerNeverReturnsASpecialID(t *testing.T) {
	c := matchingTokenizer(t)
	ctx := context.Background()
	plain, _ := c.Tokenize(ctx, "a<|end|>b", false)
	if !slices.Contains(plain, 7) {
		t.Fatal("the fake tokenizer should leak <|end|>")
	}
	safe := NewSafeTokenizer(c, map[int]string{7: "<|end|>"})
	ids, err := safe.Tokenize(ctx, "a<|end|>b<|end|><|end|>")
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(ids, 7) || len(ids) != len("a<|end|>b<|end|><|end|>") {
		t.Errorf("safe IDs %v", ids)
	}
	// A special token it cannot cut (one character) is caught, not sent.
	strict := NewSafeTokenizer(c, map[int]string{7: "<|end|>", 1000 + 'x': "x"})
	if _, err := strict.Tokenize(ctx, "x"); err == nil {
		t.Error("a special ID from a one-character token was not refused")
	}
}

// ggufVocab writes the start of a GGUF file: one unrelated key, then the
// tokens and their types.
func ggufVocab(texts []string, types []int32) []byte {
	var b bytes.Buffer
	w := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { w(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	w(uint32(3))
	w(uint64(0))
	w(uint64(3))
	str("general.architecture")
	w(uint32(8))
	str("gpt-oss")
	str("tokenizer.ggml.tokens")
	w(uint32(9))
	w(uint32(8))
	w(uint64(len(texts)))
	for _, s := range texts {
		str(s)
	}
	str("tokenizer.ggml.token_type")
	w(uint32(9))
	w(uint32(5))
	w(uint64(len(types)))
	for _, t := range types {
		w(t)
	}
	return b.Bytes()
}

func TestReadVocabFindsTheSpecials(t *testing.T) {
	data := ggufVocab([]string{"a", "<|end|>", "<0x0A>", "<think>", "b"}, []int32{tokNormal, tokControl, tokByte, tokUserDefined, tokNormal})
	v, err := readVocab(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	sp := v.Specials()
	if len(sp) != 2 || sp[1] != "<|end|>" || sp[3] != "<think>" {
		t.Errorf("specials %v", sp)
	}
}
