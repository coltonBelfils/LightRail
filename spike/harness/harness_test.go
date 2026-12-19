package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func chunk(t *testing.T, s string) Chunk {
	t.Helper()
	var c Chunk
	if err := json.Unmarshal([]byte(s), &c); err != nil {
		t.Fatal(err)
	}
	return c
}

func collect(t *testing.T, tokenize func(string) ([]int, error), eog map[int]bool, chunks ...string) (*collector, []int, bool) {
	t.Helper()
	c := &collector{tokenize: tokenize}
	for _, s := range chunks {
		if err := c.add(chunk(t, s)); err != nil {
			t.Fatal(err)
		}
	}
	toks, stripped, err := c.finish(eog)
	if err != nil {
		t.Fatal(err)
	}
	return c, toks, stripped
}

func noTokenize(text string) ([]int, error) {
	return nil, fmt.Errorf("unexpected tokenize(%q)", text)
}

// Shapes copied from a Qwen3-Coder stream at the pinned build.
func TestCollectorSkipsProgressAndStripsEOG(t *testing.T) {
	c, toks, stripped := collect(t, noTokenize, map[int]bool{151645: true},
		`{"content":"","tokens":[0],"stop":false,"tokens_predicted":0,"prompt_progress":{"total":68,"cache":0,"processed":0}}`,
		`{"content":"","tokens":[0],"stop":false,"tokens_predicted":0,"prompt_progress":{"total":68,"cache":0,"processed":68}}`,
		`{"content":"{\"","tokens":[4913],"stop":false,"tokens_predicted":1}`,
		`{"content":"action","tokens":[1311],"stop":false,"tokens_predicted":2}`,
		`{"content":"","tokens":[151645],"stop":false,"tokens_predicted":3}`,
		`{"content":"","tokens":[],"stop":true,"stop_type":"eos","tokens_predicted":3,"timings":{"prompt_n":68,"cache_n":0}}`,
	)
	if !slices.Equal(toks, []int{4913, 1311}) || !stripped {
		t.Errorf("tokens %v, stripped %v; want [4913 1311], true", toks, stripped)
	}
	if got := c.text.String(); got != `{"action` {
		t.Errorf("text %q", got)
	}
	if c.final == nil || c.final.Timings.PromptN != 68 || c.final.StopType != "eos" {
		t.Errorf("final chunk %+v", c.final)
	}
	if len(c.gaps) != 0 {
		t.Errorf("gaps %v", c.gaps)
	}
}

func TestCollectorRepairsAGapFromTheChunk(t *testing.T) {
	tokenize := func(text string) ([]int, error) {
		if text != "é" {
			return nil, fmt.Errorf("tokenize(%q)", text)
		}
		return []int{7, 8, 9}, nil
	}
	c, toks, _ := collect(t, tokenize, nil,
		`{"content":"a","tokens":[5],"tokens_predicted":1}`,
		`{"content":"é","tokens":[9],"tokens_predicted":4}`,
		`{"content":"b","tokens":[6],"tokens_predicted":5}`,
		`{"content":"","tokens":[],"stop":true,"tokens_predicted":5,"timings":{}}`,
	)
	if !slices.Equal(toks, []int{5, 7, 8, 9, 6}) {
		t.Errorf("tokens %v, want [5 7 8 9 6]", toks)
	}
	if want := []Gap{{At: 1, Size: 2, Repaired: true}}; !slices.Equal(c.gaps, want) {
		t.Errorf("gaps %v, want %v", c.gaps, want)
	}
}

func TestCollectorRetokenizesWhenTheChunkDoesNotExplainTheGap(t *testing.T) {
	tokenize := func(text string) ([]int, error) {
		switch text {
		case "é": // does not end with the received ID
			return []int{1, 2, 3}, nil
		case "aéb":
			return []int{5, 70, 6}, nil
		}
		return nil, fmt.Errorf("tokenize(%q)", text)
	}
	c, toks, _ := collect(t, tokenize, nil,
		`{"content":"a","tokens":[5],"tokens_predicted":1}`,
		`{"content":"é","tokens":[9],"tokens_predicted":4}`,
		`{"content":"b","tokens":[6],"tokens_predicted":5}`,
		`{"content":"","tokens":[],"stop":true,"tokens_predicted":5,"timings":{}}`,
	)
	if !slices.Equal(toks, []int{5, 70, 6}) {
		t.Errorf("tokens %v, want the whole text re-tokenized", toks)
	}
	if len(c.gaps) != 1 || c.gaps[0].Repaired {
		t.Errorf("gaps %v, want one unrepaired", c.gaps)
	}
}

func TestCollectorNeedsAStopChunk(t *testing.T) {
	c := &collector{tokenize: noTokenize}
	if err := c.add(chunk(t, `{"content":"a","tokens":[5],"tokens_predicted":1}`)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := c.finish(nil); err == nil {
		t.Error("finish without a stop chunk succeeded")
	}
}

func TestStreamParsesServerSentEvents(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || r.URL.Path != "/completion" {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		fmt.Fprint(w, "data: {\"content\":\"a\",\"tokens\":[5],\"tokens_predicted\":1}\n\n")
		fmt.Fprint(w, ": comment\n\n")
		fmt.Fprint(w, "data: {\"content\":\"\",\"tokens\":[],\"stop\":true,\"timings\":{\"prompt_n\":3}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	c := &Client{URL: srv.URL, HTTP: srv.Client()}
	var raws []string
	var chunks []Chunk
	err := c.Stream(context.Background(), map[string]any{"prompt": []int{1}}, func(raw []byte, ch Chunk) error {
		raws = append(raws, string(raw))
		chunks = append(chunks, ch)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 2 || chunks[0].Content != "a" || !chunks[1].Stop || chunks[1].Timings.PromptN != 3 {
		t.Errorf("chunks %+v", chunks)
	}
	if !strings.HasPrefix(raws[0], `{"content":"a"`) {
		t.Errorf("raw %q", raws[0])
	}
}

func TestStreamReportsServerErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, "data: {\"error\":{\"code\":500,\"message\":\"boom\"}}\n\n")
	}))
	defer srv.Close()
	c := &Client{URL: srv.URL, HTTP: srv.Client()}
	err := c.Stream(context.Background(), map[string]any{}, func([]byte, Chunk) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "boom") {
		t.Errorf("err = %v, want the server's error", err)
	}
}

// A lazy grammar's root must begin with the trigger, which llama-server
// replays into the grammar (§4.4).
func TestGrammarRoot(t *testing.T) {
	if g := grammarFor(profiles["gpt-oss"]); !strings.HasPrefix(g, `root ::= "<|channel|>final<|message|>" ws action`) {
		t.Errorf("gpt-oss grammar starts %q", g[:60])
	}
	if g := grammarFor(profiles["qwen3-coder"]); !strings.HasPrefix(g, "root ::= ws action\n") {
		t.Errorf("qwen3-coder grammar starts %q", g[:40])
	}
}

func TestServerFlagsComeOnceFromTheProfile(t *testing.T) {
	args := func(c CacheSettings) []string {
		s, err := NewServer("/m.gguf", t.TempDir()+"/server.log", ServerOptions{Port: 8081, Ctx: 16384, Threads: 8, ThreadsBatch: 8, Cache: c})
		if err != nil {
			t.Fatal(err)
		}
		s.log.Close()
		return s.args
	}
	value := func(args []string, flag string) string {
		n, v := 0, ""
		for i, a := range args {
			if a == flag && i+1 < len(args) {
				n, v = n+1, args[i+1]
			}
		}
		if n != 1 {
			t.Errorf("%s appears %d times in %q", flag, n, args)
		}
		return v
	}
	q := args(profiles["qwen3-coder"].Cache)
	for flag, want := range map[string]string{"--flash-attn": "off", "--cache-type-k": "q8_0", "--cache-type-v": "f16", "-ub": "128"} {
		if got := value(q, flag); got != want {
			t.Errorf("qwen3-coder %s = %q, want %q", flag, got, want)
		}
	}
	// Command-line overrides win, and only the fields they set.
	o := args(profiles["qwen3-coder"].Cache.override(CacheSettings{FlashAttn: "on", TypeV: "q4_0"}))
	if value(o, "--flash-attn") != "on" || value(o, "--cache-type-v") != "q4_0" || value(o, "-ub") != "128" {
		t.Errorf("overridden args %q", o)
	}
	// gpt-oss keeps §4.1's defaults and llama-server's -ub.
	g := args(profiles["gpt-oss"].Cache)
	if value(g, "--flash-attn") != "on" || value(g, "--cache-type-v") != "q8_0" || slices.Contains(g, "-ub") {
		t.Errorf("gpt-oss args %q", g)
	}
}
