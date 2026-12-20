package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
)

// byteTokenizer is a /tokenize that returns one ID per byte, plus 1000 when
// special tokens are parsed, so tests can tell trusted from untrusted text.
func byteTokenizer(t *testing.T) *Client {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Content string `json:"content"`
			Special bool   `json:"parse_special"`
		}
		if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
			t.Error(err)
		}
		ids := []int{}
		for _, b := range []byte(in.Content) {
			if in.Special {
				ids = append(ids, 1000+int(b))
			} else {
				ids = append(ids, int(b))
			}
		}
		json.NewEncoder(w).Encode(map[string]any{"tokens": ids})
	}))
	t.Cleanup(srv.Close)
	return &Client{URL: srv.URL, HTTP: srv.Client()}
}

// Rewind keeps the pre-turn prompt unchanged and appends the notice as
// untrusted text, so the next request is that prompt plus new IDs only.
func TestRewindKeepsThePreTurnPrompt(t *testing.T) {
	ctx := context.Background()
	for _, model := range []string{"qwen3-coder", "gpt-oss"} {
		s := &Session{client: byteTokenizer(t), profile: profiles[model]}
		s.tokens = []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
		s.sentLen = 6 // the truncated turn's prompt; 7-10 are its output
		if err := s.Rewind(ctx, 6); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(s.tokens[:6], []int{1, 2, 3, 4, 5, 6}) {
			t.Errorf("%s: prefix %v", model, s.tokens[:6])
		}
		notice := []int{}
		for _, b := range []byte(truncatedNotice) {
			notice = append(notice, int(b))
		}
		i := indexOf(s.tokens[6:], notice)
		if i < 0 {
			t.Fatalf("%s: notice not appended as untrusted text: %v", model, s.tokens[6:])
		}
		if rest := s.tokens[6+i+len(notice):]; len(rest) == 0 || rest[0] < 1000 {
			t.Errorf("%s: no trusted delimiter after the notice: %v", model, rest)
		}
		if err := s.Rewind(ctx, len(s.tokens)+1); err == nil {
			t.Errorf("%s: rewinding past the end did not fail", model)
		}
	}
}

func indexOf(s, sub []int) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if slices.Equal(s[i:i+len(sub)], sub) {
			return i
		}
	}
	return -1
}

func TestNPredictReplacesTheBudget(t *testing.T) {
	s := &Session{profile: profiles["qwen3-coder"], NPredict: 40}
	body, err := s.requestBody(context.Background(), 0, 512)
	if err != nil {
		t.Fatal(err)
	}
	if body["n_predict"] != 40 {
		t.Errorf("n_predict = %v, want 40", body["n_predict"])
	}
}
