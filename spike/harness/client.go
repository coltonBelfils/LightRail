package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// Client talks to one llama-server.
type Client struct {
	URL  string
	HTTP *http.Client
}

func (c *Client) post(ctx context.Context, path string, body any) (*http.Response, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.URL+path, bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return nil, fmt.Errorf("%s: HTTP %d: %s", path, resp.StatusCode, msg)
	}
	return resp, nil
}

// Health reports whether the server has loaded its model.
func (c *Client) Health(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.URL+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	var out struct {
		Status string `json:"status"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return err
	}
	if out.Status != "ok" {
		return fmt.Errorf("health: %q", out.Status)
	}
	return nil
}

// Tokenize returns the token IDs of text. With special false, text that looks
// like a special token (such as "<|im_end|>") is tokenized as plain text.
func (c *Client) Tokenize(ctx context.Context, text string, special bool) ([]int, error) {
	resp, err := c.post(ctx, "/tokenize", map[string]any{"content": text, "parse_special": special})
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("/tokenize: %w", err)
	}
	return out.Tokens, nil
}

// Timings is the timings object of the final chunk.
type Timings struct {
	CacheN             int     `json:"cache_n"`
	PromptN            int     `json:"prompt_n"`
	PromptMS           float64 `json:"prompt_ms"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedMS        float64 `json:"predicted_ms"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
	DraftN             int     `json:"draft_n"`          // speculative: drafted tokens
	DraftAccepted      int     `json:"draft_n_accepted"` // speculative: drafted tokens accepted
}

// Chunk is one streamed /completion event.
type Chunk struct {
	Content         string          `json:"content"`
	Tokens          []int           `json:"tokens"`
	Stop            bool            `json:"stop"`
	StopType        string          `json:"stop_type"`
	TokensPredicted int             `json:"tokens_predicted"`
	PromptProgress  json.RawMessage `json:"prompt_progress"`
	Timings         *Timings        `json:"timings"`
	Error           json.RawMessage `json:"error"`
}

// Stream posts a streaming /completion and calls fn with each chunk and its
// raw JSON. raw is only valid during the call.
func (c *Client) Stream(ctx context.Context, body map[string]any, fn func(raw []byte, ch Chunk) error) error {
	resp, err := c.post(ctx, "/completion", body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	sc := bufio.NewScanner(resp.Body)
	// The final chunk repeats the grammar and settings, so it can be long.
	sc.Buffer(make([]byte, 64<<10), 64<<20)
	for sc.Scan() {
		data, ok := bytes.CutPrefix(sc.Bytes(), []byte("data: "))
		if !ok {
			continue
		}
		if string(data) == "[DONE]" {
			return nil
		}
		var ch Chunk
		if err := json.Unmarshal(data, &ch); err != nil {
			return fmt.Errorf("chunk %.200q: %w", data, err)
		}
		if ch.Error != nil {
			return fmt.Errorf("server error: %s", ch.Error)
		}
		if err := fn(data, ch); err != nil {
			return err
		}
	}
	return sc.Err()
}

// Gap is a place where the stream skipped token IDs: a character that spans
// several tokens arrives as one chunk carrying only the last ID (§4.1).
type Gap struct {
	At       int  `json:"at"`  // generated tokens received before it
	Size     int  `json:"gap"` // IDs missing
	Repaired bool `json:"repaired"`
}

// collector rebuilds the exact generated token IDs from the stream (§4.1).
type collector struct {
	tokenize func(text string) ([]int, error) // with parse_special false
	tokens   []int
	text     strings.Builder
	gaps     []Gap
	lost     int // IDs of unrepaired gaps, which never arrive
	final    *Chunk
	chunks   int
}

func (c *collector) add(ch Chunk) error {
	c.chunks++
	if ch.Stop {
		c.final = &ch
	}
	// Prefill progress chunks carry "tokens": [0] at the pinned build. 0 is a
	// real token ID, so they are recognised by prompt_progress, not by value.
	if ch.PromptProgress != nil {
		return nil
	}
	var toks []int
	for _, t := range ch.Tokens {
		if t >= 0 {
			toks = append(toks, t)
		}
	}
	if received := len(c.tokens) + c.lost + len(toks); len(toks) > 0 && ch.TokensPredicted > received {
		g := Gap{At: len(c.tokens), Size: ch.TokensPredicted - received}
		// Step 1: the chunk's text, tokenized, is the missing IDs plus the last.
		fixed, err := c.tokenize(ch.Content)
		if err != nil {
			return err
		}
		if len(fixed) == g.Size+1 && fixed[g.Size] == toks[len(toks)-1] {
			toks = append(fixed[:g.Size:g.Size], toks...)
			g.Repaired = true
		} else {
			c.lost += g.Size
		}
		c.gaps = append(c.gaps, g)
	}
	c.tokens = append(c.tokens, toks...)
	c.text.WriteString(ch.Content)
	return nil
}

// finish returns the generated IDs without a trailing end-of-generation token.
func (c *collector) finish(eog map[int]bool) (tokens []int, eogStripped bool, err error) {
	if c.final == nil {
		return nil, false, errors.New("stream ended without a stop chunk")
	}
	tokens = c.tokens
	for _, g := range c.gaps {
		if !g.Repaired {
			// Step 2: rebuild from the whole text; the next turn may re-read it.
			if tokens, err = c.tokenize(c.text.String()); err != nil {
				return nil, false, err
			}
			break
		}
	}
	if n := len(tokens); n > 0 && eog[tokens[n-1]] {
		return tokens[:n-1], true, nil
	}
	return tokens, false, nil
}

// SlotResult is the reply to POST /slots/0?action=save or restore.
type SlotResult struct {
	Filename  string `json:"filename"`
	NSaved    int    `json:"n_saved"`
	NWritten  int64  `json:"n_written"`
	NRestored int    `json:"n_restored"`
	NRead     int64  `json:"n_read"`
	Timings   struct {
		SaveMS    float64 `json:"save_ms"`
		RestoreMS float64 `json:"restore_ms"`
	} `json:"timings"`
}

// Slot saves slot 0 to, or restores it from, filename in --slot-save-path.
func (c *Client) Slot(ctx context.Context, action, filename string) (SlotResult, error) {
	var out SlotResult
	resp, err := c.post(ctx, "/slots/0?action="+action, map[string]any{"filename": filename})
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return out, fmt.Errorf("/slots %s: %w", action, err)
	}
	return out, nil
}
