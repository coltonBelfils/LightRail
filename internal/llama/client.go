package llama

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"strings"
	"time"
)

// Client talks to the one llama-server that lightraild runs (§4.1). Prompts
// are always token IDs: text reaches the model only through the two
// tokenize calls, which are named for what they may be given.
type Client struct {
	URL  string       // such as http://127.0.0.1:8081
	HTTP *http.Client // nil means a client with no overall timeout
	// EOG holds the model's end-of-generation token IDs. A trailing one is
	// stripped from every completion, so the arena owns turn delimiters.
	EOG map[int]bool
}

// NewClient returns a client for the server at url.
func NewClient(url string, eog []int) *Client {
	c := &Client{URL: strings.TrimRight(url, "/"), EOG: map[int]bool{}}
	for _, id := range eog {
		c.EOG[id] = true
	}
	return c
}

// ErrLoading means llama-server is up but still loading its model.
var ErrLoading = errors.New("llama-server is loading the model")

// StatusError is a non-200 reply.
type StatusError struct {
	Path   string
	Status int
	Body   string
}

func (e *StatusError) Error() string {
	return fmt.Sprintf("llama-server %s: HTTP %d: %s", e.Path, e.Status, e.Body)
}

func (c *Client) http() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return http.DefaultClient
}

func (c *Client) do(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.URL+path, r)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.http().Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		if path == "/health" && resp.StatusCode == http.StatusServiceUnavailable {
			return nil, ErrLoading
		}
		return nil, &StatusError{Path: path, Status: resp.StatusCode, Body: strings.TrimSpace(string(msg))}
	}
	return resp, nil
}

// Health returns nil once the model is loaded, ErrLoading while it loads,
// and another error if the server cannot be reached or answers otherwise.
func (c *Client) Health(ctx context.Context) error {
	resp, err := c.do(ctx, http.MethodGet, "/health", nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	var out struct {
		Status string `json:"status"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4096)).Decode(&out); err != nil {
		return fmt.Errorf("llama-server /health: %w", err)
	}
	if out.Status != "ok" {
		return fmt.Errorf("llama-server /health: status %q", out.Status)
	}
	return nil
}

// TokenizeTrusted tokenizes LightRail's own text, such as chat and channel
// delimiters, with special tokens recognised. Never give it text from a
// task, a repository, a tool or a model: that goes through SafeTokenizer.
func (c *Client) TokenizeTrusted(ctx context.Context, text string) ([]int, error) {
	return c.tokenize(ctx, text, true)
}

// tokenizeRawUntrusted tokenizes with parse_special false. That alone does
// not stop special-token injection at the pinned build (§4.1 item 4): only
// SafeTokenizer, which cuts the text first and checks the result, the
// leak scan (ScanLeaks) and the stream's dropped-token repair of the
// model's own output may call it.
func (c *Client) tokenizeRawUntrusted(ctx context.Context, text string) ([]int, error) {
	return c.tokenize(ctx, text, false)
}

func (c *Client) tokenize(ctx context.Context, text string, special bool) ([]int, error) {
	resp, err := c.do(ctx, http.MethodPost, "/tokenize", map[string]any{"content": text, "parse_special": special})
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("llama-server /tokenize: %w", err)
	}
	if out.Tokens == nil {
		out.Tokens = []int{}
	}
	return out.Tokens, nil
}

// Request is one /completion call. The client always sends prompt, stream,
// cache_prompt, return_tokens, return_progress and n_predict itself; Fields
// carries the rest (grammar, preserved_tokens, the reasoning-budget fields
// of §4.4, sampling), built by the think-cap and grammar code.
type Request struct {
	Prompt   []int
	NPredict int // at least 1
	Fields   map[string]any
}

// reserved are the fields the client sets; Fields may not.
var reserved = []string{"prompt", "stream", "cache_prompt", "return_tokens", "return_progress", "n_predict"}

func (r Request) body() (map[string]any, error) {
	if len(r.Prompt) == 0 {
		return nil, errors.New("completion: empty prompt")
	}
	if r.NPredict < 1 {
		return nil, fmt.Errorf("completion: n_predict %d, want at least 1", r.NPredict)
	}
	b := maps.Clone(r.Fields)
	if b == nil {
		b = map[string]any{}
	}
	for _, k := range reserved {
		if _, ok := b[k]; ok {
			return nil, fmt.Errorf("completion: Fields may not set %q", k)
		}
	}
	b["prompt"] = r.Prompt
	b["stream"] = true
	b["cache_prompt"] = true
	b["return_tokens"] = true
	b["return_progress"] = true
	b["n_predict"] = r.NPredict
	return b, nil
}

// Timings is the final chunk's timings object. CacheN is the prompt tokens
// reused from the slot, PromptN those evaluated now.
type Timings struct {
	CacheN             int     `json:"cache_n"`
	PromptN            int     `json:"prompt_n"`
	PromptMS           float64 `json:"prompt_ms"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedMS        float64 `json:"predicted_ms"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
	DraftN             int     `json:"draft_n"`          // speculative: tokens drafted
	DraftAccepted      int     `json:"draft_n_accepted"` // speculative: drafted tokens accepted
}

// Progress is a prefill progress report.
type Progress struct {
	Total     int     `json:"total"`
	Cache     int     `json:"cache"`
	Processed int     `json:"processed"`
	TimeMS    float64 `json:"time_ms"`
}

// Delta is what one streamed chunk adds. Exactly one of Progress and
// Tokens/Content is set.
type Delta struct {
	Progress *Progress
	Tokens   []int  // generated IDs as they arrived (gaps not yet filled)
	Content  string // their text
}

// Gap is a place where the stream skipped IDs: a character that spans
// several tokens arrives as one chunk carrying only the last ID (§4.1).
type Gap struct {
	At       int    `json:"at"`       // IDs before it in the stream (repaired ones included)
	Size     int    `json:"gap"`      // IDs missing
	Repaired bool   `json:"repaired"` // filled exactly from the chunk's text
	Text     string `json:"-"`        // the chunk's content
	n        int    // IDs the chunk carried
}

// Result is a finished completion.
type Result struct {
	// Tokens are the generated IDs, without a trailing EOG token. They are
	// appended to the arena verbatim, never re-tokenized from Text.
	Tokens      []int
	Text        string
	EOGStripped bool
	StopType    string // "eos", "limit", "word", or StopClient
	Truncated   bool   // the server truncated the prompt
	Timings     Timings
	Gaps        []Gap // in stream order
	// TokenGap means a gap could not be filled exactly, so the text of the
	// gap's chunks was re-tokenized: the IDs may differ from the ones the
	// server holds, and the next turn may re-read up to one turn of output.
	// It is reported as a token_gap warning.
	TokenGap bool
	// CutMidChar means generation ended inside a character: the server
	// counted IDs it never sent. The turn is truncated (§4.4).
	CutMidChar bool
	Elapsed    time.Duration
}

// chunk is one streamed /completion event at the pinned build.
type chunk struct {
	Content         string          `json:"content"`
	Tokens          []int           `json:"tokens"`
	Stop            bool            `json:"stop"`
	StopType        string          `json:"stop_type"`
	TokensPredicted int             `json:"tokens_predicted"`
	Truncated       bool            `json:"truncated"`
	PromptProgress  *Progress       `json:"prompt_progress"`
	Timings         *Timings        `json:"timings"`
	Error           json.RawMessage `json:"error"`
}

// ServerError is an error the server reported inside the stream.
type ServerError struct{ Body string }

func (e *ServerError) Error() string { return "llama-server /completion: " + e.Body }

// ErrStopStream, returned by an onDelta callback, ends generation where it
// is and keeps what arrived: Complete then returns the result so far with
// StopType StopClient and no error.
var ErrStopStream = errors.New("stop the stream")

// StopClient is the StopType of a result that the client stopped.
const StopClient = "client"

// Complete posts req and streams it. onDelta, if not nil, sees every chunk
// in order; an error from it abandons the request (the connection is
// closed, which aborts generation) and is returned, except ErrStopStream.
// Cancelling ctx does the same.
func (c *Client) Complete(ctx context.Context, req Request, onDelta func(Delta) error) (Result, error) {
	start := time.Now()
	body, err := req.body()
	if err != nil {
		return Result{}, err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel() // closes the connection on every early return
	resp, err := c.do(ctx, http.MethodPost, "/completion", body)
	if err != nil {
		return Result{}, err
	}
	defer resp.Body.Close()

	col := collector{tokenize: func(text string) ([]int, error) { return c.tokenizeRawUntrusted(ctx, text) }}
	sc := bufio.NewScanner(resp.Body)
	// The final chunk repeats the prompt and the settings, so it can be long.
	sc.Buffer(make([]byte, 64<<10), 64<<20)
	for sc.Scan() {
		line := sc.Bytes()
		data, ok := bytes.CutPrefix(line, []byte("data: "))
		if !ok {
			if e, ok := bytes.CutPrefix(line, []byte("error: ")); ok {
				return Result{}, &ServerError{Body: string(e)}
			}
			continue
		}
		if string(data) == "[DONE]" {
			break
		}
		var ch chunk
		if err := json.Unmarshal(data, &ch); err != nil {
			return Result{}, fmt.Errorf("llama-server /completion: chunk %.200q: %w", data, err)
		}
		if ch.Error != nil {
			return Result{}, &ServerError{Body: string(ch.Error)}
		}
		d, err := col.add(ch)
		if err != nil {
			return Result{}, err
		}
		if onDelta != nil && (d.Progress != nil || len(d.Tokens) > 0 || d.Content != "") {
			if err := onDelta(d); errors.Is(err, ErrStopStream) {
				cancel()
				res, err := col.stopped(c.EOG)
				res.Elapsed = time.Since(start)
				return res, err
			} else if err != nil {
				return Result{}, err
			}
		}
		if col.final != nil {
			break
		}
	}
	if err := sc.Err(); err != nil {
		if ctx.Err() != nil {
			return Result{}, ctx.Err()
		}
		return Result{}, fmt.Errorf("llama-server /completion: %w", err)
	}
	res, err := col.finish(c.EOG)
	res.Elapsed = time.Since(start)
	return res, err
}

// collector rebuilds the generated IDs from the stream (§4.1 item 4).
type collector struct {
	// tokenize is parse_special false. It only ever sees the model's own
	// output, one gap's text at a time.
	tokenize func(text string) ([]int, error)
	tokens   []int
	text     strings.Builder
	gaps     []Gap
	lost     int // IDs of gaps not filled, which never arrive
	final    *chunk
}

// add takes one chunk. The Delta's Tokens are the chunk's IDs with a
// repaired gap's IDs in front.
func (c *collector) add(ch chunk) (Delta, error) {
	if ch.Stop {
		c.final = &ch
	}
	// Prefill progress chunks carry "tokens": [0] at the pinned build. 0 is a
	// real token ID, so they are recognised by prompt_progress, not by value.
	if ch.PromptProgress != nil {
		return Delta{Progress: ch.PromptProgress}, nil
	}
	toks := ch.Tokens
	if k := ch.TokensPredicted - c.received() - len(toks); len(toks) > 0 && k > 0 {
		g := Gap{At: len(c.tokens), Size: k, Text: ch.Content, n: len(toks)}
		// Step 1: the chunk's text, tokenized, is the missing IDs plus the
		// one that arrived.
		fixed, err := c.tokenize(ch.Content)
		if err != nil {
			return Delta{}, fmt.Errorf("repairing a dropped token: %w", err)
		}
		if len(fixed) == k+1 && fixed[k] == toks[len(toks)-1] {
			toks = append(fixed[:k:k], toks...)
			g.Repaired, g.n = true, len(toks)
		} else {
			c.lost += k
		}
		c.gaps = append(c.gaps, g)
	}
	c.tokens = append(c.tokens, toks...)
	c.text.WriteString(ch.Content)
	return Delta{Tokens: toks, Content: ch.Content}, nil
}

// received counts the IDs the server has generated so far, sent or not.
func (c *collector) received() int { return len(c.tokens) + c.lost }

// stopped is the result of a stream the client stopped: there is no final
// chunk, so no timings, and the server may have generated more than it sent.
func (c *collector) stopped(eog map[int]bool) (Result, error) {
	c.final = &chunk{StopType: StopClient, TokensPredicted: c.received()}
	return c.finish(eog)
}

func (c *collector) finish(eog map[int]bool) (Result, error) {
	if c.final == nil {
		return Result{}, errors.New("llama-server /completion: stream ended without a stop chunk")
	}
	r := Result{
		Text:       c.text.String(),
		StopType:   c.final.StopType,
		Truncated:  c.final.Truncated,
		Gaps:       c.gaps,
		CutMidChar: c.final.TokensPredicted > c.received(),
	}
	var err error
	if r.Tokens, r.TokenGap, err = c.retokenizeGaps(); err != nil {
		return Result{}, err
	}
	if c.final.Timings != nil {
		r.Timings = *c.final.Timings
	}
	if r.Tokens == nil {
		r.Tokens = []int{}
	}
	if n := len(r.Tokens); n > 0 && eog[r.Tokens[n-1]] {
		r.Tokens, r.EOGStripped = r.Tokens[:n-1], true
	}
	return r, nil
}

// retokenizeGaps is step 2: for each gap step 1 could not fill, it replaces
// the IDs of that gap's chunk (and of any gap chunks right after it) with
// their text tokenized again. Every other ID stays as it arrived. The
// whole output is never re-tokenized: that would turn a delimiter the model
// quoted as ordinary tokens into the real one.
func (c *collector) retokenizeGaps() ([]int, bool, error) {
	out := make([]int, 0, len(c.tokens)+c.lost)
	next, changed := 0, false
	for i := 0; i < len(c.gaps); i++ {
		g := c.gaps[i]
		if g.Repaired {
			continue
		}
		start, end, text := g.At, g.At+g.n, g.Text
		for i+1 < len(c.gaps) && !c.gaps[i+1].Repaired && c.gaps[i+1].At == end {
			i++
			end += c.gaps[i].n
			text += c.gaps[i].Text
		}
		ids, err := c.tokenize(text)
		if err != nil {
			return nil, false, fmt.Errorf("re-tokenizing a dropped token's text: %w", err)
		}
		out = append(out, c.tokens[next:start]...)
		out = append(out, ids...)
		next, changed = end, true
	}
	if !changed {
		return c.tokens, false, nil
	}
	return append(out, c.tokens[next:]...), true, nil
}
