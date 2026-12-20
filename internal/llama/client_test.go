package llama

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
)

// fixture is one turn captured in Layer 0 (spike/q3_tokens.md,
// spike/q3_thinkcap.md), copied from spike/harness/testdata.
type fixture struct {
	eog       []int
	expect    []int // the collector's tokens after repair; nil if aborted
	stopType  string
	aborted   bool
	gaps      []Gap // in the spike's terms: At counts repaired IDs
	chunks    []json.RawMessage
	tokenized map[string][]int
}

var (
	gptOSSEOG = []int{200002, 200012}
	qwenEOG   = []int{151645}
)

func loadFixture(t *testing.T, name string) fixture {
	t.Helper()
	f, err := os.Open("testdata/" + name + ".chunks.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	fx := fixture{tokenized: map[string][]int{}}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 4<<20)
	for sc.Scan() {
		var line struct {
			EOG     []int           `json:"eog"`
			Expect  json.RawMessage `json:"expect"`
			Gaps    []Gap           `json:"gaps"`
			Profile string          `json:"profile"`
			Chunk   json.RawMessage `json:"chunk"`
			Tok     *struct {
				Text string `json:"text"`
				IDs  []int  `json:"ids"`
			} `json:"tokenize"`
		}
		if err := json.Unmarshal(sc.Bytes(), &line); err != nil {
			t.Fatal(err)
		}
		switch {
		case line.EOG != nil:
			fx.eog = line.EOG
		case line.Profile != "":
			// Question 3b's head: what the probe saw.
			var e struct {
				Aborted  bool   `json:"aborted"`
				StopType string `json:"stop_type"`
				Tokens   []int  `json:"tokens"`
			}
			if err := json.Unmarshal(line.Expect, &e); err != nil {
				t.Fatal(err)
			}
			fx.aborted, fx.stopType, fx.expect = e.Aborted, e.StopType, e.Tokens
			if line.Profile != "glm" {
				fx.eog = gptOSSEOG
			}
		case line.Expect != nil:
			if err := json.Unmarshal(line.Expect, &fx.expect); err != nil {
				t.Fatal(err)
			}
			fx.gaps, fx.stopType = line.Gaps, "eos"
		case line.Chunk != nil:
			fx.chunks = append(fx.chunks, line.Chunk)
		case line.Tok != nil:
			fx.tokenized[line.Tok.Text] = line.Tok.IDs
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return fx
}

// fakeServer is llama-server for one /completion: it replays chunks as
// server-sent events and records the request body.
type fakeServer struct {
	*httptest.Server
	chunks    []json.RawMessage
	tokenized map[string][]int
	body      map[string]any
	tokenize  []map[string]any
	closed    chan struct{} // closed when the client hangs up mid-stream
	hold      bool          // after the chunks, wait for the client to hang up
}

func newFakeServer(t *testing.T, chunks []json.RawMessage) *fakeServer {
	fs := &fakeServer{chunks: chunks, closed: make(chan struct{}), tokenized: map[string][]int{}}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /completion", func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&fs.body); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		for _, ch := range fs.chunks {
			if _, err := fmt.Fprintf(w, "data: %s\n\n", ch); err != nil {
				break
			}
			fl.Flush()
		}
		if fs.hold {
			select {
			case <-r.Context().Done():
				close(fs.closed)
			case <-time.After(5 * time.Second):
			}
		}
	})
	mux.HandleFunc("POST /tokenize", func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		json.NewDecoder(r.Body).Decode(&b)
		fs.tokenize = append(fs.tokenize, b)
		ids, ok := fs.tokenized[b["content"].(string)]
		if !ok {
			ids = []int{len(b["content"].(string))}
		}
		json.NewEncoder(w).Encode(map[string]any{"tokens": ids})
	})
	fs.Server = httptest.NewServer(mux)
	t.Cleanup(fs.Close)
	return fs
}

func TestCompleteReplaysCapturedTurns(t *testing.T) {
	for _, name := range []string{
		"gpt-oss-forced-budget", "gpt-oss-constrain-missed", "gpt-oss-constrain-caught",
		"gpt-oss-skip-analysis-caught", "gpt-oss-skip-analysis-unarmed",
	} {
		t.Run(name, func(t *testing.T) {
			fx := loadFixture(t, name)
			fs := newFakeServer(t, fx.chunks)
			c := NewClient(fs.URL, fx.eog)
			var progress, deltas int
			res, err := c.Complete(context.Background(), Request{Prompt: []int{1, 2, 3}, NPredict: 512}, func(d Delta) error {
				if d.Progress != nil {
					progress++
					if len(d.Tokens) > 0 {
						t.Errorf("progress delta carries tokens %v", d.Tokens)
					}
				} else {
					deltas++
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(res.Tokens, fx.expect) {
				t.Errorf("tokens\n got %v\nwant %v", res.Tokens, fx.expect)
			}
			if !res.EOGStripped || res.StopType != fx.stopType {
				t.Errorf("EOGStripped %v, stop %q; want true, %q", res.EOGStripped, res.StopType, fx.stopType)
			}
			if len(res.Gaps) != 0 {
				t.Errorf("gaps %v in a turn without any", res.Gaps)
			}
			if progress == 0 || deltas == 0 {
				t.Errorf("%d progress and %d generated deltas", progress, deltas)
			}
			if res.Timings.PromptN == 0 || res.Timings.PredictedN != len(fx.expect)+1 {
				t.Errorf("timings %+v, want predicted_n %d", res.Timings, len(fx.expect)+1)
			}
			for _, id := range res.Tokens {
				if c.EOG[id] {
					t.Errorf("EOG %d inside the tokens", id)
				}
			}
		})
	}
}

// Without repair (LTRL-76) the client keeps the IDs that arrived and marks
// where the stream skipped some; the fixtures say where Layer 0 found them.
func TestCompleteFindsCapturedGaps(t *testing.T) {
	for _, name := range []string{"qwen3-coder-emoji", "gpt-oss-unicode"} {
		t.Run(name, func(t *testing.T) {
			fx := loadFixture(t, name)
			fs := newFakeServer(t, fx.chunks)
			res, err := NewClient(fs.URL, fx.eog).Complete(context.Background(), Request{Prompt: []int{1}, NPredict: 512}, nil)
			if err != nil {
				t.Fatal(err)
			}
			// Take the repaired IDs out of the expected array, and count
			// each gap's position in IDs that arrived.
			var arrived []int
			var want []Gap
			next, missing := 0, 0
			for _, g := range fx.gaps {
				arrived = append(arrived, fx.expect[next:g.At]...)
				want = append(want, Gap{At: g.At - missing, Size: g.Size})
				next, missing = g.At+g.Size, missing+g.Size
			}
			arrived = append(arrived, fx.expect[next:]...)
			if !slices.Equal(res.Tokens, arrived) {
				t.Errorf("tokens\n got %v\nwant %v", res.Tokens, arrived)
			}
			got := slices.Clone(res.Gaps)
			for i := range got {
				if got[i].Text == "" {
					t.Errorf("gap %d has no text", i)
				}
				got[i].Text = ""
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("gaps\n got %v\nwant %v", got, want)
			}
			if !res.Open() || !res.EOGStripped {
				t.Errorf("Open %v, EOGStripped %v", res.Open(), res.EOGStripped)
			}
		})
	}
}

// GLM's guard abandoned this request after 16 tokens, so the capture has no
// stop chunk.
func TestCompleteAbortFromDelta(t *testing.T) {
	fx := loadFixture(t, "glm-unarmed-guarded")
	fs := newFakeServer(t, fx.chunks)
	fs.hold = true
	stop := errors.New("guard")
	var got []int
	_, err := NewClient(fs.URL, nil).Complete(context.Background(), Request{Prompt: []int{1}, NPredict: 64}, func(d Delta) error {
		got = append(got, d.Tokens...)
		if len(got) == len(fx.expect) {
			return stop
		}
		return nil
	})
	if !errors.Is(err, stop) {
		t.Fatalf("err %v, want the delta's error", err)
	}
	if !slices.Equal(got, fx.expect) {
		t.Errorf("tokens\n got %v\nwant %v", got, fx.expect)
	}
	select {
	case <-fs.closed:
	case <-time.After(3 * time.Second):
		t.Error("the connection stayed open after the abort")
	}
}

func TestCompleteCancelClosesConnection(t *testing.T) {
	fx := loadFixture(t, "glm-unarmed-guarded")
	fs := newFakeServer(t, fx.chunks[:3])
	fs.hold = true
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(100 * time.Millisecond)
		cancel()
	}()
	_, err := NewClient(fs.URL, nil).Complete(ctx, Request{Prompt: []int{1}, NPredict: 64}, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err %v, want context.Canceled", err)
	}
	select {
	case <-fs.closed:
	case <-time.After(3 * time.Second):
		t.Error("the connection stayed open after cancel")
	}
}

func TestCompleteWithoutStopChunk(t *testing.T) {
	fx := loadFixture(t, "glm-unarmed-guarded")
	fs := newFakeServer(t, fx.chunks)
	_, err := NewClient(fs.URL, nil).Complete(context.Background(), Request{Prompt: []int{1}, NPredict: 64}, nil)
	if err == nil || !strings.Contains(err.Error(), "without a stop chunk") {
		t.Fatalf("err %v", err)
	}
}

func raw(s ...string) []json.RawMessage {
	out := make([]json.RawMessage, len(s))
	for i, x := range s {
		out[i] = json.RawMessage(x)
	}
	return out
}

// A progress chunk never adds its [0], wherever it comes.
func TestProgressZeroIsNotAToken(t *testing.T) {
	fs := newFakeServer(t, raw(
		`{"content":"","tokens":[0],"stop":false,"tokens_predicted":0,"prompt_progress":{"total":5,"cache":0,"processed":3,"time_ms":1}}`,
		`{"content":"","tokens":[0],"stop":false,"tokens_predicted":0,"prompt_progress":{"total":5,"cache":0,"processed":5,"time_ms":2}}`,
		`{"content":"!","tokens":[0],"stop":false,"tokens_predicted":1}`,
		`{"content":"a","tokens":[64],"stop":false,"tokens_predicted":2}`,
		`{"content":"","tokens":[],"stop":true,"stop_type":"limit","tokens_predicted":2,"timings":{"prompt_n":5,"predicted_n":2,"draft_n":4,"draft_n_accepted":3}}`,
	))
	var progress []Progress
	res, err := NewClient(fs.URL, qwenEOG).Complete(context.Background(), Request{Prompt: []int{1}, NPredict: 2}, func(d Delta) error {
		if d.Progress != nil {
			progress = append(progress, *d.Progress)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	// A generated 0 is real ("!" in Qwen's vocabulary) and is kept.
	if !slices.Equal(res.Tokens, []int{0, 64}) || res.Text != "!a" {
		t.Errorf("tokens %v text %q", res.Tokens, res.Text)
	}
	if len(progress) != 2 || progress[1].Processed != 5 {
		t.Errorf("progress %v", progress)
	}
	if res.EOGStripped || res.StopType != "limit" {
		t.Errorf("EOGStripped %v stop %q", res.EOGStripped, res.StopType)
	}
	if res.Timings.DraftN != 4 || res.Timings.DraftAccepted != 3 {
		t.Errorf("timings %+v", res.Timings)
	}
}

func TestRequestBody(t *testing.T) {
	fs := newFakeServer(t, raw(`{"content":"","tokens":[],"stop":true,"stop_type":"eos"}`))
	c := NewClient(fs.URL+"/", nil)
	_, err := c.Complete(context.Background(), Request{
		Prompt:   []int{7, 0, 9},
		NPredict: 300,
		Fields:   map[string]any{"grammar": "root ::= \"x\"", "preserved_tokens": []string{"<|constrain|>"}},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"prompt": []any{7.0, 0.0, 9.0}, "stream": true, "cache_prompt": true, "return_tokens": true,
		"return_progress": true, "n_predict": 300.0, "grammar": "root ::= \"x\"",
		"preserved_tokens": []any{"<|constrain|>"},
	}
	if !reflect.DeepEqual(fs.body, want) {
		t.Errorf("body\n got %v\nwant %v", fs.body, want)
	}

	for _, r := range []Request{
		{NPredict: 1},
		{Prompt: []int{1}},
		{Prompt: []int{1}, NPredict: 1, Fields: map[string]any{"prompt": "text"}},
		{Prompt: []int{1}, NPredict: 1, Fields: map[string]any{"stream": false}},
	} {
		if _, err := c.Complete(context.Background(), r, nil); err == nil {
			t.Errorf("%+v accepted", r)
		}
	}
}

func TestStreamErrors(t *testing.T) {
	fs := newFakeServer(t, raw(`{"error":{"code":500,"message":"failed to parse grammar"}}`))
	_, err := NewClient(fs.URL, nil).Complete(context.Background(), Request{Prompt: []int{1}, NPredict: 1}, nil)
	var se *ServerError
	if !errors.As(err, &se) || !strings.Contains(se.Body, "grammar") {
		t.Errorf("err %v", err)
	}

	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"bad"}}`, 400)
	}))
	defer bad.Close()
	_, err = NewClient(bad.URL, nil).Complete(context.Background(), Request{Prompt: []int{1}, NPredict: 1}, nil)
	var st *StatusError
	if !errors.As(err, &st) || st.Status != 400 || st.Path != "/completion" {
		t.Errorf("err %v", err)
	}
}

func TestHealth(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
		check  func(error) bool
	}{
		{200, `{"status":"ok"}`, func(err error) bool { return err == nil }},
		{503, `{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}`, func(err error) bool { return errors.Is(err, ErrLoading) }},
		{500, `{"error":{}}`, func(err error) bool { var s *StatusError; return errors.As(err, &s) && s.Status == 500 }},
		{200, `{"status":"no slot"}`, func(err error) bool { return err != nil && !errors.Is(err, ErrLoading) }},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet || r.URL.Path != "/health" {
				http.NotFound(w, r)
				return
			}
			w.WriteHeader(tc.status)
			w.Write([]byte(tc.body))
		}))
		if err := NewClient(srv.URL, nil).Health(context.Background()); !tc.check(err) {
			t.Errorf("HTTP %d %s: err %v", tc.status, tc.body, err)
		}
		srv.Close()
	}
	if err := NewClient("http://127.0.0.1:1", nil).Health(context.Background()); err == nil || errors.Is(err, ErrLoading) {
		t.Errorf("unreachable: err %v", err)
	}
}

func TestTokenizeCalls(t *testing.T) {
	fs := newFakeServer(t, nil)
	fs.tokenized["<|im_start|>"] = []int{151644}
	c := NewClient(fs.URL, nil)
	ids, err := c.TokenizeTrusted(context.Background(), "<|im_start|>")
	if err != nil || !slices.Equal(ids, []int{151644}) {
		t.Fatalf("trusted: %v %v", ids, err)
	}
	if _, err := c.tokenizeRawUntrusted(context.Background(), "x"); err != nil {
		t.Fatal(err)
	}
	if len(fs.tokenize) != 2 || fs.tokenize[0]["parse_special"] != true || fs.tokenize[1]["parse_special"] != false {
		t.Errorf("requests %v", fs.tokenize)
	}
	fs.tokenized[""] = nil
	if ids, err := c.TokenizeTrusted(context.Background(), ""); err != nil || ids == nil || len(ids) != 0 {
		t.Errorf("empty: %v %v", ids, err)
	}
}
