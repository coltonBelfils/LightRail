package tuner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"syscall"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
	"github.com/coltonBelfils/lightrail/internal/sandbox"
)

// Template is a model's chat format, as the trusted text around each
// message.
type Template struct {
	Open      func(system string) string // the start of the conversation, system message included
	UserStart string
	UserEnd   string // through the start of the assistant's turn
}

// ChatML is Qwen3-Coder's format.
var ChatML = Template{
	Open:      func(system string) string { return "<|im_start|>system\n" + system + "<|im_end|>\n" },
	UserStart: "<|im_start|>user\n",
	UserEnd:   "<|im_end|>\n<|im_start|>assistant\n",
}

// HarmonyChat is gpt-oss's format, at low reasoning effort (Question 3b).
var HarmonyChat = Template{
	Open: func(system string) string {
		return "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: low\n\n" +
			"# Valid channels: analysis, final. Channel must be included for every message.<|end|>" +
			"<|start|>developer<|message|># Instructions\n\n" + system + "<|end|>"
	},
	UserStart: "<|start|>user<|message|>",
	UserEnd:   "<|end|><|start|>assistant",
}

const editSystem = `You are a coding agent. Answer with exactly one JSON action: ` +
	`{"tool": "edit", "args": {...}}. To change existing code use {"op": "replace_text", "path", "old_block", "new_block"}, ` +
	`where old_block occurs exactly once in the file. To add a file use {"op": "create", "path", "content"}.`

// editFixture is one task's file and request. All of it is LightRail's own
// constant text, so it is tokenized as trusted text.
type editFixture struct {
	path, file, ask string
	check           func(args map[string]any) error
}

const renameFile = `package store

import (
	"database/sql"
	"net/url"
	"strconv"
)

// pool opens a database/sql pool over one SQLite file with the given
// connection parameters, page cache size and number of connections.
func pool(path string, params url.Values, cacheKiB, size int) *sql.DB {
	q := url.Values{}
	for k, vs := range params {
		for _, v := range vs {
			q.Add(k, v)
		}
	}
	q.Set("_cache_size", "-"+strconv.Itoa(cacheKiB))
	q.Set("_busy_timeout", "5000")
	q.Set("_journal_mode", "WAL")
	q.Set("_synchronous", "FULL")
	q.Set("_foreign_keys", "on")
	dsn := "file:" + path + "?" + q.Encode()
	db, err := sql.Open("sqlite3", dsn)
	if err != nil {
		panic(err) // sql.Open fails only for an unknown driver
	}
	db.SetMaxOpenConns(size)
	db.SetMaxIdleConns(size)
	db.SetConnMaxLifetime(0)
	if params.Get("mode") == "ro" && cacheKiB > 4096 {
		db.SetMaxOpenConns(1)
	}
	return db
}
`

const newTestFile = `package tuner

// pad256 rounds n up to a multiple of 256, as llama.cpp pads the KV cache.
func pad256(n uint64) uint64 { return (n + 255) / 256 * 256 }

// cacheBytes is the size of one cached value as a fraction, from ggml's
// block sizes: q8_0 stores 32 values in 34 bytes, q4_0 32 in 18.
func cacheBytes(typ string) (num, den uint64, ok bool) {
	switch typ {
	case "", "q8_0":
		return 34, 32, true
	case "f16":
		return 2, 1, true
	case "q4_0":
		return 18, 32, true
	}
	return 0, 0, false
}
`

var editFixtures = map[string]editFixture{
	"rename": {
		path: "internal/store/sqlite.go", file: renameFile,
		ask: "In the function pool, rename the parameter params to query and cacheKiB to cacheKB, everywhere in that function. " +
			"old_block is the whole function pool, new_block the whole renamed function.",
		check: func(a map[string]any) error {
			if a["op"] != "replace_text" {
				return fmt.Errorf("op %v, want replace_text", a["op"])
			}
			old, _ := a["old_block"].(string)
			if old == "" || strings.Count(renameFile, old) != 1 {
				return errors.New("old_block does not occur exactly once")
			}
			nb, _ := a["new_block"].(string)
			if !strings.Contains(nb, "cacheKB") || strings.Contains(nb, "cacheKiB") {
				return errors.New("new_block is not renamed")
			}
			return nil
		},
	},
	"new-test": {
		path: "internal/tuner/fit.go", file: newTestFile,
		ask: "Write a new file internal/tuner/pad_test.go with a table-driven test TestPad256 for pad256, covering 0, 1, 255, 256, 257 and 1<<20.",
		check: func(a map[string]any) error {
			if a["op"] != "create" {
				return fmt.Errorf("op %v, want create", a["op"])
			}
			p, _ := a["path"].(string)
			c, _ := a["content"].(string)
			if !strings.HasSuffix(p, "_test.go") || !strings.Contains(c, "func TestPad256") {
				return errors.New("not the requested test file")
			}
			return nil
		},
	},
}

var _ Runner = (*ServerRunner)(nil)

// ServerRunner is the real Runner: llama-server in llama/ (or the caller's
// cgroup when Cgroup is nil), edit turns through RunTurn with the ACT
// grammar and the think-cap fields.
type ServerRunner struct {
	Cgroup      *sandbox.Cgroup
	Think       llama.ThinkProfile
	Template    Template
	ThinkTokens int // default 250, ACT's MaxThinkTokens
	// ActionTokens is at most 1,024 (§4.3 item 2).
	ActionTokens int
	Sampling     map[string]any
	Log          io.Writer // llama-server's output
	LoadTimeout  time.Duration

	cmd    *exec.Cmd
	exited chan error
	client *llama.Client
	filler map[int][]int
	seq    int
}

func (r *ServerRunner) Start(ctx context.Context, cfg llama.ServerConfig) error {
	_ = r.Stop()
	args, err := cfg.Args()
	if err != nil {
		return err
	}
	cmd := exec.Command(cfg.Bin, args...)
	if r.Log != nil {
		cmd.Stdout, cmd.Stderr = r.Log, r.Log
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	if r.Cgroup != nil {
		err = r.Cgroup.Start(cmd)
	} else {
		err = cmd.Start()
	}
	if err != nil {
		return err
	}
	r.cmd, r.exited = cmd, make(chan error, 1)
	go func() { r.exited <- cmd.Wait() }()
	r.client, r.filler = llama.NewClient(cfg.URL(), nil), map[int][]int{}
	timeout := r.LoadTimeout
	if timeout <= 0 {
		timeout = 10 * time.Minute
	}
	deadline := time.Now().Add(timeout)
	for {
		select {
		case err := <-r.exited:
			r.exited <- err
			return fmt.Errorf("llama-server exited while loading: %v", err)
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(250 * time.Millisecond):
		}
		hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		err := r.client.Health(hctx)
		cancel()
		if err == nil {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("not healthy after %s: %v", timeout, err)
		}
	}
}

func (r *ServerRunner) Stop() error {
	if r.cmd == nil {
		return nil
	}
	_ = r.cmd.Process.Signal(syscall.SIGTERM)
	select {
	case <-r.exited:
	case <-time.After(30 * time.Second):
		_ = r.cmd.Process.Kill()
		<-r.exited
	}
	r.cmd = nil
	return nil
}

func (r *ServerRunner) tokens(ctx context.Context, parts ...string) ([]int, error) {
	var out []int
	for _, p := range parts {
		t, err := r.client.TokenizeTrusted(ctx, p)
		if err != nil {
			return nil, err
		}
		out = append(out, t...)
	}
	return out, nil
}

// Warm keeps the model generating free text for d.
func (r *ServerRunner) Warm(ctx context.Context, d time.Duration) error {
	prompt, err := r.tokens(ctx, r.Template.Open("You are a helpful assistant."), r.Template.UserStart,
		"Explain, step by step and at length, how a Go map grows when it fills up.", r.Template.UserEnd)
	if err != nil {
		return err
	}
	end := time.Now().Add(d)
	for time.Now().Before(end) {
		if _, err := r.client.Complete(ctx, llama.Request{Prompt: prompt, NPredict: 128}, nil); err != nil {
			return err
		}
	}
	return nil
}

// Edit runs one edit turn. The context holds depth tokens before the
// request: the system message, then code-like filler that stays cached
// between turns, then the file and the request, which a numbered line
// keeps from being cached, so each turn prefills them.
func (r *ServerRunner) Edit(ctx context.Context, task EditTask, depth int) (Sample, error) {
	fx, ok := editFixtures[task.Name]
	if !ok {
		return Sample{}, fmt.Errorf("no fixture for task %q", task.Name)
	}
	head, err := r.tokens(ctx, r.Template.Open(editSystem), r.Template.UserStart, "Other files of the repository, for reference:\n\n")
	if err != nil {
		return Sample{}, err
	}
	r.seq++
	body, err := r.tokens(ctx, fmt.Sprintf("\nRequest %d. File %s:\n\n```go\n%s```\n\n%s", r.seq, fx.path, fx.file, fx.ask), r.Template.UserEnd)
	if err != nil {
		return Sample{}, err
	}
	n := max(0, depth-len(head)-len(body))
	fill, ok := r.filler[n]
	if !ok {
		if fill, err = fillTokens(ctx, r.client, n); err != nil {
			return Sample{}, err
		}
		r.filler[n] = fill
	}
	prompt := append(append(append([]int{}, head...), fill...), body...)
	think := r.ThinkTokens
	if think == 0 {
		think = 250
	}
	action := r.ActionTokens
	if action <= 0 || action > 1024 {
		action = 1024
	}
	tr, err := r.Think.RunTurn(ctx, r.client, prompt, llama.TurnSpec{Phase: llama.PhaseAct, Think: think, Action: action, Sampling: r.Sampling}, nil)
	if err != nil {
		return Sample{}, err
	}
	s := Sample{}
	var genN int
	var genMS float64
	for i, q := range tr.Requests {
		if i == 0 {
			s.PromptN, s.PromptTPS = q.Timings.PromptN, q.Timings.PromptPerSecond
		}
		genN += q.Timings.PredictedN
		genMS += q.Timings.PredictedMS
		s.DraftN += q.Timings.DraftN
		s.DraftAccepted += q.Timings.DraftAccepted
	}
	if genMS > 0 {
		s.GenN, s.GenTPS = genN, float64(genN)/(genMS/1000)
	}
	s.OK, s.Why = true, ""
	if err := checkEdit(tr, fx); err != nil {
		s.OK, s.Why = false, err.Error()
	}
	return s, nil
}

func checkEdit(tr llama.TurnResult, fx editFixture) error {
	raw, err := tr.Action()
	if err != nil {
		return err
	}
	var a struct {
		Tool string         `json:"tool"`
		Args map[string]any `json:"args"`
	}
	if err := json.Unmarshal(raw, &a); err != nil {
		return fmt.Errorf("action: %w", err)
	}
	if a.Tool != "edit" {
		return fmt.Errorf("tool %q, want edit", a.Tool)
	}
	return fx.check(a.Args)
}
