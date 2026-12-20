package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Speed mode (-speed): Question 5 (§13 item 0.5). What are the heat-soaked
// prefill and generation speeds for each --spec-type, with the phase
// grammar and the reasoning budget active?
//
// For each mode in -modes, llama-server is restarted with that mode. The
// first mode starts after -warmup of continuous generation (at least 5
// minutes: the CPU drops from about 3.6 to 2.1-2.4 GHz within 30 s), each
// later one after -rewarm. Then each speedTask runs once as a fresh
// one-turn conversation under an edit-action grammar (ACT: MaxThinkTokens
// 250 for thinking models). A sampler logs CPU clock and package
// temperature every second to <stem>.heat.jsonl. See spike/q5_speed.md.

// SpecMode is one llama-server speculative setting.
type SpecMode struct {
	Name string
	Args []string
}

var specModes = map[string]SpecMode{
	"none":         {"none", []string{"--spec-type", "none"}},
	"ngram-cache":  {"ngram-cache", []string{"--spec-type", "ngram-cache"}},
	"ngram-simple": {"ngram-simple", []string{"--spec-type", "ngram-simple"}},
	"ngram-mod":    {"ngram-mod", []string{"--spec-type", "ngram-mod"}},
	// LTRL-70's comment: short drafts suit sparse MoE models better.
	"ngram-mod-short": {"ngram-mod-short", []string{"--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "8", "--spec-ngram-mod-n-max", "16"}},
}

// editGBNF is an edit action (§6.1 replace_text), long enough for real
// code. The JSON strings are unbounded; n_predict bounds the turn.
const editGBNF = `
action ::= "{" ws "\"action\"" ws ":" ws "\"edit\"" ws "," ws "\"path\"" ws ":" ws string ws "," ws "\"old_block\"" ws ":" ws string ws "," ws "\"new_block\"" ws ":" ws string ws "}"
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bnfrt] | "u" [0-9a-fA-F]{4})
ws ::= [ \t\n]{0,2}
`

func editGrammar(p Profile) string {
	if p.Thinking {
		return "root ::= " + p.header() + " ws action\n" + p.HeaderRules + editGBNF
	}
	return "root ::= ws action\n" + editGBNF
}

const speedSystemText = `You are a coding agent. Answer with exactly one JSON edit action and nothing else: ` +
	`{"action": "edit", "path": "<file>", "old_block": "<text that occurs exactly once in the file>", ` +
	`"new_block": "<its replacement>"}. To create a new file, use an empty old_block.`

// speedTask is one edit request on a repository file.
type speedTask struct {
	Name, Path, Ask string
}

// speedTasks run in this order in every mode: one that copies existing
// code (the case n-gram drafting is for), one that adds a method next to
// existing code, and one that writes new code.
var speedTasks = []speedTask{
	{"rename", "internal/store/sqlite.go",
		"In the function pool, rename the parameter params to query and cacheKiB to cacheKB, everywhere in that function. old_block is the whole function pool, new_block the whole renamed function."},
	{"add-method", "internal/store/sqlite.go",
		"Add a method (s *Store) Ping(ctx context.Context) error that pings both the reader and the writer pools and joins their errors with errors.Join. Insert it right after the Close method: old_block is the whole Close method, new_block is Close followed by Ping, with a doc comment."},
	{"new-test", "internal/tuner/fit.go",
		"Write a new file internal/tuner/pad_test.go with a table-driven test TestPad256 for pad256, covering 0, 1, 255, 256, 257 and 1<<20. Use path internal/tuner/pad_test.go and an empty old_block."},
}

func (t speedTask) prompt() (string, error) {
	b, err := os.ReadFile(t.Path)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("File %s:\n\n```go\n%s```\n\n%s", t.Path, b, t.Ask), nil
}

// HeatSample is one line of the .heat.jsonl log.
type HeatSample struct {
	T      float64 `json:"t"`
	Phase  string  `json:"phase"`
	MHz    float64 `json:"mhz"` // mean over all CPUs
	TempC  int     `json:"temp_c"`
	Avail  int     `json:"mem_available_mib"`
	Swappd int     `json:"swap_used_mib"`
}

func cpuMHz() float64 {
	f, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return 0
	}
	defer f.Close()
	var sum float64
	n := 0
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if v, ok := strings.CutPrefix(sc.Text(), "cpu MHz"); ok {
			v = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(v), ":"))
			if x, err := strconv.ParseFloat(v, 64); err == nil {
				sum += x
				n++
			}
		}
	}
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}

type heatLog struct {
	start time.Time
	log   io.Writer
	mu    sync.Mutex
	phase string
	cur   []HeatSample // samples of the current phase
}

func (h *heatLog) setPhase(p string) []HeatSample {
	h.mu.Lock()
	defer h.mu.Unlock()
	prev := h.cur
	h.phase, h.cur = p, nil
	return prev
}

func (h *heatLog) run(ctx context.Context) {
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		host, _ := readHost("/")
		mi := meminfo()
		s := HeatSample{T: time.Since(h.start).Seconds(), MHz: cpuMHz(), TempC: host.PkgTempC,
			Avail: host.MemAvailableMiB, Swappd: mi["SwapTotal"] - mi["SwapFree"]}
		h.mu.Lock()
		s.Phase = h.phase
		h.cur = append(h.cur, s)
		h.mu.Unlock()
		if line, err := MarshalLine(s); err == nil {
			_, _ = h.log.Write(line)
		}
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}

func meanHeat(ss []HeatSample) (mhz float64, temp float64) {
	if len(ss) == 0 {
		return 0, 0
	}
	for _, s := range ss {
		mhz += s.MHz
		temp += float64(s.TempC)
	}
	return mhz / float64(len(ss)), temp / float64(len(ss))
}

// SpeedResult is one line of the .speed.jsonl log.
type SpeedResult struct {
	Mode          string  `json:"mode"`
	Task          string  `json:"task"`
	PromptN       int     `json:"prompt_n"`
	PromptTPS     float64 `json:"prompt_tps"`
	PredictedN    int     `json:"predicted_n"`
	PredictedTPS  float64 `json:"predicted_tps"`
	DraftN        int     `json:"draft_n"`
	DraftAccepted int     `json:"draft_n_accepted"`
	StopType      string  `json:"stop_type"`
	WallS         float64 `json:"wall_s"`
	MHz           float64 `json:"mhz"`
	TempC         float64 `json:"temp_c"`
	GrammarOK     bool    `json:"grammar_ok"`      // the action parses as the edit object
	OldFound      bool    `json:"old_block_found"` // old_block occurs exactly once (or is empty)
	Forced        bool    `json:"forced"`          // the budget ran out and forced the answer header
	Error         string  `json:"error,omitempty"` // request or server failure
	Text          string  `json:"text"`
}

type speedRun struct {
	client  *Client
	profile Profile
	opts    ServerOptions
	stem    string
	modes   []SpecMode
	warmup  time.Duration
	rewarm  time.Duration
	think   int
	action  int
	log     io.Writer
	chunkLg io.Writer
}

// warm keeps the model generating free text until d has passed.
func (r *speedRun) warm(ctx context.Context, d time.Duration) error {
	end := time.Now().Add(d)
	n := 0
	for time.Now().Before(end) {
		s, err := NewSession(ctx, r.client, r.profile, nil)
		if err != nil {
			return err
		}
		s.Free, s.NPredict = true, 128
		if err := s.OpenConversation(ctx); err != nil {
			return err
		}
		if err := s.AddUser(ctx, "Explain, step by step and at length, how a Go map grows when it fills up."); err != nil {
			return err
		}
		n++
		if _, err := s.Generate(ctx, -n, 0, 0); err != nil {
			return fmt.Errorf("warm-up: %w", err)
		}
	}
	return nil
}

func (r *speedRun) run(ctx context.Context) error {
	heatFile, err := os.Create(r.stem + ".heat.jsonl")
	if err != nil {
		return err
	}
	defer heatFile.Close()
	heat := &heatLog{start: time.Now(), log: heatFile, phase: "start"}
	hctx, stopHeat := context.WithCancel(ctx)
	defer stopHeat()
	go heat.run(hctx)

	var results []SpeedResult
	for i, mode := range r.modes {
		o := r.opts
		o.Spec = mode.Args
		srv, err := NewServer(r.profile.File, fmt.Sprintf("%s.%s.server.log", r.stem, mode.Name), o)
		if err != nil {
			return err
		}
		r.client.URL = srv.URL
		heat.setPhase(mode.Name + "/load")
		fmt.Printf("%s: loading ...\n", mode.Name)
		if _, err := srv.Start(ctx, r.client, 10*time.Minute); err != nil {
			srv.Stop()
			fmt.Printf("%s: did not start: %v\n", mode.Name, err)
			results = append(results, SpeedResult{Mode: mode.Name, Error: "start: " + err.Error()})
			continue
		}
		d := r.rewarm
		if i == 0 {
			d = r.warmup
		}
		heat.setPhase(mode.Name + "/warm")
		if err := r.warm(ctx, d); err != nil {
			fmt.Printf("%s: %v\n", mode.Name, err)
		}
		mhz, temp := meanHeat(heat.setPhase(mode.Name + "/" + speedTasks[0].Name))
		fmt.Printf("%s: warmed %.0f s, mean %.0f MHz %.0f C\n", mode.Name, d.Seconds(), mhz, temp)
		for k, task := range speedTasks {
			res := r.one(ctx, mode, task)
			next := mode.Name + "/between"
			if k+1 < len(speedTasks) {
				next = mode.Name + "/" + speedTasks[k+1].Name
			}
			res.MHz, res.TempC = meanHeat(heat.setPhase(next))
			results = append(results, res)
			if line, err := MarshalLine(res); err == nil {
				if _, err := r.log.Write(line); err != nil {
					srv.Stop()
					return err
				}
			}
			fmt.Printf("%-16s %-10s prompt %4d at %5.1f tok/s | gen %4d at %5.2f tok/s | draft %4d/%-4d | stop %-5s grammar %-5v old %-5v forced %-5v | %4.0f MHz %2.0f C %s\n",
				res.Mode, res.Task, res.PromptN, res.PromptTPS, res.PredictedN, res.PredictedTPS,
				res.DraftAccepted, res.DraftN, res.StopType, res.GrammarOK, res.OldFound, res.Forced,
				res.MHz, res.TempC, res.Error)
		}
		srv.Stop()
		if ctx.Err() != nil {
			return ctx.Err()
		}
	}
	printSpeedSummary(results)
	return nil
}

func (r *speedRun) one(ctx context.Context, mode SpecMode, task speedTask) SpeedResult {
	res := SpeedResult{Mode: mode.Name, Task: task.Name}
	text, err := task.prompt()
	if err != nil {
		res.Error = err.Error()
		return res
	}
	s, err := NewSession(ctx, r.client, r.profile, r.chunkLg)
	if err != nil {
		res.Error = err.Error()
		return res
	}
	s.System = speedSystemText
	s.Edit = func(body map[string]any) {
		body["grammar"] = editGrammar(r.profile)
		body["seed"] = 42
	}
	if err := s.OpenConversation(ctx); err != nil {
		res.Error = err.Error()
		return res
	}
	if err := s.AddUser(ctx, text); err != nil {
		res.Error = err.Error()
		return res
	}
	t, err := s.Generate(ctx, 1, r.think, r.action)
	if err != nil {
		res.Error = err.Error()
		return res
	}
	res.PromptN, res.PromptTPS = t.PromptN, t.PromptPerSecond
	res.PredictedN, res.PredictedTPS = t.PredictedN, t.PredictedPerSecond
	res.DraftN, res.DraftAccepted = t.DraftN, t.DraftAccepted
	res.StopType, res.WallS, res.Text = t.StopType, t.WallS, t.Text
	res.GrammarOK, res.OldFound = checkEdit(r.profile, task, t.Text)
	res.Forced = strings.Contains(t.Text, budgetMessage)
	return res
}

// checkEdit parses the action after any thinking and header, and checks
// that old_block occurs exactly once in the file (or is empty for a new
// file). Thinking text can quote code, so for a thinking profile the
// action starts after the last answer header.
func checkEdit(p Profile, task speedTask, text string) (grammarOK, oldFound bool) {
	if p.Thinking {
		at := -1
		for _, h := range p.triggers() {
			if j := strings.LastIndex(text, h); j >= 0 && j+len(h) > at {
				at = j + len(h)
			}
		}
		if at < 0 {
			return false, false
		}
		text = text[at:]
	}
	i := strings.Index(text, "{")
	if i < 0 {
		return false, false
	}
	var a struct {
		Action   string  `json:"action"`
		Path     string  `json:"path"`
		OldBlock *string `json:"old_block"`
		NewBlock *string `json:"new_block"`
	}
	if err := json.NewDecoder(strings.NewReader(text[i:])).Decode(&a); err != nil ||
		a.Action != "edit" || a.OldBlock == nil || a.NewBlock == nil {
		return false, false
	}
	if *a.OldBlock == "" {
		return true, true
	}
	b, err := os.ReadFile(task.Path)
	if err != nil {
		return true, false
	}
	return true, strings.Count(string(b), *a.OldBlock) == 1
}

func printSpeedSummary(results []SpeedResult) {
	type agg struct {
		promptN, predN, draftN, draftAcc int
		promptMS, predMS                 float64
		ok, n                            int
	}
	byMode := map[string]*agg{}
	var order []string
	for _, r := range results {
		a := byMode[r.Mode]
		if a == nil {
			a = &agg{}
			byMode[r.Mode] = a
			order = append(order, r.Mode)
		}
		if r.Error != "" {
			continue
		}
		a.n++
		a.promptN += r.PromptN
		a.predN += r.PredictedN
		if r.PromptTPS > 0 {
			a.promptMS += float64(r.PromptN) / r.PromptTPS
		}
		if r.PredictedTPS > 0 {
			a.predMS += float64(r.PredictedN) / r.PredictedTPS
		}
		a.draftN += r.DraftN
		a.draftAcc += r.DraftAccepted
		if r.GrammarOK {
			a.ok++
		}
	}
	fmt.Printf("\n%-16s %5s %12s %12s %14s %8s\n", "mode", "tasks", "prompt tok/s", "gen tok/s", "draft acc/n", "grammar")
	for _, m := range order {
		a := byMode[m]
		pt, gt := 0.0, 0.0
		if a.promptMS > 0 {
			pt = float64(a.promptN) / a.promptMS
		}
		if a.predMS > 0 {
			gt = float64(a.predN) / a.predMS
		}
		fmt.Printf("%-16s %5d %12.2f %12.2f %7d/%-6d %5d/%d\n", m, a.n, pt, gt, a.draftAcc, a.draftN, a.ok, a.n)
	}
}

// rescoreSpeed re-runs checkEdit on a .speed.jsonl log's texts (in the
// repository directory, where the tasks' files are) and prints the summary.
func rescoreSpeed(p Profile, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	tasks := map[string]speedTask{}
	for _, t := range speedTasks {
		tasks[t.Name] = t
	}
	var results []SpeedResult
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 16<<20)
	for sc.Scan() {
		var r SpeedResult
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return err
		}
		if t, ok := tasks[r.Task]; ok && r.Error == "" {
			r.GrammarOK, r.OldFound = checkEdit(p, t, r.Text)
		}
		fmt.Printf("%-16s %-10s gen %4d at %5.2f tok/s | draft %4d/%-4d | grammar %-5v old %-5v forced %v\n",
			r.Mode, r.Task, r.PredictedN, r.PredictedTPS, r.DraftAccepted, r.DraftN, r.GrammarOK, r.OldFound, r.Forced)
		results = append(results, r)
	}
	if err := sc.Err(); err != nil {
		return err
	}
	printSpeedSummary(results)
	return nil
}

// specModesFrom parses -modes.
func specModesFrom(list string) ([]SpecMode, error) {
	var out []SpecMode
	for _, name := range strings.Split(list, ",") {
		m, ok := specModes[strings.TrimSpace(name)]
		if !ok {
			return nil, fmt.Errorf("-modes: unknown mode %q", name)
		}
		out = append(out, m)
	}
	return out, nil
}
