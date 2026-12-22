package tuner

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"unicode"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// fakeLlama is a llama-server with a word-level tokenizer, a prompt cache
// that keeps the longest common prefix, slot files and a scripted model.
type fakeLlama struct {
	mu       sync.Mutex
	ids      map[string]int
	texts    map[int]string
	specials []string        // longest first
	leaky    map[string]bool // special texts matched even with parse_special false
	cache    []int
	eog      string
	dir      string
	reply    func(prompt string, body map[string]any) string

	// A sliding-window model (swaUBatch > 0) goes back only to a context
	// checkpoint at or before the first new token. The pin takes them
	// -ub+4 and 4 tokens before each prompt's end and keeps maxCkpts.
	swaUBatch, maxCkpts int
	ckpts               []int

	breakCache   bool // every request evaluates its whole prompt
	breakRestore bool // a restore reports success but keeps nothing
}

var fakeSpecials = []string{"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|start|>", "<|end|>", "<|message|>",
	"<|channel|>", "<|constrain|>", "<|return|>", "<|call|>", "[gMASK]", "<sop>", "<|system|>", "<|user|>",
	"<|assistant|>", "<|observation|>", "<think>", "</think>", "§"}

func newFakeLlama(t *testing.T, eog string, reply func(string, map[string]any) string) (*fakeLlama, *llama.Client, *llama.Vocab) {
	f := &fakeLlama{ids: map[string]int{}, texts: map[int]string{}, leaky: map[string]bool{}, eog: eog, dir: t.TempDir(), reply: reply}
	v := &llama.Vocab{Texts: make([]string, 1000+len(fakeSpecials)), Types: make([]int32, 1000+len(fakeSpecials))}
	for i := range 1000 {
		v.Types[i] = llama.TokenNormal
	}
	for i, s := range fakeSpecials {
		id := 1000 + i
		f.ids[s], f.texts[id] = id, s
		v.Texts[id], v.Types[id] = s, llama.TokenControl
	}
	f.specials = slices.Clone(fakeSpecials)
	slices.SortFunc(f.specials, func(a, b string) int { return len(b) - len(a) })
	srv := httptest.NewServer(f)
	t.Cleanup(srv.Close)
	return f, llama.NewClient(srv.URL, nil), v
}

// word returns a normal token's ID, assigning one on first sight.
func (f *fakeLlama) word(s string) int {
	if id, ok := f.ids["w:"+s]; ok {
		return id
	}
	id := 2000 + len(f.ids)
	f.ids["w:"+s], f.texts[id] = id, s
	return id
}

func (f *fakeLlama) tokenize(text string, special bool) []int {
	var out []int
	for i := 0; i < len(text); {
		matched := false
		for _, s := range f.specials {
			if (special || f.leaky[s]) && strings.HasPrefix(text[i:], s) {
				out, i, matched = append(out, f.ids[s]), i+len(s), true
				break
			}
		}
		if matched {
			continue
		}
		j := i + 1
		if r := rune(text[i]); unicode.IsLetter(r) || unicode.IsDigit(r) {
			for j < len(text) && j-i < 6 && (unicode.IsLetter(rune(text[j])) || unicode.IsDigit(rune(text[j]))) {
				j++
			}
		}
		out, i = append(out, f.word(text[i:j])), j
	}
	return out
}

func (f *fakeLlama) detok(ids []int) string {
	var b strings.Builder
	for _, id := range ids {
		b.WriteString(f.texts[id])
	}
	return b.String()
}

func (f *fakeLlama) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	var body map[string]any
	_ = json.NewDecoder(r.Body).Decode(&body)
	switch {
	case r.URL.Path == "/health":
		fmt.Fprint(w, `{"status":"ok"}`)
	case r.URL.Path == "/tokenize":
		f.mu.Lock()
		ids := f.tokenize(body["content"].(string), body["parse_special"] == true)
		f.mu.Unlock()
		json.NewEncoder(w).Encode(map[string]any{"tokens": ids})
	case r.URL.Path == "/slots/0":
		f.slot(w, r.URL.Query().Get("action"), body["filename"].(string))
	case r.URL.Path == "/completion":
		f.complete(w, r, body)
	default:
		http.NotFound(w, r)
	}
}

func (f *fakeLlama) slot(w http.ResponseWriter, action, name string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	path := filepath.Join(f.dir, name)
	switch action {
	case "save":
		data, _ := json.Marshal(f.cache)
		buf := binary.LittleEndian.AppendUint32(nil, 0x67677371)
		buf = append(buf, data...)
		os.WriteFile(path, buf, 0o644)
		json.NewEncoder(w).Encode(map[string]any{"filename": name, "n_saved": len(f.cache), "n_written": len(buf)})
	case "restore":
		buf, err := os.ReadFile(path)
		if err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		var toks []int
		json.Unmarshal(buf[4:], &toks)
		f.cache = toks
		if f.breakRestore {
			f.cache = nil
		}
		json.NewEncoder(w).Encode(map[string]any{"filename": name, "n_restored": len(toks), "n_read": len(buf)})
	}
}

func (f *fakeLlama) complete(w http.ResponseWriter, r *http.Request, body map[string]any) {
	f.mu.Lock()
	var prompt []int
	for _, v := range body["prompt"].([]any) {
		prompt = append(prompt, int(v.(float64)))
	}
	n := 0
	if !f.breakCache {
		for n < len(f.cache) && n < len(prompt) && f.cache[n] == prompt[n] {
			n++
		}
	}
	if n == len(prompt) {
		n--
	}
	if f.swaUBatch > 0 {
		f.ckpts = slices.DeleteFunc(f.ckpts, func(c int) bool { return c > n })
		n = 0
		if len(f.ckpts) > 0 {
			n = slices.Max(f.ckpts)
		}
		for _, back := range []int{f.swaUBatch + 4, 4} {
			if at := len(prompt) - back; at > n {
				f.ckpts = append(f.ckpts, at)
			}
		}
		f.ckpts = f.ckpts[max(0, len(f.ckpts)-f.maxCkpts):]
	}
	promptN := len(prompt) - n
	gen := f.tokenize(f.reply(f.detok(prompt), body), true)
	stop := "eos"
	if np := int(body["n_predict"].(float64)); len(gen) >= np {
		gen, stop = gen[:np], "limit"
	} else if f.eog != "" {
		gen = append(gen, f.ids[f.eog])
	}
	f.cache = append(slices.Clone(prompt), gen[:len(gen)-1]...)
	texts := make([]string, len(gen))
	for i, id := range gen {
		if f.texts[id] != f.eog {
			texts[i] = f.texts[id]
		}
	}
	f.mu.Unlock()

	w.Header().Set("Content-Type", "text/event-stream")
	send := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	for i, id := range gen {
		if r.Context().Err() != nil {
			return
		}
		send(map[string]any{"content": texts[i], "tokens": []int{id}, "stop": false, "tokens_predicted": i + 1})
	}
	send(map[string]any{"content": "", "tokens": []int{}, "stop": true, "stop_type": stop, "tokens_predicted": len(gen),
		"timings": map[string]any{"prompt_n": promptN, "cache_n": n, "predicted_n": len(gen)}})
}

const fakeAction = `{"tool": "code_read", "args": {"path": "internal/store/sqlite.go", "lines": "1-40"}}`

func grammarReq(body map[string]any) (grammar, lazy bool) {
	_, grammar = body["grammar"]
	lazy, _ = body["grammar_lazy"].(bool)
	return grammar, lazy
}

func qwenReply(prompt string, body map[string]any) string {
	if g, _ := grammarReq(body); g {
		return fakeAction
	}
	return "Sure."
}

func harmonyReply(header string) func(string, map[string]any) string {
	return func(prompt string, body map[string]any) string {
		if _, lazy := grammarReq(body); lazy {
			return "<|channel|>analysis<|message|>I need to read it.<|end|>" + header + fakeAction
		}
		if g, _ := grammarReq(body); g {
			return fakeAction
		}
		return "<|channel|>analysis<|message|>ok"
	}
}

// glmReply never writes <think>: its template prefills it.
func glmReply(prompt string, body map[string]any) string {
	if g, _ := grammarReq(body); g {
		return fakeAction
	}
	if strings.HasSuffix(prompt, "<think>") {
		return "I should read the file first.</think>"
	}
	return "Let me look."
}

// thinkReply writes its own <think>.
func thinkReply(prompt string, body map[string]any) string {
	if _, lazy := grammarReq(body); lazy {
		return "<think>Read it.</think>" + fakeAction
	}
	if g, _ := grammarReq(body); g {
		return fakeAction
	}
	return "<think>Let me look"
}

func checker(c *llama.Client, v *llama.Vocab, f *fakeLlama, format Format, thinks bool) *Checker {
	return &Checker{Client: c, Vocab: v, Format: format, Thinks: thinks, SlotDir: f.dir, Turns: 4}
}

func TestCapabilitiesProfiles(t *testing.T) {
	for _, tc := range []struct {
		name   string
		format Format
		thinks bool
		eog    string
		reply  func(string, map[string]any) string
		want   llama.ThinkProfile
	}{
		{"qwen", ChatML, false, "<|im_end|>", qwenReply, llama.NonThinking},
		{"gpt-oss", HarmonyChat, true, "<|return|>", harmonyReply("<|start|>assistant<|channel|>final<|message|>"), llama.Harmony},
		{"gpt-oss-constrain-header", HarmonyChat, true, "<|return|>", harmonyReply("<|start|>assistant<|channel|>final <|constrain|>json<|message|>"), llama.Harmony},
		{"gpt-oss-recipient-header", HarmonyChat, true, "<|return|>", harmonyReply("<|start|>assistant<|channel|>commentary to=repo_browser.edit code<|message|>"), llama.Harmony},
		{"glm", GLMChat, true, "<|user|>", glmReply, llama.ThinkPrefilled},
		{"think", ChatML, true, "<|im_end|>", thinkReply, llama.ThinkTag},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, c, v := newFakeLlama(t, tc.eog, tc.reply)
			k := checker(c, v, f, tc.format, tc.thinks)
			k.Log = t.Logf
			caps, err := k.Check(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			if fmt.Sprint(caps.Think) != fmt.Sprint(tc.want) {
				t.Errorf("profile %+v, want %+v", caps.Think, tc.want)
			}
			if len(caps.Turns) != 4 {
				t.Errorf("%d turns", len(caps.Turns))
			}
			for i, pt := range caps.Turns {
				if pt.Tool != "code_read" || pt.Err != "" {
					t.Errorf("turn %d: %+v", i, pt)
				}
				if i > 0 && (pt.Appended < 0 || pt.PromptN > pt.Appended+1) {
					t.Errorf("turn %d: prompt_n %d, appended %d", i, pt.PromptN, pt.Appended)
				}
			}
			if r := caps.Restore; r.Restored != r.Zone1 || r.PromptN != r.PromptLen-r.Restored || r.SwaFull {
				t.Errorf("restore %+v", r)
			}
			fields, err := caps.Fields()
			if err != nil {
				t.Fatal(err)
			}
			if (fields.ThinkStartTag != nil) != tc.want.Thinking() || fields.ClientBudget != tc.want.ClientBudget {
				t.Errorf("fields %+v", fields)
			}
			if (fields.GrammarTriggersJSON != nil) != (len(tc.want.Triggers) > 0) {
				t.Errorf("triggers %v", fields.GrammarTriggersJSON)
			}
			if !strings.Contains(fields.PhaseCapsJSON, `"act":2048`) {
				t.Errorf("phase caps %s", fields.PhaseCapsJSON)
			}
		})
	}
}

func TestCapabilitiesHarmonyFields(t *testing.T) {
	caps := Capabilities{Think: llama.Harmony, PhaseCaps: DefaultPhaseCaps()}
	f, err := caps.Fields()
	if err != nil {
		t.Fatal(err)
	}
	if *f.ThinkStartTag != "<|channel|>analysis<|message|>" ||
		*f.ThinkEndTagsJSON != `["<|end|><|start|>assistant<|channel|>final<|message|>","<|constrain|>","<|channel|>commentary to"]` ||
		*f.GrammarTriggersJSON != `[{"type":1,"value":"<|channel|>final<|message|>"},{"type":1,"value":"<|constrain|>"},{"type":1,"value":"<|channel|>commentary to"}]` ||
		*f.PreservedTokensJSON != `["<|start|>","<|end|>","<|channel|>","<|message|>","<|constrain|>"]` {
		t.Errorf("%s %s %s %s", *f.ThinkStartTag, *f.ThinkEndTagsJSON, *f.GrammarTriggersJSON, *f.PreservedTokensJSON)
	}
	var pc map[string]any
	if err := json.Unmarshal([]byte(f.PhaseCapsJSON), &pc); err != nil || pc["max_act_turns"] != float64(10) {
		t.Errorf("phase caps %s (%v)", f.PhaseCapsJSON, err)
	}
}

func TestCapabilitiesRefuseCacheMiss(t *testing.T) {
	f, c, v := newFakeLlama(t, "<|im_end|>", qwenReply)
	f.breakCache = true
	_, err := checker(c, v, f, ChatML, false).Check(context.Background())
	if !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), "prompt-cache reuse: probe turn 2 evaluated prompt_n") {
		t.Fatalf("err %v", err)
	}
}

func TestCapabilitiesRefuseLeak(t *testing.T) {
	f, c, v := newFakeLlama(t, "<|im_end|>", qwenReply)
	f.leaky["§"] = true // one character: SafeTokenizer cannot cut it out
	_, err := checker(c, v, f, ChatML, false).Check(context.Background())
	if !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), "special-token leak") {
		t.Fatalf("err %v", err)
	}
}

// A Harmony answer header with no trigger leaves the grammar unarmed.
func TestCapabilitiesRefuseHeader(t *testing.T) {
	f, c, v := newFakeLlama(t, "<|return|>", harmonyReply("<|start|>assistant<|channel|>commentary<|message|>"))
	_, err := checker(c, v, f, HarmonyChat, true).Check(context.Background())
	if !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), "answer header: probe turn 1") {
		t.Fatalf("err %v", err)
	}
}

func TestCapabilitiesRefuseGrammar(t *testing.T) {
	f, c, v := newFakeLlama(t, "<|im_end|>", func(string, map[string]any) string { return "I will read the file." })
	_, err := checker(c, v, f, ChatML, false).Check(context.Background())
	if !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), "grammar: probe turn 1") {
		t.Fatalf("err %v", err)
	}
}

func TestCapabilitiesRestore(t *testing.T) {
	// A restore that keeps nothing is refused with the measured prompt_n.
	f, c, v := newFakeLlama(t, "<|return|>", harmonyReply("<|start|>assistant<|channel|>final<|message|>"))
	f.breakRestore = true
	_, err := checker(c, v, f, HarmonyChat, true).Check(context.Background())
	if !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), "Zone 1 restore: after restoring") {
		t.Fatalf("err %v", err)
	}

	// A sliding-window model is tried again with --swa-full, and keeps it
	// only if that is what made it pass.
	f, c, v = newFakeLlama(t, "<|return|>", harmonyReply("<|start|>assistant<|channel|>final<|message|>"))
	f.breakRestore = true
	k := checker(c, v, f, HarmonyChat, true)
	k.SWA = true
	k.SWAFull = func(context.Context) (*llama.Client, error) {
		f.mu.Lock()
		f.breakRestore, f.cache = false, nil
		f.mu.Unlock()
		return c, nil
	}
	caps, err := k.Check(context.Background())
	if err != nil || !caps.Restore.SwaFull {
		t.Fatalf("restore %+v, err %v", caps.Restore, err)
	}
	fields, _ := caps.Fields()
	if !fields.SwaFull {
		t.Error("swa_full not in the fields")
	}
}

func TestDetectFormat(t *testing.T) {
	model := func(arch, tmpl string) *Model {
		m := &Model{meta: map[string]any{"general.architecture": arch}}
		if tmpl != "" {
			m.meta["tokenizer.chat_template"] = tmpl
		}
		return m
	}
	for _, tc := range []struct {
		arch, tmpl string
		want       string
		thinks     bool
	}{
		{"gpt-oss", "", "harmony", true},
		{"deepseek2", "[gMASK]<sop>{% for m in messages %}<|user|>{% endfor %}<|assistant|>{{ '<think>' }}", "glm", true},
		{"qwen3moe", "{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}<|im_start|>assistant\n", "chatml", false},
		{"qwen3", "<|im_start|>assistant\n<think>\n", "chatml", true},
	} {
		f, thinks, err := DetectFormat(model(tc.arch, tc.tmpl))
		if err != nil || f.Name != tc.want || thinks != tc.thinks {
			t.Errorf("%s: %s %v %v, want %s %v", tc.arch, f.Name, thinks, err, tc.want, tc.thinks)
		}
	}
	for _, arch := range []string{"deepseek2", "gemma4", "mistral3"} {
		if _, _, err := DetectFormat(model(arch, "{{ 'Assistant:' }}")); !errors.Is(err, ErrUnsupportedFormat) {
			t.Errorf("%s: err %v", arch, err)
		}
	}
}
