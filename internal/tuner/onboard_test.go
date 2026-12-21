package tuner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

func TestMain(m *testing.M) {
	RunHelperIfAsked()
	os.Exit(m.Run())
}

// modelFile writes a GGUF like model() and returns its path.
func modelFile(t *testing.T, size int64, arch string, keys map[string]any) string {
	t.Helper()
	meta := map[string]any{"general.architecture": arch}
	for k, v := range keys {
		meta[arch+"."+k] = v
	}
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, gguf(meta), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, size); err != nil {
		t.Fatal(err)
	}
	return path
}

var qwenKeys = map[string]any{
	"block_count": 48, "embedding_length": 2048, "attention.head_count": 32, "attention.head_count_kv": 4,
	"attention.key_length": 128, "attention.value_length": 128, "context_length": 262144}

var glmKeys = map[string]any{
	"block_count": 47, "embedding_length": 2048, "attention.head_count": 20, "attention.head_count_kv": 1,
	"attention.kv_lora_rank": 512, "attention.key_length": 576, "attention.value_length": 512,
	"attention.key_length_mla": 256, "attention.value_length_mla": 256, "context_length": 202752}

func TestCacheSettings(t *testing.T) {
	try, fb := qwen3Coder(t, 12848766112).CacheSettings()
	want := []CacheSetting{{"q8_0", "q8_0", true}, {"q8_0", "f16", false}}
	if !reflect.DeepEqual(try, want) || fb != (CacheSetting{"f16", "f16", true}) {
		t.Errorf("qwen: %v, fallback %v", try, fb)
	}
	// An MLA model cannot mix K and V types: f16 for both with flash attention off.
	try, _ = glm47Flash(t, 12907368800).CacheSettings()
	if try[1] != (CacheSetting{"f16", "f16", false}) {
		t.Errorf("GLM flash-off setting %v, want f16/f16", try[1])
	}
}

func TestCtxSteps(t *testing.T) {
	qwen := model(t, 1<<30, "qwen3moe", qwenKeys)
	ling := model(t, 1<<30, "bailingmoe", map[string]any{"context_length": 4096})
	short := model(t, 1<<30, "llama", map[string]any{"context_length": 16384})
	for _, c := range []struct {
		name  string
		m     *Model
		min   int
		small bool
		want  []int
	}{
		{"default", qwen, 16384, false, []int{24576, 16384}},
		{"allow small", qwen, 16384, true, []int{24576, 16384, 12288, 8192}},
		{"min_ctx 24576", qwen, 24576, false, []int{24576}},
		{"trained on 16k", short, 16384, false, []int{16384}},
		{"trained on 4k", ling, 16384, false, nil},
		{"trained on 4k, allow small", ling, 16384, true, []int{4096}},
	} {
		if got := c.m.CtxSteps(c.min, c.small); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
}

// passing returns a measurement that Judge accepts.
func passing() Measurement {
	t0 := time.Unix(1000, 0)
	var s []ProbeSample
	for i := range 20 {
		s = append(s, ProbeSample{MemSample: llama.MemSample{At: t0.Add(time.Duration(i) * 250 * time.Millisecond),
			MemAvailableMiB: 450, PSIFull10: 0.5, LlamaMajFaults: 1000}})
	}
	return Measurement{FilledTokens: 16300, Samples: s, HelperPeakMiB: 768,
		Full: Footprint{AnonMiB: 12400, FileMiB: 1230, RSSMiB: 13700, HWMMiB: 13800}}
}

func TestJudge(t *testing.T) {
	l := llama.DefaultMemLimits
	if f := Judge(passing(), l); len(f) != 0 {
		t.Fatalf("passing measurement failed: %v", f)
	}
	cases := map[string]func(*Measurement){
		"load":           func(m *Measurement) { m.Err, m.ErrMetric = errors.New("exited"), "load" },
		"fill":           func(m *Measurement) { m.Err, m.ErrMetric = errors.New("cut"), "fill" },
		"helper":         func(m *Measurement) { m.HelperOOMKills = 1 },
		"unit_swap":      func(m *Measurement) { m.Samples[5].UnitSwapBytes = 4096 },
		"llama_swap":     func(m *Measurement) { m.Samples[5].LlamaSwapBytes = 4096 },
		"oom":            func(m *Measurement) { m.LlamaEvents = map[string]int64{"oom": 1} },
		"mem_available":  func(m *Measurement) { m.Samples[7].MemAvailableMiB = 299 },
		"psi_full_avg10": func(m *Measurement) { m.Samples[9].PSIFull10 = 10 },
		"llama_pgmajfault": func(m *Measurement) {
			// 200 faults a second for the whole 5 s hold, past FaultSustain.
			for i := range m.Samples {
				m.Samples[i].LlamaMajFaults = 1000 + int64(i)*50
			}
		},
	}
	l.FaultSustain = 2 * time.Second
	for metric, mutate := range cases {
		m := passing()
		mutate(&m)
		f := Judge(m, l)
		if len(f) != 1 || f[0].Metric != metric {
			t.Errorf("%s: failures %v", metric, f)
		}
	}
	// Short fault bursts are not thrashing.
	m := passing()
	m.Samples[3].LlamaMajFaults, m.Samples[4].LlamaMajFaults = 1100, 1100
	for i := 4; i < len(m.Samples); i++ {
		m.Samples[i].LlamaMajFaults = 1100
	}
	if f := Judge(m, l); len(f) != 0 {
		t.Errorf("a burst failed: %v", f)
	}
	m = passing()
	m.HelperPeakMiB = 500
	if f := Judge(m, l); len(f) != 1 || f[0].Metric != "helper" || !strings.Contains(f[0].Detail, "500 of 768") {
		t.Errorf("short helper: %v", f)
	}
	m = passing()
	m.UnitEvents = map[string]int64{"oom_kill": 2}
	if f := Judge(m, l); len(f) != 1 || !strings.Contains(f[0].Detail, "lightraild.service") {
		t.Errorf("unit OOM: %v", f)
	}
}

// fakeMeasure passes the configurations pass() accepts and records every
// load it was asked for.
type fakeMeasure struct {
	loads []llama.ServerConfig
	pass  func(llama.ServerConfig) bool
}

func (f *fakeMeasure) measure(_ context.Context, cfg llama.ServerConfig) Measurement {
	f.loads = append(f.loads, cfg)
	if f.pass(cfg) {
		return passing()
	}
	m := passing()
	m.Samples[3].MemAvailableMiB = 120
	return m
}

func prober(f *fakeMeasure) *Prober {
	return &Prober{
		Base:    llama.ServerConfig{Bin: "/usr/local/bin/llama-server", Host: "127.0.0.1", Port: 8081, ThreadsGen: 8, ThreadsBatch: 8, SlotSavePath: "/tmp/kv"},
		Limits:  llama.DefaultMemLimits,
		Measure: f.measure,
	}
}

type load struct {
	ctx, ub int
	k, v    string
	fa      bool
}

func loads(cfgs []llama.ServerConfig) []load {
	var out []load
	for _, c := range cfgs {
		out = append(out, load{c.Ctx, c.UBatch, c.KVTypeK, c.KVTypeV, c.FlashAttn})
	}
	return out
}

// The primary: 24,576 with flash attention off cannot fit by arithmetic at
// any -ub, so it is rejected unloaded; it loads at 16,384 at the largest
// -ub that leaves room. Flash attention on loads at both sizes.
func TestFitPrimary(t *testing.T) {
	path := modelFile(t, 12848766112, "qwen3moe", qwenKeys)
	f := &fakeMeasure{pass: func(c llama.ServerConfig) bool { return c.Ctx == 16384 }}
	r, err := prober(f).Fit(context.Background(), path, FitOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if r.Err() != nil || r.Ctx != 16384 || len(r.Passing) != 2 || r.EvalOnly {
		t.Fatalf("report ctx %d, passing %d, eval_only %v, err %v", r.Ctx, len(r.Passing), r.EvalOnly, r.Err())
	}
	want := []load{
		{24576, 512, "q8_0", "q8_0", true},
		{16384, 512, "q8_0", "q8_0", true},
		{16384, 128, "q8_0", "f16", false},
	}
	if got := loads(f.loads); !reflect.DeepEqual(got, want) {
		t.Errorf("loads %v\nwant  %v", got, want)
	}
	var rejected ProbeRun
	for _, run := range r.Runs {
		if !run.Setting.FlashAttn && run.Ctx == 24576 {
			rejected = run
		}
	}
	if rejected.Measured != nil || len(rejected.Failures) != 1 || rejected.Failures[0].Metric != "kv_arithmetic" {
		t.Errorf("flash-off 24576 run: %+v", rejected)
	}
	for _, c := range f.loads {
		if c.SpecType != "none" || c.ModelPath != path || c.Bin != "/usr/local/bin/llama-server" || c.ThreadsGen != 8 {
			t.Errorf("load settings %+v", c)
		}
	}
}

// A model that cannot fit is rejected with the failing metric named.
func TestFitRejectNamesMetric(t *testing.T) {
	path := modelFile(t, 12848766112, "qwen3moe", qwenKeys)
	f := &fakeMeasure{pass: func(llama.ServerConfig) bool { return false }}
	r, err := prober(f).Fit(context.Background(), path, FitOptions{})
	if err != nil {
		t.Fatal(err)
	}
	e := r.Err()
	if !errors.Is(e, ErrNoFit) || !strings.Contains(e.Error(), "mem_available: MemAvailable fell to 120 MiB") {
		t.Fatalf("err %v", e)
	}
	// The fallback ran because nothing else passed.
	last := f.loads[len(f.loads)-1]
	if last.KVTypeK != "f16" || last.KVTypeV != "f16" || !last.FlashAttn {
		t.Errorf("last load %+v, want the f16 fallback", last)
	}
	// Too big by arithmetic alone: nothing is loaded.
	huge := modelFile(t, 15<<30, "qwen3moe", qwenKeys)
	f = &fakeMeasure{pass: func(llama.ServerConfig) bool { return true }}
	r, _ = prober(f).Fit(context.Background(), huge, FitOptions{})
	if len(f.loads) != 0 || !strings.Contains(r.Err().Error(), "kv_arithmetic") {
		t.Errorf("huge model: %d loads, err %v", len(f.loads), r.Err())
	}
}

func TestFitMLAUsesF16WithFlashOff(t *testing.T) {
	path := modelFile(t, 12907368800, "deepseek2", glmKeys)
	f := &fakeMeasure{pass: func(c llama.ServerConfig) bool { return !c.FlashAttn }}
	r, err := prober(f).Fit(context.Background(), path, FitOptions{Settings: []CacheSetting{{"f16", "f16", false}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range f.loads {
		if !c.FlashAttn && (c.KVTypeK != "f16" || c.KVTypeV != "f16") {
			t.Errorf("MLA flash-off load with %s/%s", c.KVTypeK, c.KVTypeV)
		}
	}
	// A mixed setting is refused before loading.
	f2 := &fakeMeasure{pass: func(llama.ServerConfig) bool { return true }}
	r2, _ := prober(f2).Fit(context.Background(), path, FitOptions{Settings: []CacheSetting{{"q8_0", "f16", false}}})
	if len(f2.loads) != 0 || !strings.Contains(r2.Err().Error(), "cache_setting") {
		t.Errorf("mixed MLA setting: loads %d, err %v", len(f2.loads), r2.Err())
	}
	_ = r
}

func TestFitAllowSmallCtxIsEvalOnly(t *testing.T) {
	keys := map[string]any{}
	for k, v := range qwenKeys {
		keys[k] = v
	}
	keys["context_length"] = 4096
	path := modelFile(t, 9<<30, "qwen3moe", keys)
	f := &fakeMeasure{pass: func(llama.ServerConfig) bool { return true }}
	if _, err := prober(f).Fit(context.Background(), path, FitOptions{}); !errors.Is(err, ErrNoFit) ||
		!strings.Contains(err.Error(), "--allow-small-ctx") {
		t.Fatalf("without --allow-small-ctx: %v", err)
	}
	r, err := prober(f).Fit(context.Background(), path, FitOptions{AllowSmallCtx: true})
	if err != nil || r.Err() != nil {
		t.Fatal(err, r.Err())
	}
	if r.Ctx != 4096 || !r.EvalOnly {
		t.Errorf("ctx %d, eval_only %v", r.Ctx, r.EvalOnly)
	}
	// A model that fits only below min_ctx is eval_only too.
	path = modelFile(t, 12848766112, "qwen3moe", qwenKeys)
	f = &fakeMeasure{pass: func(c llama.ServerConfig) bool { return c.Ctx <= 12288 }}
	r, _ = prober(f).Fit(context.Background(), path, FitOptions{AllowSmallCtx: true})
	if r.Ctx != 12288 || !r.EvalOnly {
		t.Errorf("small fit: ctx %d, eval_only %v", r.Ctx, r.EvalOnly)
	}
	f = &fakeMeasure{pass: func(c llama.ServerConfig) bool { return c.Ctx <= 12288 }}
	r, _ = prober(f).Fit(context.Background(), path, FitOptions{})
	if r.Err() == nil {
		t.Error("fit below min_ctx without --allow-small-ctx was accepted")
	}
}

// Every setting goes to the search at its own largest context, as long as
// that is min_ctx or above (LTRL-265): the primary's flash-off setting only
// fits at 16384, next to flash on at 24576.
func TestFitKeepsEachSettingAtItsOwnCtx(t *testing.T) {
	path := modelFile(t, 12848766112, "qwen3moe", qwenKeys)
	f := &fakeMeasure{pass: func(llama.ServerConfig) bool { return true }}
	r, _ := prober(f).Fit(context.Background(), path, FitOptions{})
	if r.Ctx != 24576 || len(r.Passing) != 2 || r.EvalOnly ||
		!r.Passing[0].Setting.FlashAttn || r.Passing[0].Ctx != 24576 ||
		r.Passing[1].Setting.FlashAttn || r.Passing[1].Ctx != 16384 || r.Passing[1].UBatch != 128 {
		t.Errorf("ctx %d, passing %+v", r.Ctx, r.Passing)
	}
	// With min_ctx 24576 the flash-off setting is below it and left out.
	r, _ = prober(f).Fit(context.Background(), path, FitOptions{MinCtx: 24576})
	if r.Ctx != 24576 || len(r.Passing) != 1 || !r.Passing[0].Setting.FlashAttn {
		t.Errorf("min_ctx 24576: ctx %d, passing %+v", r.Ctx, r.Passing)
	}
}
