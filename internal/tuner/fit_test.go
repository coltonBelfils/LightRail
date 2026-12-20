package tuner

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// gguf writes a file with this metadata, and with a vocabulary and a float
// array in front, as real files have.
func gguf(meta map[string]any) []byte {
	var b bytes.Buffer
	put := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { put(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	put(uint32(3))
	put(uint64(0))
	put(uint64(len(meta) + 2))
	str("tokenizer.ggml.tokens")
	put(uint32(typeArray))
	put(uint32(typeString))
	put(uint64(5000))
	for i := range 5000 {
		str(fmt.Sprint("token", i))
	}
	str("tokenizer.ggml.scores")
	put(uint32(typeArray))
	put(uint32(typeFloat32))
	put(uint64(5000))
	put(make([]float32, 5000))
	for key, value := range meta {
		str(key)
		switch v := value.(type) {
		case string:
			put(uint32(typeString))
			str(v)
		case int:
			put(uint32(typeUint32))
			put(uint32(v))
		case []int32:
			put(uint32(typeArray))
			put(uint32(typeInt32))
			put(uint64(len(v)))
			put(v)
		case []bool:
			put(uint32(typeArray))
			put(uint32(typeBool))
			put(uint64(len(v)))
			put(v)
		default:
			panic(fmt.Sprintf("%T", value))
		}
	}
	return b.Bytes()
}

func model(t *testing.T, size int64, arch string, keys map[string]any) *Model {
	t.Helper()
	meta := map[string]any{"general.architecture": arch}
	for k, v := range keys {
		meta[arch+"."+k] = v
	}
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, gguf(meta), 0o600); err != nil {
		t.Fatal(err)
	}
	// A sparse file has the size of the real one without its weights.
	if err := os.Truncate(path, size); err != nil {
		t.Fatal(err)
	}
	m, err := ReadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// everySixth is gemma-4's layout: each sixth layer attends to everything.
func everySixth[T any](window, full T) []T {
	list := make([]T, 30)
	for i := range list {
		list[i] = window
		if i%6 == 5 {
			list[i] = full
		}
	}
	return list
}

// The metadata and sizes of the published files, read from their headers on
// 2026-12-17. The key is the start of the model's row in §4.2.
func published(t *testing.T) map[string]*Model {
	return map[string]*Model{
		"`DeepSeek-Coder-V2-Lite` `Q4_K_M`": model(t, 10364416768, "deepseek2", map[string]any{
			"block_count": 27, "embedding_length": 2048, "attention.head_count": 16, "attention.head_count_kv": 16,
			"attention.kv_lora_rank": 512, "attention.key_length": 192, "attention.value_length": 128}),
		"`Ling-Coder-lite` `Q4_K_M`": model(t, 11175491520, "bailingmoe", map[string]any{
			"block_count": 28, "embedding_length": 2048, "attention.head_count": 16, "attention.head_count_kv": 4}),
		"`gemma-4-26B` `UD-IQ4_XS`": gemma(t),
		"`Devstral-Small-2-24B` `IQ4_XS`": model(t, 12780424352, "mistral3", map[string]any{
			"block_count": 40, "embedding_length": 5120, "attention.head_count": 32, "attention.head_count_kv": 8,
			"attention.key_length": 128, "attention.value_length": 128}),
		"`Qwen3-Coder-30B` `UD-IQ3_XXS`": qwen3Coder(t, 12848766112),
		"`GLM-4.7-Flash` `UD-Q3_K_XL`":   glm47Flash(t, 13782004064),
		"`GLM-4.7-Flash` `UD-IQ3_XXS`":   glm47Flash(t, 12907368800),
	}
}

// The same models in two quantizations differ only in file size.
func qwen3Coder(t *testing.T, size int64) *Model {
	return model(t, size, "qwen3moe", map[string]any{
		"block_count": 48, "embedding_length": 2048, "attention.head_count": 32, "attention.head_count_kv": 4,
		"attention.key_length": 128, "attention.value_length": 128})
}

func glm47Flash(t *testing.T, size int64) *Model {
	return model(t, size, "deepseek2", map[string]any{
		"block_count": 47, "embedding_length": 2048, "attention.head_count": 20, "attention.head_count_kv": 1,
		"attention.kv_lora_rank": 512, "attention.key_length": 576, "attention.value_length": 512,
		"attention.key_length_mla": 256, "attention.value_length_mla": 256})
}

func gemma(t *testing.T) *Model {
	return model(t, 13597177568, "gemma4", map[string]any{
		"block_count": 30, "embedding_length": 2816, "attention.head_count": 16,
		"attention.head_count_kv": everySixth[int32](8, 2),
		"attention.key_length":    512, "attention.value_length": 512,
		"attention.key_length_swa": 256, "attention.value_length_swa": 256,
		"attention.sliding_window": 1024, "attention.sliding_window_pattern": everySixth(true, false),
		"attention.shared_kv_layers": 0})
}

func fit(t *testing.T, m *Model, o KVOptions) Fit {
	t.Helper()
	f, err := m.Fit(o)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestFitMatchesTheSpecTable(t *testing.T) {
	spec, err := os.ReadFile("../../LIGHTRAIL_SPEC.md")
	if err != nil {
		t.Fatal(err)
	}
	mibs := func(s string) float64 {
		n, err := strconv.ParseFloat(strings.ReplaceAll(s, ",", ""), 64)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	row := regexp.MustCompile("(?m)^\\| (`[^|]+`) \\| `([0-9,]+) MiB` \\| `~?([0-9,]+) MiB` \\| (.*) \\|$")
	models := published(t)
	for _, r := range row.FindAllStringSubmatch(string(spec), -1) {
		m := models[r[1]]
		if m == nil {
			t.Errorf("no test model for the row %s", r[1])
			continue
		}
		delete(models, r[1])
		f := fit(t, m, KVOptions{Ctx: 16384})
		if want := mibs(r[3]); math.Abs(f.KVMiB-want) > want*0.02 {
			t.Errorf("%s: KV is %.0f MiB, the spec says %.0f", r[1], f.KVMiB, want)
		}
		if left, want := BudgetMiB-f.WeightsMiB, mibs(r[2]); math.Abs(left-want) > 5 {
			t.Errorf("%s: %.0f MiB left for KV and compute, the spec says %.0f", r[1], left, want)
		}
		if cannot := strings.Contains(r[4], "Cannot fit"); f.Possible() == cannot {
			t.Errorf("%s: Possible() = %v, the spec says %s", r[1], f.Possible(), r[4])
		}
	}
	for name := range models {
		t.Errorf("no row for %s", name)
	}
}

func TestSlidingWindow(t *testing.T) {
	m := gemma(t)
	if f := fit(t, m, KVOptions{Ctx: 16384, SWAFull: true}); math.Round(f.KVMiB) != 1870 || f.Possible() {
		t.Errorf("--swa-full: %+v", f)
	}
	small := fit(t, m, KVOptions{Ctx: 16384, UBatch: 256}).KVMiB
	if normal := fit(t, m, KVOptions{Ctx: 16384}).KVMiB; small >= normal {
		t.Errorf("a smaller ubatch gives %.0f MiB, the default %.0f", small, normal)
	}
	// A context smaller than the window needs no more than itself.
	if a, b := fit(t, m, KVOptions{Ctx: 1024}).KVMiB, fit(t, m, KVOptions{Ctx: 1024, SWAFull: true}).KVMiB; a != b {
		t.Errorf("got %v and %v", a, b)
	}
}

func TestGPTOSSHasItsPatternInTheServer(t *testing.T) {
	keys := map[string]any{"block_count": 24, "embedding_length": 2880, "attention.head_count": 64,
		"attention.head_count_kv": 8, "attention.key_length": 64, "attention.value_length": 64, "attention.sliding_window": 128}
	// 12 layers with 16,384 cells and 12 with 128+512 padded to 768.
	want := float64(12*1024*(16384+768)) * 34 / 32 / mib
	if got := fit(t, model(t, 1<<20, "gpt-oss", keys), KVOptions{Ctx: 16384}).KVMiB; got != want {
		t.Errorf("got %v MiB, want %v", got, want)
	}
	// The same keys under a name we do not know count in full.
	if got := fit(t, model(t, 1<<20, "other", keys), KVOptions{Ctx: 16384}).KVMiB; got != 408 {
		t.Errorf("unknown pattern: got %v MiB, want 408", got)
	}
}

func TestMLAFileKeepsOnlyK(t *testing.T) {
	// DeepSeek-Coder-V2-Lite as the current converter writes it.
	m := model(t, 10364416768, "deepseek2", map[string]any{
		"block_count": 27, "embedding_length": 2048, "attention.head_count": 16, "attention.head_count_kv": 1,
		"attention.key_length": 576, "attention.value_length": 512, "attention.key_length_mla": 192, "attention.value_length_mla": 128})
	if got := math.Round(fit(t, m, KVOptions{Ctx: 16384}).KVMiB); got != 258 {
		t.Errorf("got %v MiB, want 258", got)
	}
}

func TestLayersWithoutTheirOwnCache(t *testing.T) {
	keys := map[string]any{"block_count": 10, "embedding_length": 1024, "attention.head_count": 8}
	all := fit(t, model(t, 1<<20, "x", keys), KVOptions{Ctx: 4096}).KVMiB
	for _, key := range []string{"nextn_predict_layers", "attention.shared_kv_layers"} {
		keys[key] = 5
		if got := fit(t, model(t, 1<<20, "x", keys), KVOptions{Ctx: 4096}).KVMiB; got != all/2 {
			t.Errorf("%s: got %v MiB, want %v", key, got, all/2)
		}
		delete(keys, key)
	}
}

func TestFitRefusesWhatItCannotJudge(t *testing.T) {
	good := func() map[string]any {
		return map[string]any{"general.architecture": "x", "x.block_count": 4, "x.embedding_length": 1024, "x.attention.head_count": 8}
	}
	for name, change := range map[string]func(map[string]any){
		"split file":       func(m map[string]any) { m["split.count"] = 2 },
		"no architecture":  func(m map[string]any) { delete(m, "general.architecture") },
		"no layers":        func(m map[string]any) { delete(m, "x.block_count") },
		"too many layers":  func(m map[string]any) { m["x.block_count"] = 1 << 30 },
		"no heads":         func(m map[string]any) { delete(m, "x.attention.head_count") },
		"short head list":  func(m map[string]any) { m["x.attention.head_count"] = []int32{8, 8} },
		"zero heads":       func(m map[string]any) { m["x.attention.head_count"] = 0 },
		"negative heads":   func(m map[string]any) { m["x.attention.head_count_kv"] = -1 },
		"huge head":        func(m map[string]any) { m["x.attention.key_length"] = 1 << 30 },
		"all layers share": func(m map[string]any) { m["x.attention.shared_kv_layers"] = 4 },
	} {
		meta := good()
		change(meta)
		parsed, err := readMetadata(bytes.NewReader(gguf(meta)))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if f, err := (&Model{meta: parsed}).Fit(KVOptions{Ctx: 16384}); err == nil {
			t.Errorf("%s: got %+v", name, f)
		}
	}
}

func TestBrokenFilesAreErrors(t *testing.T) {
	file := gguf(map[string]any{"general.architecture": "x"})
	for n := 0; n < len(file); n += 1 + len(file)/500 {
		if _, err := readMetadata(bytes.NewReader(file[:n])); err == nil {
			t.Fatalf("a file cut at byte %d of %d was accepted", n, len(file))
		}
	}
	for name, data := range map[string][]byte{
		"not GGUF":    []byte("PK\x03\x04 this is a zip file, not a model"),
		"old version": append([]byte("GGUF\x01\x00\x00\x00"), make([]byte, 32)...),
		"huge count":  append([]byte("GGUF\x03\x00\x00\x00"), bytes.Repeat([]byte{0xff}, 32)...),
		"huge string": append([]byte("GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00"), bytes.Repeat([]byte{0xff}, 32)...),
	} {
		if _, err := readMetadata(bytes.NewReader(data)); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
	if _, err := ReadModel(filepath.Join(t.TempDir(), "missing.gguf")); err == nil {
		t.Error("a missing file was accepted")
	}
}

// §4.2: the primary keeps K at q8_0 and V at f16, because flash attention is
// off (§4.1).
func TestCacheTypesAreSizedSeparately(t *testing.T) {
	m := qwen3Coder(t, 12848766112)
	cases := []struct {
		k, v string
		mib  float64
	}{
		{"", "", 816},
		{"q8_0", "f16", 1176},
		{"f16", "f16", 1536},
		{"q8_0", "q4_0", 624},
	}
	for _, c := range cases {
		if got := fit(t, m, KVOptions{Ctx: 16384, TypeK: c.k, TypeV: c.v}).KVMiB; got != c.mib {
			t.Errorf("K %q V %q: %v MiB, want %v", c.k, c.v, got, c.mib)
		}
	}
	if _, err := m.Fit(KVOptions{Ctx: 16384, TypeV: "q5_1"}); err == nil {
		t.Error("an unknown cache type was accepted")
	}
}

// §4.1 item 1: without flash attention, the KQ scores of one ubatch sit in the
// compute buffer (LTRL-251, LTRL-255).
func TestFlashAttentionOffCountsTheScoreBuffer(t *testing.T) {
	m := qwen3Coder(t, 12848766112)
	for _, c := range []struct {
		ub  int
		mib float64
	}{{128, 256}, {256, 512}, {0, 1024}} {
		f := fit(t, m, KVOptions{Ctx: 16384, UBatch: c.ub, TypeK: "q8_0", TypeV: "f16", FlashAttn: "off"})
		if f.ScoreMiB != c.mib {
			t.Errorf("-ub %d: score buffer %v MiB, want %v", c.ub, f.ScoreMiB, c.mib)
		}
		if want := BudgetMiB - f.WeightsMiB - f.KVMiB - f.ScoreMiB; f.LeftMiB != want {
			t.Errorf("-ub %d: left %v, want %v", c.ub, f.LeftMiB, want)
		}
	}
	// §4.2 leaves the primary 416 MiB for compute buffers; the score buffer
	// takes 256 of them at -ub 128.
	if f := fit(t, m, KVOptions{Ctx: 16384, UBatch: 128, TypeK: "q8_0", TypeV: "f16", FlashAttn: "off"}); math.Abs(f.LeftMiB-(416-256)) > 2 {
		t.Errorf("primary settings: %.0f MiB left, want about 160", f.LeftMiB)
	}
	for _, on := range []string{"", "on"} {
		if f := fit(t, m, KVOptions{Ctx: 16384, FlashAttn: on}); f.ScoreMiB != 0 {
			t.Errorf("flash attention %q: score buffer %v", on, f.ScoreMiB)
		}
	}
}

func TestFitRefusesCacheSettingsTheServerRefuses(t *testing.T) {
	qwen, glm := qwen3Coder(t, 12848766112), glm47Flash(t, 12907368800)
	for name, c := range map[string]struct {
		m *Model
		o KVOptions
	}{
		"quantized V without flash attention": {qwen, KVOptions{Ctx: 16384, TypeV: "q8_0", FlashAttn: "off"}},
		"default V without flash attention":   {qwen, KVOptions{Ctx: 16384, FlashAttn: "off"}},
		"MLA with mixed K and V":              {glm, KVOptions{Ctx: 16384, TypeK: "q8_0", TypeV: "f16", FlashAttn: "off"}},
		"unknown flash attention value":       {qwen, KVOptions{Ctx: 16384, FlashAttn: "auto"}},
	} {
		if f, err := c.m.Fit(c.o); err == nil {
			t.Errorf("%s: got %+v", name, f)
		}
	}
	// What LTRL-64 found GLM needs with flash attention off.
	if f := fit(t, glm, KVOptions{Ctx: 16384, TypeK: "f16", TypeV: "f16", FlashAttn: "off"}); f.ScoreMiB != 640 {
		t.Errorf("GLM f16/f16: score buffer %v MiB, want 640", f.ScoreMiB)
	}
}
