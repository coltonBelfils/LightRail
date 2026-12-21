package llama

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
)

func TestMatcherSplitCutsInsideEveryOccurrence(t *testing.T) {
	pats := []string{"<|channel|>", "<|end|>", "</think>", "<|x|>", "|>", "日本"}
	m := newMatcher(pats)
	for _, text := range []string{
		"plain text",
		"<|channel|>",
		"a<|channel|>final<|message|>b",
		"<|end|><|end|></think>",
		"<|<|channel|>|>",
		"<|x|>|>", // a pattern followed by its own tail
		"日本<|end|>語🎉</think>日本日本", // multibyte around the cuts
		"",
	} {
		pieces := m.split(text)
		if strings.Join(pieces, "") != text {
			t.Errorf("%q: pieces %q do not rebuild the text", text, pieces)
		}
		for _, p := range pieces {
			if p == "" && text != "" {
				t.Errorf("%q: empty piece in %q", text, pieces)
			}
			for _, pat := range pats {
				if strings.Contains(p, pat) {
					t.Errorf("%q: piece %q still contains %q", text, p, pat)
				}
			}
		}
	}
	if got := m.split("no specials here"); len(got) != 1 {
		t.Errorf("split a clean text into %q", got)
	}
	// Cutting "日本" after its first character keeps characters whole.
	if got := m.split("x日本y"); !slices.Equal(got, []string{"x日", "本y"}) {
		t.Errorf("split %q", got)
	}
}

// The one pass makes the same cuts as searching for each pattern alone.
func TestMatcherAgreesWithPlainSearch(t *testing.T) {
	alphabet := []string{"<", "|", ">", "a", "e", "n", "d", "/", "日"}
	pats := []string{"<|end|>", "<|e", "|>", "end", "d|", "<|<", "a", "日日", "<|endoftext|>"}
	m := newMatcher(pats)
	r := rand.New(rand.NewPCG(1, 2))
	for range 2000 {
		var b strings.Builder
		for range r.IntN(30) {
			b.WriteString(alphabet[r.IntN(len(alphabet))])
		}
		text := b.String()
		if got, want := m.split(text), splitByIndex(text, pats); !slices.Equal(got, want) {
			t.Fatalf("%q:\n got %q\nwant %q", text, got, want)
		}
	}
}

// splitByIndex is the Layer 0 harness's split: one strings.Index scan per
// pattern.
func splitByIndex(text string, patterns []string) []string {
	var cuts []int
	for _, p := range patterns {
		first := len(string([]rune(p)[0]))
		for i := 0; i < len(text); {
			j := strings.Index(text[i:], p)
			if j < 0 {
				break
			}
			cuts = append(cuts, i+j+first)
			i += j + 1
		}
	}
	if len(cuts) == 0 {
		return []string{text}
	}
	slices.Sort(cuts)
	cuts = slices.Compact(cuts)
	var pieces []string
	prev := 0
	for _, c := range cuts {
		pieces = append(pieces, text[prev:c])
		prev = c
	}
	return append(pieces, text[prev:])
}

// matchingTokenizer is a /tokenize that, like llama.cpp with user-defined
// tokens, turns each special text into its ID whatever parse_special says,
// longest first; every other byte becomes 1000 plus its value.
func matchingTokenizer(t *testing.T, special map[int]string) (*Client, *atomic.Int32) {
	type tok struct {
		id   int
		text string
	}
	var toks []tok
	for id, s := range special {
		toks = append(toks, tok{id, s})
	}
	slices.SortFunc(toks, func(a, b tok) int { return len(b.text) - len(a.text) })
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var in struct {
			Content string `json:"content"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		ids := []int{}
	next:
		for s := in.Content; s != ""; {
			for _, tk := range toks {
				if rest, ok := strings.CutPrefix(s, tk.text); ok {
					ids, s = append(ids, tk.id), rest
					continue next
				}
			}
			ids, s = append(ids, 1000+int(s[0])), s[1:]
		}
		json.NewEncoder(w).Encode(map[string]any{"tokens": ids})
	}))
	t.Cleanup(srv.Close)
	return NewClient(srv.URL, nil), &calls
}

// The delimiters of both chosen models' templates and their reasoning tags.
var testSpecials = map[int]string{
	1: "<|im_start|>", 2: "<|im_end|>", 3: "<think>", 4: "</think>", 5: "<tool_call>", 6: "</tool_call>",
	7: "<|start|>", 8: "<|channel|>", 9: "<|message|>", 10: "<|end|>", 11: "<|return|>", 12: "<|constrain|>",
	13: "<|endoftext|>", 14: "<|fim_prefix|>", 15: "<|fim_suffix|>", 16: "<|fim_middle|>",
}

func TestSafeTokenizerNeverReturnsASpecialID(t *testing.T) {
	c, _ := matchingTokenizer(t, testSpecials)
	ctx := context.Background()
	safe := newSafeTokenizer(c, testSpecials)
	leaked := 0
	for _, text := range AdversarialTexts {
		plain, err := c.tokenizeRawUntrusted(ctx, text)
		if err != nil {
			t.Fatal(err)
		}
		for _, id := range plain {
			if testSpecials[id] != "" {
				leaked++
				break
			}
		}
		ids, err := safe.Tokenize(ctx, text)
		if err != nil {
			t.Fatalf("%q: %v", text, err)
		}
		for _, id := range ids {
			if testSpecials[id] != "" {
				t.Errorf("%q: special ID %d", text, id)
			}
		}
		if len(ids) != len(text) {
			t.Errorf("%q: %d IDs for %d bytes", text, len(ids), len(text))
		}
	}
	if leaked != len(AdversarialTexts) {
		t.Errorf("the fake leaks %d of %d texts; it should leak all", leaked, len(AdversarialTexts))
	}
}

func TestSafeTokenizerCleanTextIsOnePlainCall(t *testing.T) {
	c, calls := matchingTokenizer(t, testSpecials)
	ctx := context.Background()
	text := "func main() {\n\tfmt.Println(\"<| not a token |>\", 1<2, a|b)\n}"
	plain, _ := c.tokenizeRawUntrusted(ctx, text)
	calls.Store(0)
	ids, err := newSafeTokenizer(c, testSpecials).Tokenize(ctx, text)
	if err != nil || !slices.Equal(ids, plain) || calls.Load() != 1 {
		t.Errorf("ids %v err %v after %d calls; plain %v", ids, err, calls.Load(), plain)
	}
	if ids, err := newSafeTokenizer(c, testSpecials).Tokenize(ctx, ""); err != nil || ids == nil || len(ids) != 0 {
		t.Errorf("empty text: %v %v", ids, err)
	}
}

// A one-character special token cannot be cut around, so text that
// produces it is refused, not sent.
func TestSafeTokenizerRefusesOneCharacterSpecial(t *testing.T) {
	special := map[int]string{10: "<|end|>", 99: "¶"}
	c, _ := matchingTokenizer(t, special)
	_, err := newSafeTokenizer(c, special).Tokenize(context.Background(), "see ¶ 3")
	var inj *InjectionError
	if !errors.As(err, &inj) || inj.ID != 99 {
		t.Errorf("err %v", err)
	}
}

func TestScanLeaks(t *testing.T) {
	texts := []string{"a", "<|end|>", "<0x0A>", "<think>", "b", "¶", "<|reserved_200017|>"}
	types := []int32{TokenNormal, TokenControl, TokenByte, TokenUserDefined, TokenNormal, TokenUserDefined, TokenUnused}
	v, err := readVocab(bytes.NewReader(ggufVocab(texts, types)))
	if err != nil {
		t.Fatal(err)
	}
	c, _ := matchingTokenizer(t, v.Specials())
	r, err := ScanLeaks(context.Background(), c, v)
	if err != nil {
		t.Fatal(err)
	}
	if r.Specials != 4 {
		t.Errorf("specials %d", r.Specials)
	}
	// Every special leaks through the fake's plain call, and the adversarial
	// texts that contain "<|end|>" or "<think>" do too.
	var ids []int
	for _, p := range r.PlainLeaks {
		ids = append(ids, p.ID)
	}
	if !slices.Equal(ids[:4], []int{1, 3, 5, 6}) || len(ids) != 4+3 {
		t.Errorf("plain leaks %+v", r.PlainLeaks)
	}
	if len(r.Refused) != 1 || r.Refused[0].ID != 5 || r.Refused[0].Err == "" {
		t.Errorf("refused %+v", r.Refused)
	}
}

// ggufVocab writes the start of a GGUF file: keys SafeTokenizer does not
// need (a string, a scalar, arrays of strings and of scalars), then the
// tokens and their types.
func ggufVocab(texts []string, types []int32) []byte {
	var b bytes.Buffer
	w := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { w(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	w(uint32(3))
	w(uint64(0))
	w(uint64(6))
	str("general.architecture")
	w(uint32(8))
	str("gpt-oss")
	str("general.alignment")
	w(uint32(4))
	w(uint32(32))
	str("tokenizer.ggml.merges")
	w(uint32(9))
	w(uint32(8))
	w(uint64(2))
	str("a b")
	str("c d")
	str("gpt-oss.layer_sizes")
	w(uint32(9))
	w(uint32(10))
	w(uint64(3))
	w([]uint64{1, 2, 3})
	str("tokenizer.ggml.tokens")
	w(uint32(9))
	w(uint32(8))
	w(uint64(len(texts)))
	for _, s := range texts {
		str(s)
	}
	str("tokenizer.ggml.token_type")
	w(uint32(9))
	w(uint32(5))
	w(uint64(len(types)))
	for _, t := range types {
		w(t)
	}
	return b.Bytes()
}

func TestReadVocabFindsTheSpecials(t *testing.T) {
	data := ggufVocab([]string{"a", "<|end|>", "<0x0A>", "<think>", "b"}, []int32{TokenNormal, TokenControl, TokenByte, TokenUserDefined, TokenNormal})
	v, err := readVocab(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	sp := v.Specials()
	if len(sp) != 2 || sp[1] != "<|end|>" || sp[3] != "<think>" {
		t.Errorf("specials %v", sp)
	}
	for _, bad := range [][]byte{nil, []byte("GGUX"), data[:len(data)-3]} {
		if _, err := readVocab(bytes.NewReader(bad)); err == nil {
			t.Errorf("%d bytes accepted", len(bad))
		}
	}
	short := ggufVocab([]string{"a", "b"}, []int32{TokenNormal})
	if _, err := readVocab(bytes.NewReader(short)); err == nil {
		t.Error("2 tokens with 1 type accepted")
	}
}
