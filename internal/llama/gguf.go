package llama

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
)

// Token types in tokenizer.ggml.token_type (llama.cpp's llama_token_type).
const (
	TokenNormal      = 1
	TokenUnknown     = 2
	TokenControl     = 3
	TokenUserDefined = 4
	TokenUnused      = 5
	TokenByte        = 6
)

// Vocab is a GGUF file's vocabulary: each token's text and type, by ID.
// (internal/tuner reads the rest of the metadata and skips these arrays.)
type Vocab struct {
	Texts []string
	Types []int32
}

// ReadVocab reads tokenizer.ggml.tokens and tokenizer.ggml.token_type from a
// GGUF file's metadata. It stops before the tensor data.
func ReadVocab(path string) (*Vocab, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	v, err := readVocab(bufio.NewReaderSize(f, 1<<20))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return v, nil
}

// GGUF value types used here.
const (
	ggufUint32 = 4
	ggufInt32  = 5
	ggufString = 8
	ggufArray  = 9
)

var ggufScalarSize = map[uint32]uint64{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

const (
	maxVocab     = 1 << 22
	maxGGUFKeys  = 1 << 16
	maxGGUFValue = 1 << 26
)

func readVocab(r io.Reader) (*Vocab, error) {
	rd := &vocabReader{r: r}
	if string(rd.bytes(4)) != "GGUF" {
		return nil, errors.New("not a GGUF file")
	}
	if ver := rd.u32(); rd.err == nil && ver != 2 && ver != 3 {
		return nil, fmt.Errorf("GGUF version %d is not supported", ver)
	}
	rd.u64() // tensors
	keys := rd.u64()
	if keys > maxGGUFKeys {
		return nil, fmt.Errorf("broken GGUF file: %d metadata keys", keys)
	}
	v := &Vocab{}
	for i := uint64(0); i < keys && rd.err == nil; i++ {
		key := rd.str()
		kind := rd.u32()
		switch {
		case key == "tokenizer.ggml.tokens" && kind == ggufArray:
			et, n := rd.u32(), rd.u64()
			if et != ggufString || n > maxVocab {
				return nil, fmt.Errorf("tokenizer.ggml.tokens: array of type %d, %d long", et, n)
			}
			v.Texts = make([]string, n)
			for j := range v.Texts {
				v.Texts[j] = rd.str()
			}
		case key == "tokenizer.ggml.token_type" && kind == ggufArray:
			et, n := rd.u32(), rd.u64()
			if (et != ggufInt32 && et != ggufUint32) || n > maxVocab {
				return nil, fmt.Errorf("tokenizer.ggml.token_type: array of type %d, %d long", et, n)
			}
			v.Types = make([]int32, n)
			for j := range v.Types {
				v.Types[j] = int32(rd.u32())
			}
		default:
			rd.skipValue(kind, 0)
		}
	}
	if rd.err != nil {
		return nil, fmt.Errorf("broken GGUF file: %w", rd.err)
	}
	if len(v.Texts) == 0 || len(v.Texts) != len(v.Types) {
		return nil, fmt.Errorf("vocabulary of %d tokens and %d types", len(v.Texts), len(v.Types))
	}
	return v, nil
}

// Specials returns the IDs that must never come from untrusted text: every
// token that is neither normal text nor a byte fallback (§4.1 item 4).
// llama.cpp matches user-defined tokens even with parse_special false, and
// at load it re-marks some control tokens as user-defined.
func (v *Vocab) Specials() map[int]string {
	out := map[int]string{}
	for id, t := range v.Types {
		if t != TokenNormal && t != TokenByte {
			out[id] = v.Texts[id]
		}
	}
	return out
}

// vocabReader reads little-endian values. After an error every read
// returns zero.
type vocabReader struct {
	r   io.Reader
	err error
}

func (rd *vocabReader) bytes(n uint64) []byte {
	if rd.err != nil {
		return nil
	}
	if n > maxGGUFValue {
		rd.err = fmt.Errorf("value of %d bytes", n)
		return nil
	}
	b := make([]byte, n)
	_, rd.err = io.ReadFull(rd.r, b)
	return b
}

func (rd *vocabReader) u32() uint32 {
	b := rd.bytes(4)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint32(b)
}

func (rd *vocabReader) u64() uint64 {
	b := rd.bytes(8)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint64(b)
}

func (rd *vocabReader) str() string { return string(rd.bytes(rd.u64())) }

func (rd *vocabReader) skipValue(kind uint32, depth int) {
	switch kind {
	case ggufString:
		rd.bytes(rd.u64())
	case ggufArray:
		et, n := rd.u32(), rd.u64()
		if depth > 2 || n > maxGGUFValue {
			if rd.err == nil {
				rd.err = fmt.Errorf("array of %d values, depth %d", n, depth)
			}
			return
		}
		if size, ok := ggufScalarSize[et]; ok {
			if rd.err == nil {
				_, rd.err = io.CopyN(io.Discard, rd.r, int64(size*n))
			}
			return
		}
		for i := uint64(0); i < n && rd.err == nil; i++ {
			rd.skipValue(et, depth+1)
		}
	default:
		size, ok := ggufScalarSize[kind]
		if !ok {
			if rd.err == nil {
				rd.err = fmt.Errorf("unknown value type %d", kind)
			}
			return
		}
		rd.bytes(size)
	}
}
