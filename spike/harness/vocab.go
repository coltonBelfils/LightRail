package main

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
	tokNormal      = 1
	tokUnknown     = 2
	tokControl     = 3
	tokUserDefined = 4
	tokUnused      = 5
	tokByte        = 6
)

// Vocab is a GGUF file's vocabulary: token texts and their types.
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

func readVocab(r io.Reader) (*Vocab, error) {
	rd := &vocabReader{r: r}
	if string(rd.bytes(4)) != "GGUF" {
		return nil, errors.New("not a GGUF file")
	}
	if ver := rd.u32(); ver != 2 && ver != 3 {
		return nil, fmt.Errorf("GGUF version %d", ver)
	}
	rd.u64() // tensors
	keys := rd.u64()
	v := &Vocab{}
	for i := uint64(0); i < keys && rd.err == nil; i++ {
		key := rd.str()
		kind := rd.u32()
		switch {
		case key == "tokenizer.ggml.tokens" && kind == 9:
			if et, n := rd.u32(), rd.u64(); et == 8 && n < 1<<22 {
				v.Texts = make([]string, n)
				for j := range v.Texts {
					v.Texts[j] = rd.str()
				}
			} else {
				return nil, fmt.Errorf("tokens: array of type %d, %d long", et, n)
			}
		case key == "tokenizer.ggml.token_type" && kind == 9:
			if et, n := rd.u32(), rd.u64(); et == 5 && n < 1<<22 {
				v.Types = make([]int32, n)
				for j := range v.Types {
					v.Types[j] = int32(rd.u32())
				}
			} else {
				return nil, fmt.Errorf("token_type: array of type %d, %d long", et, n)
			}
		default:
			rd.skipValue(kind)
		}
	}
	if rd.err != nil {
		return nil, rd.err
	}
	if len(v.Texts) == 0 || len(v.Texts) != len(v.Types) {
		return nil, fmt.Errorf("vocabulary of %d tokens and %d types", len(v.Texts), len(v.Types))
	}
	return v, nil
}

type vocabReader struct {
	r   io.Reader
	err error
}

func (rd *vocabReader) bytes(n uint64) []byte {
	if rd.err != nil {
		return nil
	}
	if n > 1<<26 {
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

var scalarSize = map[uint32]uint64{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

func (rd *vocabReader) skipValue(kind uint32) {
	switch kind {
	case 8:
		rd.str()
	case 9:
		et, n := rd.u32(), rd.u64()
		for i := uint64(0); i < n && rd.err == nil; i++ {
			rd.skipValue(et)
		}
	default:
		size, ok := scalarSize[kind]
		if !ok {
			if rd.err == nil {
				rd.err = fmt.Errorf("unknown value type %d", kind)
			}
			return
		}
		rd.bytes(size)
	}
}

// Specials returns the IDs that must never come from untrusted text: every
// token that is not normal text or a byte fallback. llama.cpp matches
// user-defined tokens even with parse_special false, and at load it turns
// some control tokens into user-defined ones (gpt-oss, LTRL-64).
func (v *Vocab) Specials() map[int]string {
	out := map[int]string{}
	for id, t := range v.Types {
		if t != tokNormal && t != tokByte {
			out[id] = v.Texts[id]
		}
	}
	return out
}
