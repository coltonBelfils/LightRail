// Package tuner decides which models and settings lenovo-llm can run (§4.3).
package tuner

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

// Model is what a GGUF file says about itself before it is loaded.
type Model struct {
	FileBytes int64
	meta      map[string]any // uint64, float64, bool, string, []uint64 or []bool
}

// ReadModel reads the metadata of a GGUF file. It does not read the weights.
func ReadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	meta, err := readMetadata(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &Model{FileBytes: info.Size(), meta: meta}, nil
}

// GGUF value types.
const (
	typeUint8 = iota
	typeInt8
	typeUint16
	typeInt16
	typeUint32
	typeInt32
	typeFloat32
	typeBool
	typeString
	typeArray
	typeUint64
	typeInt64
	typeFloat64
)

var typeSize = map[uint32]int64{
	typeUint8: 1, typeInt8: 1, typeUint16: 2, typeInt16: 2, typeUint32: 4, typeInt32: 4,
	typeFloat32: 4, typeBool: 1, typeUint64: 8, typeInt64: 8, typeFloat64: 8,
}

const (
	maxKeys   = 1 << 16
	maxString = 1 << 24 // chat templates are long
	// Per-layer arrays are short. Longer ones hold the vocabulary and are skipped.
	maxArray = 1 << 12
)

func readMetadata(r io.Reader) (map[string]any, error) {
	g := &ggufReader{r: bufio.NewReaderSize(r, 1<<16)}
	if magic := g.bytes(4); g.err == nil && string(magic) != "GGUF" {
		return nil, errors.New("not a GGUF file")
	}
	if version := g.uint(4); g.err == nil && version != 2 && version != 3 {
		return nil, fmt.Errorf("GGUF version %d is not supported", version)
	}
	g.uint(8) // number of tensors
	keys := g.uint(8)
	if keys > maxKeys {
		return nil, fmt.Errorf("broken GGUF file: %d metadata keys", keys)
	}
	meta := map[string]any{}
	for range keys {
		key := g.string()
		value := g.value(uint32(g.uint(4)))
		if g.err != nil {
			return nil, fmt.Errorf("broken GGUF file: key %q: %w", key, g.err)
		}
		if value != nil {
			meta[key] = value
		}
	}
	return meta, g.err
}

// ggufReader reads little-endian values. After an error every read returns zero.
type ggufReader struct {
	r   *bufio.Reader
	err error
}

func (g *ggufReader) fail(format string, args ...any) {
	if g.err == nil {
		g.err = fmt.Errorf(format, args...)
	}
}

func (g *ggufReader) bytes(n uint64) []byte {
	if g.err != nil {
		return nil
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(g.r, b); err != nil {
		g.err = err
		return nil
	}
	return b
}

func (g *ggufReader) uint(size uint64) uint64 {
	var b [8]byte
	copy(b[:], g.bytes(size))
	return binary.LittleEndian.Uint64(b[:])
}

func (g *ggufReader) skip(n int64) {
	if g.err == nil {
		_, g.err = io.CopyN(io.Discard, g.r, n)
	}
}

func (g *ggufReader) string() string {
	n := g.uint(8)
	if n > maxString {
		g.fail("string of %d bytes", n)
	}
	return string(g.bytes(n))
}

func (g *ggufReader) value(kind uint32) any {
	switch kind {
	case typeString:
		return g.string()
	case typeArray:
		return g.array()
	case typeBool:
		return g.uint(1) != 0
	case typeFloat32:
		return float64(math.Float32frombits(uint32(g.uint(4))))
	case typeFloat64:
		return math.Float64frombits(g.uint(8))
	}
	size, ok := typeSize[kind]
	if !ok {
		g.fail("unknown value type %d", kind)
		return nil
	}
	// A negative number becomes a huge one, which the users of sizes reject.
	return g.uint(uint64(size))
}

// array returns nil for an array that says nothing about the model's size.
func (g *ggufReader) array() any {
	kind, n := uint32(g.uint(4)), g.uint(8)
	if kind == typeString {
		for i := uint64(0); i < n && g.err == nil; i++ {
			g.skip(int64(min(g.uint(8), math.MaxInt64)))
		}
		return nil
	}
	size, ok := typeSize[kind]
	if !ok || n > math.MaxInt64/8 {
		g.fail("array of %d values of type %d", n, kind)
		return nil
	}
	if n > maxArray || kind == typeFloat32 || kind == typeFloat64 {
		g.skip(int64(n) * size)
		return nil
	}
	if kind == typeBool {
		flags := make([]bool, n)
		for i := range flags {
			flags[i] = g.uint(1) != 0
		}
		return flags
	}
	numbers := make([]uint64, n)
	for i := range numbers {
		numbers[i] = g.uint(uint64(size))
	}
	return numbers
}

// Architecture is general.architecture, such as "qwen3moe" or "gpt-oss".
func (m *Model) Architecture() string { return m.arch() }

// ChatTemplate is tokenizer.chat_template, or "" if the file has none.
func (m *Model) ChatTemplate() string {
	s, _ := m.meta["tokenizer.chat_template"].(string)
	return s
}

// SlidingWindow reports a sliding-window or hybrid attention model, whose
// KV restore may need --swa-full (§4.3 item 3).
func (m *Model) SlidingWindow() bool { return m.get("attention.sliding_window") != nil }
