package tuner

import "fmt"

const (
	mib = 1 << 20

	// BudgetMiB is what the model may use: MemTotal less the reserve (§4.2).
	BudgetMiB = 15745 - 1900

	maxLayers = 4096
	// Larger numbers than this are not sizes but a broken file.
	maxSize = 1 << 24
)

// KVOptions are the llama-server settings that decide the size of a KV cache
// with one slot.
type KVOptions struct {
	Ctx     int
	UBatch  int    // 0 means llama-server's default of 512
	SWAFull bool   // --swa-full
	TypeK   string // --cache-type-k; "" means q8_0
	TypeV   string // --cache-type-v; "" means q8_0
}

// cacheBytes is the size of one cached value as a fraction, from ggml's
// block sizes: q8_0 stores 32 values in 34 bytes, q4_0 32 in 18.
func cacheBytes(typ string) (num, den uint64, err error) {
	switch typ {
	case "", "q8_0":
		return 34, 32, nil
	case "f16":
		return 2, 1, nil
	case "q4_0":
		return 18, 32, nil
	}
	return 0, 0, fmt.Errorf("unknown cache type %q", typ)
}

// Fit is the memory budget of one model at one context size.
type Fit struct {
	WeightsMiB float64
	KVMiB      float64
	LeftMiB    float64 // for the compute buffers, which only loading can measure
}

// Possible is false if the model cannot fit whatever its compute buffers need.
// True means that it is worth loading, not that it fits.
func (f Fit) Possible() bool { return f.LeftMiB > 0 }

// Fit applies the arithmetic of §4.2.
func (m *Model) Fit(o KVOptions) (Fit, error) {
	if n, _ := m.meta["split.count"].(uint64); n > 1 {
		return Fit{}, fmt.Errorf("the model is split into %d files; merge them first", n)
	}
	kv, err := m.kvBytes(o)
	if err != nil {
		return Fit{}, err
	}
	f := Fit{WeightsMiB: float64(m.FileBytes) / mib, KVMiB: float64(kv) / mib}
	f.LeftMiB = BudgetMiB - f.WeightsMiB - f.KVMiB
	return f, nil
}

// kvBytes follows llama_kv_cache and llama_kv_cache_iswa in the pinned
// llama.cpp, with K and V sized by their own cache types.
func (m *Model) kvBytes(o KVOptions) (uint64, error) {
	if o.Ctx <= 0 || o.Ctx > maxSize {
		return 0, fmt.Errorf("context size %d is out of range", o.Ctx)
	}
	kNum, kDen, err := cacheBytes(o.TypeK)
	if err != nil {
		return 0, err
	}
	vNum, vDen, err := cacheBytes(o.TypeV)
	if err != nil {
		return 0, err
	}
	if o.UBatch == 0 {
		o.UBatch = 512
	}
	layers, err := m.layers()
	if err != nil {
		return 0, err
	}
	ctx := pad256(uint64(o.Ctx))
	window := ctx
	if n, ok := m.number("attention.sliding_window"); ok && !o.SWAFull {
		window = pad256(min(ctx, n+uint64(o.UBatch)))
	}
	var total uint64
	for _, l := range layers {
		cells := ctx
		if l.sliding {
			cells = window
		}
		total += l.k*cells*kNum/kDen + l.v*cells*vNum/vDen
	}
	return total, nil
}

func pad256(n uint64) uint64 { return (n + 255) / 256 * 256 }

type layer struct {
	k, v    uint64 // values cached for each token
	sliding bool
}

func (m *Model) layers() ([]layer, error) {
	blocks, ok := m.number("block_count")
	if !ok || blocks == 0 || blocks > maxLayers {
		return nil, fmt.Errorf("no usable block_count for architecture %q", m.arch())
	}
	// Layers that predict further tokens get no cache, nor do layers at the
	// end that share the cache of an earlier one.
	for _, key := range []string{"nextn_predict_layers", "attention.shared_kv_layers"} {
		n, _ := m.number(key)
		if n >= blocks {
			return nil, fmt.Errorf("%s is %d with %d layers", key, n, blocks)
		}
		blocks -= n
	}

	// A file with these keys keeps the compressed state, K only. A file of the
	// same model without them, from an older converter, keeps full K and V.
	mlaK, _ := m.number("attention.key_length_mla")
	mlaV, _ := m.number("attention.value_length_mla")
	mla := mlaK > 0 && mlaV > 0

	layers := make([]layer, blocks)
	for i := range layers {
		heads, ok := m.perLayer("attention.head_count", i)
		if !ok {
			return nil, fmt.Errorf("no attention.head_count for layer %d", i)
		}
		kvHeads, ok := m.perLayer("attention.head_count_kv", i)
		if !ok {
			kvHeads = heads
		}
		sliding := m.sliding(i)
		k, okK := m.headLength("key", sliding)
		v, okV := m.headLength("value", sliding)
		if !okK || !okV {
			width, _ := m.number("embedding_length")
			if width == 0 || heads == 0 {
				return nil, fmt.Errorf("no attention head size for layer %d", i)
			}
			if !okK {
				k = width / heads
			}
			if !okV {
				v = width / heads
			}
		}
		if mla {
			v = 0
		}
		if k > maxSize || v > maxSize || kvHeads > maxLayers {
			return nil, fmt.Errorf("attention sizes of layer %d are out of range", i)
		}
		layers[i] = layer{k: k * kvHeads, v: v * kvHeads, sliding: sliding}
	}
	return layers, nil
}

func (m *Model) headLength(name string, sliding bool) (uint64, bool) {
	if sliding {
		if n, ok := m.number("attention." + name + "_length_swa"); ok {
			return n, true
		}
	}
	return m.number("attention." + name + "_length")
}

// sliding reports whether a layer caches only its attention window. Without a
// pattern that we know, the layer counts in full, which can only overestimate.
func (m *Model) sliding(i int) bool {
	if window, _ := m.number("attention.sliding_window"); window == 0 {
		return false
	}
	switch pattern := m.get("attention.sliding_window_pattern").(type) {
	case []bool:
		return i < len(pattern) && pattern[i]
	case []uint64:
		return i < len(pattern) && pattern[i] != 0
	case nil:
		return m.arch() == "gpt-oss" && i%2 == 0 // llama.cpp has this pattern in its code
	}
	return false
}

func (m *Model) arch() string {
	s, _ := m.meta["general.architecture"].(string)
	return s
}

func (m *Model) get(key string) any { return m.meta[m.arch()+"."+key] }

func (m *Model) number(key string) (uint64, bool) {
	n, ok := m.get(key).(uint64)
	return n, ok
}

// perLayer reads a key that holds one number for all layers or one for each.
func (m *Model) perLayer(key string, i int) (uint64, bool) {
	if list, ok := m.get(key).([]uint64); ok {
		if i >= len(list) {
			return 0, false
		}
		return list[i], true
	}
	return m.number(key)
}
