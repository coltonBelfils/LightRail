package llama

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

// memIndex is kv_files in memory; store's tests cover the SQL.
type memIndex struct {
	mu    sync.Mutex
	files []KVFile
}

func (m *memIndex) AddKVFile(_ context.Context, f KVFile) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.files = append(m.files, f)
	return nil
}

func (m *memIndex) FindKVFile(_ context.Context, k KVKey) (KVFile, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for i := len(m.files) - 1; i >= 0; i-- {
		if m.files[i].Key == k {
			return m.files[i], true, nil
		}
	}
	return KVFile{}, false, nil
}

func (m *memIndex) RunKVFiles(_ context.Context, run string) ([]KVFile, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []KVFile
	for _, f := range m.files {
		if f.RunID == run {
			out = append(out, f)
		}
	}
	return out, nil
}

func (m *memIndex) RemoveKVFiles(_ context.Context, names ...string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.files = slices.DeleteFunc(m.files, func(f KVFile) bool { return slices.Contains(names, f.Name) })
	return nil
}

// slotFile is a slot file as llama_state_seq_save_file writes it: magic,
// version, token count, tokens, then (here) "kv" per token as the state.
func slotFile(n int) []byte {
	b := binary.LittleEndian.AppendUint32(nil, slotMagic)
	b = binary.LittleEndian.AppendUint32(b, 2)
	b = binary.LittleEndian.AppendUint32(b, uint32(n))
	for i := range n {
		b = binary.LittleEndian.AppendUint32(b, uint32(i))
	}
	return append(b, strings.Repeat("kv", n)...)
}

// slotServer is llama-server's /slots/0. Restore refuses a file that is
// not exactly a slotFile, as llama-server refuses a broken one (or, at the
// pin, crashes on a truncated one: the client checks first). misreport
// makes it restore one token less than the file holds.
func slotServer(t *testing.T, dir string, tokens *int, misreport *bool) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Filename string `json:"filename"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		path := filepath.Join(dir, in.Filename)
		switch r.URL.Query().Get("action") {
		case "save":
			b := slotFile(*tokens)
			os.WriteFile(path, b, 0o644)
			json.NewEncoder(w).Encode(map[string]any{"filename": in.Filename, "n_saved": *tokens, "n_written": len(b)})
		case "restore":
			b, err := os.ReadFile(path)
			if err != nil || len(b) < 12 {
				http.Error(w, `{"error":{"code":400,"message":"Unable to restore slot"}}`, 400)
				return
			}
			n := int(binary.LittleEndian.Uint32(b[8:]))
			if !bytes.Equal(b, slotFile(n)) {
				http.Error(w, `{"error":{"code":400,"message":"Unable to restore slot"}}`, 400)
				return
			}
			if misreport != nil && *misreport {
				n--
			}
			json.NewEncoder(w).Encode(map[string]any{"filename": in.Filename, "n_restored": n, "n_read": len(b)})
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestSlotsSaveAndRestore(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	tokens, misreport := 900, false
	idx := &memIndex{}
	s := &Slots{Client: NewClient(slotServer(t, dir, &tokens, &misreport).URL, nil), Dir: dir, Index: idx}
	key := KVKey{ModelID: "qwen", LlamaCommit: testCommit, CtxSize: 16384, KVTypeK: "q8_0", KVTypeV: "f16", PrefixHash: "p1"}

	if _, err := s.Save(ctx, "../escape.bin", "r1", key, 900); err == nil {
		t.Error("a path as the file name")
	}
	if _, err := s.Save(ctx, "r1_frame_0_t3.bin", "r1", key, 901); err == nil || len(idx.files) != 0 {
		t.Error("a save of the wrong size recorded")
	}
	f, err := s.Save(ctx, "r1_frame_0_t3.bin", "r1", key, 900)
	if err != nil {
		t.Fatal(err)
	}
	if f.ByteSize != int64(len(slotFile(900))) {
		t.Errorf("byte size %d", f.ByteSize)
	}
	if got, miss, err := s.Restore(ctx, key); err != nil || miss != MissNone || got.Name != f.Name {
		t.Fatalf("restore: %+v %q %v", got, miss, err)
	}
	other := key
	other.FlashAttn = true
	if _, miss, err := s.Restore(ctx, other); err != nil || miss != MissNoFile {
		t.Errorf("other settings: %q %v", miss, err)
	}

	// Truncated, missing, empty, or with another header: misses, found
	// before the server sees the file, and removed with their rows.
	for name, damage := range map[string]func(string){
		"truncated": func(p string) { b, _ := os.ReadFile(p); os.WriteFile(p, b[:len(b)/2], 0o644) },
		"missing":   func(p string) { os.Remove(p) },
		"empty":     func(p string) { os.WriteFile(p, nil, 0o644) },
		"no magic":  func(p string) { b := slotFile(900); b[0] = 'x'; os.WriteFile(p, b, 0o644) },
	} {
		f, err := s.Save(ctx, "r1_zone1.bin", "r1", key, 900)
		if err != nil {
			t.Fatal(err)
		}
		damage(filepath.Join(dir, f.Name))
		if _, miss, err := s.Restore(ctx, key); err != nil || miss != MissGone {
			t.Errorf("%s: %q %v", name, miss, err)
		}
		if _, err := os.Stat(filepath.Join(dir, f.Name)); !os.IsNotExist(err) || len(idx.files) != 1 {
			t.Errorf("%s: file left (%v) or %d rows", name, err, len(idx.files))
		}
	}

	// Damage the checks cannot see is refused by the server: still a miss.
	idx.files = nil
	f, _ = s.Save(ctx, "r1_bad.bin", "r1", key, 900)
	b, _ := os.ReadFile(filepath.Join(dir, f.Name))
	b[len(b)-1] = 'x'
	os.WriteFile(filepath.Join(dir, f.Name), b, 0o644)
	if _, miss, err := s.Restore(ctx, key); err != nil || miss != MissRefused || len(idx.files) != 0 {
		t.Errorf("corrupt state: %q %v", miss, err)
	}

	// A restore of another size than recorded.
	s.Save(ctx, "r1_short.bin", "r1", key, 900)
	misreport = true
	if _, miss, err := s.Restore(ctx, key); err != nil || miss != MissWrongSize {
		t.Errorf("wrong size: %q %v", miss, err)
	}
	misreport = false

	// An unreachable server is an error, not a miss.
	s.Save(ctx, "r1_ok.bin", "r1", key, 900)
	down := &Slots{Client: NewClient("http://127.0.0.1:1", nil), Dir: dir, Index: idx}
	if _, _, err := down.Restore(ctx, key); err == nil {
		t.Error("unreachable server: no error")
	}
}

func TestSlotsRemoveRun(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	tokens := 10
	idx := &memIndex{}
	s := &Slots{Client: NewClient(slotServer(t, dir, &tokens, nil).URL, nil), Dir: dir, Index: idx}
	key := KVKey{ModelID: "qwen", PrefixHash: "p"}
	for _, f := range []struct{ name, run string }{{"r1_a.bin", "r1"}, {"r1_b.bin", "r1"}, {"r2_a.bin", "r2"}, {"zone0.bin", ""}} {
		if _, err := s.Save(ctx, f.name, f.run, key, 10); err != nil {
			t.Fatal(err)
		}
	}
	os.Remove(filepath.Join(dir, "r1_b.bin")) // already gone is fine
	if err := s.RemoveRun(ctx, "r1"); err != nil {
		t.Fatal(err)
	}
	left, _ := filepath.Glob(filepath.Join(dir, "*.bin"))
	for i := range left {
		left[i] = filepath.Base(left[i])
	}
	slices.Sort(left)
	if !slices.Equal(left, []string{"r2_a.bin", "zone0.bin"}) || len(idx.files) != 2 {
		t.Errorf("files %v, rows %+v", left, idx.files)
	}
	if err := s.RemoveRun(ctx, ""); err == nil {
		t.Error("RemoveRun of no run")
	}
}
