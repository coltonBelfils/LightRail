package llama

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"time"
)

// Slot save and restore (§4.1 item 2): slot 0's KV state goes to a file in
// --slot-save-path, so a long prefill is read back from NVMe instead of
// computed again. A file restores only into a server with the same model,
// build and cache settings, so every file is recorded in kv_files with
// those as its key.

// KVKey is what a KV file must match to be restored.
type KVKey struct {
	ModelID     string
	LlamaCommit string
	CtxSize     int
	KVTypeK     string
	KVTypeV     string
	FlashAttn   bool
	SwaFull     bool
	PrefixHash  string // hash of the token prefix the file holds
}

// KVFile is one kv_files row.
type KVFile struct {
	Name      string // the file's name in the slot directory, the row's path
	RunID     string // "" for a model's Zone 0 file
	Key       KVKey
	NTokens   int
	ByteSize  int64 // as written; checked before every restore
	CreatedAt time.Time
}

// KVIndex is kv_files; store.Store implements it.
type KVIndex interface {
	AddKVFile(ctx context.Context, f KVFile) error
	// FindKVFile returns the newest file whose key matches in every field.
	FindKVFile(ctx context.Context, key KVKey) (KVFile, bool, error)
	RunKVFiles(ctx context.Context, runID string) ([]KVFile, error)
	RemoveKVFiles(ctx context.Context, names ...string) error
}

// Slots saves and restores slot 0 and keeps kv_files in step with the
// files.
type Slots struct {
	Client *Client
	Dir    string // llama-server's --slot-save-path
	Index  KVIndex
}

// slotNameRE is what llama-server accepts as a slot file name: no path.
var slotNameRE = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,200}\.bin$`)

// SlotResult is the reply to POST /slots/0?action=save or restore.
type SlotResult struct {
	Filename  string `json:"filename"`
	NSaved    int    `json:"n_saved"`
	NWritten  int64  `json:"n_written"`
	NRestored int    `json:"n_restored"`
	NRead     int64  `json:"n_read"`
	Timings   struct {
		SaveMS    float64 `json:"save_ms"`
		RestoreMS float64 `json:"restore_ms"`
	} `json:"timings"`
}

func (c *Client) slot(ctx context.Context, action, name string) (SlotResult, error) {
	var out SlotResult
	resp, err := c.do(ctx, http.MethodPost, "/slots/0?action="+action, map[string]any{"filename": name})
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return out, fmt.Errorf("llama-server /slots %s: %w", action, err)
	}
	return out, nil
}

// Save writes slot 0, which holds nTokens tokens, to name and records it.
// The file is synced before its row is committed, so a row never names a
// file that a crash could lose (§8.4).
func (s *Slots) Save(ctx context.Context, name, runID string, key KVKey, nTokens int) (KVFile, error) {
	if !slotNameRE.MatchString(name) {
		return KVFile{}, fmt.Errorf("slot file name %q", name)
	}
	res, err := s.Client.slot(ctx, "save", name)
	if err != nil {
		return KVFile{}, err
	}
	if res.NSaved != nTokens {
		return KVFile{}, fmt.Errorf("slot save %s: %d tokens saved, the prompt has %d", name, res.NSaved, nTokens)
	}
	path := filepath.Join(s.Dir, name)
	if err := syncFile(path); err != nil {
		return KVFile{}, err
	}
	if err := checkSlotFile(path, res.NWritten); err != nil {
		return KVFile{}, fmt.Errorf("slot save %s: %w", name, err)
	}
	f := KVFile{Name: name, RunID: runID, Key: key, NTokens: nTokens, ByteSize: res.NWritten, CreatedAt: time.Now().UTC()}
	if err := s.Index.AddKVFile(ctx, f); err != nil {
		return KVFile{}, err
	}
	return f, nil
}

func syncFile(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := f.Sync(); err != nil {
		return err
	}
	d, err := os.Open(filepath.Dir(path))
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}

// slotMagic starts every slot file ('ggsq', then a version: 4 at the pin,
// whose token layout is the server's own, so only the magic is checked).
const slotMagic = 0x67677371

// checkSlotFile checks a slot file's size and magic before llama-server
// reads it: at the pin, restoring a truncated file crashes the server.
func checkSlotFile(path string, size int64) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if info.Size() != size {
		return fmt.Errorf("%d bytes, %d written", info.Size(), size)
	}
	var head [4]byte
	if _, err := io.ReadFull(f, head[:]); err != nil {
		return fmt.Errorf("header: %w", err)
	}
	if m := binary.LittleEndian.Uint32(head[:]); m != slotMagic {
		return fmt.Errorf("magic %#x", m)
	}
	return nil
}

// Miss says why Restore found nothing to use.
type Miss string

const (
	MissNone      Miss = ""           // restored
	MissNoFile    Miss = "no_file"    // no row matches the key
	MissGone      Miss = "gone"       // the row's file is missing, truncated or damaged
	MissRefused   Miss = "refused"    // llama-server could not load the file
	MissWrongSize Miss = "wrong_size" // it restored a different number of tokens
)

// Restore loads the newest file matching key into slot 0. A file that is
// missing, truncated, damaged, refused or the wrong size is a miss, not an
// error: the caller prefills from scratch, and the bad file and its row are
// removed. Size and header are checked first, because the pinned
// llama-server crashes on a truncated file.
// Errors are for a server or database that cannot be reached.
func (s *Slots) Restore(ctx context.Context, key KVKey) (KVFile, Miss, error) {
	f, ok, err := s.Index.FindKVFile(ctx, key)
	if err != nil {
		return KVFile{}, MissNoFile, err
	}
	if !ok {
		return KVFile{}, MissNoFile, nil
	}
	if err := checkSlotFile(filepath.Join(s.Dir, f.Name), f.ByteSize); err != nil {
		return f, MissGone, s.forget(ctx, f)
	}
	res, err := s.Client.slot(ctx, "restore", f.Name)
	var se *StatusError
	switch {
	case errors.As(err, &se):
		return f, MissRefused, s.forget(ctx, f)
	case err != nil:
		return f, MissNoFile, err
	case res.NRestored != f.NTokens:
		return f, MissWrongSize, s.forget(ctx, f)
	}
	return f, MissNone, nil
}

// forget removes a bad file and its row.
func (s *Slots) forget(ctx context.Context, f KVFile) error {
	if err := os.Remove(filepath.Join(s.Dir, f.Name)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return s.Index.RemoveKVFiles(ctx, f.Name)
}

// RemoveRun deletes a run's KV files and their rows, when the run ends or
// is deleted (§5.2).
func (s *Slots) RemoveRun(ctx context.Context, runID string) error {
	if runID == "" {
		return errors.New("RemoveRun: no run")
	}
	files, err := s.Index.RunKVFiles(ctx, runID)
	if err != nil {
		return err
	}
	names := make([]string, 0, len(files))
	for _, f := range files {
		if err := os.Remove(filepath.Join(s.Dir, f.Name)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		names = append(names, f.Name)
	}
	return s.Index.RemoveKVFiles(ctx, names...)
}
