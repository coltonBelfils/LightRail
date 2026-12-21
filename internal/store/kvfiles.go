package store

import (
	"context"
	"database/sql"
	"errors"
	"strings"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// kv_files (§10) as llama.KVIndex.
var _ llama.KVIndex = (*Store)(nil)

func nullString(s string) any {
	if s == "" {
		return nil
	}
	return s
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// AddKVFile records a saved KV file.
func (s *Store) AddKVFile(ctx context.Context, f llama.KVFile) error {
	k := f.Key
	return s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.ExecContext(ctx, `INSERT INTO kv_files(path, run_id, model_id, llama_commit, ctx_size, kv_type_k, kv_type_v,
			flash_attn, swa_full, prefix_hash, n_tokens, byte_size, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			f.Name, nullString(f.RunID), k.ModelID, k.LlamaCommit, k.CtxSize, k.KVTypeK, k.KVTypeV,
			boolInt(k.FlashAttn), boolInt(k.SwaFull), k.PrefixHash, f.NTokens, f.ByteSize, f.CreatedAt.UTC().Format(time.RFC3339Nano))
		return err
	})
}

const kvColumns = `path, coalesce(run_id, ''), model_id, llama_commit, ctx_size, kv_type_k, kv_type_v, flash_attn, swa_full,
	prefix_hash, n_tokens, byte_size, created_at`

func scanKVFile(row interface{ Scan(...any) error }) (llama.KVFile, error) {
	var f llama.KVFile
	var fa, swa int
	var created string
	err := row.Scan(&f.Name, &f.RunID, &f.Key.ModelID, &f.Key.LlamaCommit, &f.Key.CtxSize, &f.Key.KVTypeK, &f.Key.KVTypeV,
		&fa, &swa, &f.Key.PrefixHash, &f.NTokens, &f.ByteSize, &created)
	if err != nil {
		return f, err
	}
	f.Key.FlashAttn, f.Key.SwaFull = fa != 0, swa != 0
	f.CreatedAt, err = time.Parse(time.RFC3339Nano, created)
	return f, err
}

// FindKVFile returns the newest file whose key matches in every field.
func (s *Store) FindKVFile(ctx context.Context, k llama.KVKey) (llama.KVFile, bool, error) {
	row := s.Read().QueryRowContext(ctx, `SELECT `+kvColumns+` FROM kv_files
		WHERE model_id = ? AND llama_commit = ? AND ctx_size = ? AND kv_type_k = ? AND kv_type_v = ?
		AND flash_attn = ? AND swa_full = ? AND prefix_hash = ?
		ORDER BY created_at DESC, path DESC LIMIT 1`,
		k.ModelID, k.LlamaCommit, k.CtxSize, k.KVTypeK, k.KVTypeV, boolInt(k.FlashAttn), boolInt(k.SwaFull), k.PrefixHash)
	f, err := scanKVFile(row)
	if errors.Is(err, sql.ErrNoRows) {
		return llama.KVFile{}, false, nil
	}
	return f, err == nil, err
}

// RunKVFiles returns a run's KV files.
func (s *Store) RunKVFiles(ctx context.Context, runID string) ([]llama.KVFile, error) {
	rows, err := s.Read().QueryContext(ctx, `SELECT `+kvColumns+` FROM kv_files WHERE run_id = ? ORDER BY path`, runID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []llama.KVFile
	for rows.Next() {
		f, err := scanKVFile(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, rows.Err()
}

// RemoveKVFiles deletes the rows of the named files.
func (s *Store) RemoveKVFiles(ctx context.Context, names ...string) error {
	if len(names) == 0 {
		return nil
	}
	args := make([]any, len(names))
	for i, n := range names {
		args[i] = n
	}
	return s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.ExecContext(ctx, `DELETE FROM kv_files WHERE path IN (?`+strings.Repeat(", ?", len(names)-1)+`)`, args...)
		return err
	})
}
