package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"time"
)

// ServerProfile is the part of a model profile that decides how
// llama-server starts (§4.1, §10 model_profiles).
type ServerProfile struct {
	ID               string
	GGUFPath         string
	LlamaCommit      string
	CtxSize          int
	KVTypeK, KVTypeV string
	FlashAttn        bool
	UBatch           int
	SwaFull          bool
	ThreadsGen       int
	ThreadsBatch     int
	SpecType         string
	SpecNgramModNMin int // 0: the build's default
	SpecNgramModNMax int
	DraftPath        string
}

// ActiveProfile returns the primary model's profile (is_active), or false
// when none is active yet.
func (s *Store) ActiveProfile(ctx context.Context) (ServerProfile, bool, error) {
	var p ServerProfile
	var fa, swa int
	var nmin, nmax sql.NullInt64
	var draft sql.NullString
	err := s.Read().QueryRowContext(ctx, `SELECT id, gguf_path, llama_commit, ctx_size, kv_type_k, kv_type_v, flash_attn,
		ubatch, swa_full, threads_gen, threads_batch, speculative_mode, spec_ngram_mod_n_min, spec_ngram_mod_n_max,
		draft_gguf_path FROM model_profiles WHERE is_active = 1`).Scan(&p.ID, &p.GGUFPath, &p.LlamaCommit, &p.CtxSize,
		&p.KVTypeK, &p.KVTypeV, &fa, &p.UBatch, &swa, &p.ThreadsGen, &p.ThreadsBatch, &p.SpecType, &nmin, &nmax, &draft)
	if errors.Is(err, sql.ErrNoRows) {
		return ServerProfile{}, false, nil
	}
	if err != nil {
		return ServerProfile{}, false, err
	}
	p.FlashAttn, p.SwaFull = fa == 1, swa == 1
	p.SpecNgramModNMin, p.SpecNgramModNMax = int(nmin.Int64), int(nmax.Int64)
	p.DraftPath = draft.String
	return p, true, nil
}

// Tuning is what the throughput search (§4.3 item 2) writes into a
// profile; tuner.TuneResult.Tuning has the same fields.
type Tuning struct {
	ThreadsGen, ThreadsBatch int
	KVTypeK, KVTypeV         string
	FlashAttn                bool
	UBatch                   int
	SpecType                 string
	SpecNgramModNMin         int // 0 is stored as NULL: the build's default
	SpecNgramModNMax         int
	AvgGenTPS, AvgPromptTPS  float64
}

// ErrNoProfileRow is returned by UpdateTuning for an unknown profile.
var ErrNoProfileRow = errors.New("no such model profile")

// UpdateTuning stores the chosen settings and heat-soaked rates and sets
// tuned_at.
func (s *Store) UpdateTuning(ctx context.Context, id string, t Tuning, at time.Time) error {
	nullInt := func(n int) any {
		if n == 0 {
			return nil
		}
		return n
	}
	return s.Write(ctx, func(tx *sql.Tx) error {
		res, err := tx.ExecContext(ctx, `UPDATE model_profiles SET threads_gen = ?, threads_batch = ?, kv_type_k = ?,
			kv_type_v = ?, flash_attn = ?, ubatch = ?, speculative_mode = ?, spec_ngram_mod_n_min = ?,
			spec_ngram_mod_n_max = ?, avg_gen_tps = ?, avg_prompt_tps = ?, tuned_at = ? WHERE id = ?`,
			t.ThreadsGen, t.ThreadsBatch, t.KVTypeK, t.KVTypeV, boolInt(t.FlashAttn), t.UBatch, t.SpecType,
			nullInt(t.SpecNgramModNMin), nullInt(t.SpecNgramModNMax), t.AvgGenTPS, t.AvgPromptTPS,
			at.UTC().Format(time.RFC3339), id)
		if err != nil {
			return err
		}
		if n, _ := res.RowsAffected(); n == 0 {
			return fmt.Errorf("%q: %w", id, ErrNoProfileRow)
		}
		return nil
	})
}
