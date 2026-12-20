package store

import (
	"context"
	"database/sql"
	"errors"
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
