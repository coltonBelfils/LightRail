package store

import (
	"database/sql"
	"testing"
)

const insertProfile = `INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, kv_type_k, kv_type_v, flash_attn,
	ubatch, swa_full, threads_gen, threads_batch, speculative_mode, spec_ngram_mod_n_min, spec_ngram_mod_n_max,
	draft_gguf_path, is_active, tuned_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-20T00:00:00Z')`

func TestActiveProfile(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	if _, ok, err := s.ActiveProfile(ctx); ok || err != nil {
		t.Fatalf("empty: %v %v", ok, err)
	}
	if err := s.Write(ctx, func(tx *sql.Tx) error {
		if _, err := tx.Exec(insertProfile, "gpt-oss-20b", "/m/gpt-oss.gguf", "e14727229", 16384, "q8_0", "q8_0", 1,
			512, 0, 8, 8, "ngram-mod", 8, 16, nil, 0); err != nil {
			return err
		}
		_, err := tx.Exec(insertProfile, "qwen3-coder", "/m/qwen.gguf", "e14727229", 16384, "q8_0", "f16", 0,
			128, 0, 8, 8, "none", nil, nil, nil, 1)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	p, ok, err := s.ActiveProfile(ctx)
	want := ServerProfile{ID: "qwen3-coder", GGUFPath: "/m/qwen.gguf", LlamaCommit: "e14727229", CtxSize: 16384,
		KVTypeK: "q8_0", KVTypeV: "f16", UBatch: 128, ThreadsGen: 8, ThreadsBatch: 8, SpecType: "none"}
	if !ok || err != nil || p != want {
		t.Fatalf("got %+v %v %v\nwant %+v", p, ok, err, want)
	}
	if err := s.Write(ctx, func(tx *sql.Tx) error {
		if _, err := tx.Exec(`UPDATE model_profiles SET is_active = 0`); err != nil {
			return err
		}
		_, err := tx.Exec(`UPDATE model_profiles SET is_active = 1 WHERE id = 'gpt-oss-20b'`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	p, ok, err = s.ActiveProfile(ctx)
	if !ok || err != nil || p.ID != "gpt-oss-20b" || !p.FlashAttn || p.SpecType != "ngram-mod" || p.SpecNgramModNMin != 8 || p.SpecNgramModNMax != 16 {
		t.Fatalf("gpt-oss: %+v %v %v", p, ok, err)
	}
}
