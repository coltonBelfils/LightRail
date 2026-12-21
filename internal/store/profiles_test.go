package store

import (
	"database/sql"
	"errors"
	"testing"
	"time"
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

func TestUpdateTuning(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	if err := s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.Exec(insertProfile, "gpt-oss-20b", "/m/gpt-oss.gguf", "e14727229", 16384, "q8_0", "q8_0", 1,
			512, 0, 8, 8, "none", nil, nil, nil, 1)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	at := time.Date(2026, 12, 20, 12, 0, 0, 0, time.UTC)
	tu := Tuning{ThreadsGen: 6, ThreadsBatch: 8, KVTypeK: "q8_0", KVTypeV: "q8_0", FlashAttn: true, UBatch: 256,
		SpecType: "ngram-mod", SpecNgramModNMin: 8, SpecNgramModNMax: 16, AvgGenTPS: 9.5, AvgPromptTPS: 41.2}
	if err := s.UpdateTuning(ctx, "gpt-oss-20b", tu, at); err != nil {
		t.Fatal(err)
	}
	p, _, err := s.ActiveProfile(ctx)
	if err != nil || p.ThreadsGen != 6 || p.UBatch != 256 || p.SpecType != "ngram-mod" || p.SpecNgramModNMin != 8 || p.SpecNgramModNMax != 16 {
		t.Fatalf("after tuning: %+v %v", p, err)
	}
	var gen, prompt float64
	var tuned string
	s.Read().QueryRow(`SELECT avg_gen_tps, avg_prompt_tps, tuned_at FROM model_profiles`).Scan(&gen, &prompt, &tuned)
	if gen != 9.5 || prompt != 41.2 || tuned != "2026-12-20T12:00:00Z" {
		t.Errorf("rates %v %v, tuned_at %q", gen, prompt, tuned)
	}
	// Back to none: the draft lengths become NULL.
	tu.SpecType, tu.SpecNgramModNMin, tu.SpecNgramModNMax = "none", 0, 0
	s.UpdateTuning(ctx, "gpt-oss-20b", tu, at)
	var nmin sql.NullInt64
	s.Read().QueryRow(`SELECT spec_ngram_mod_n_min FROM model_profiles`).Scan(&nmin)
	if nmin.Valid {
		t.Errorf("n_min %v, want NULL", nmin)
	}
	if err := s.UpdateTuning(ctx, "nope", tu, at); !errors.Is(err, ErrNoProfileRow) {
		t.Errorf("unknown profile: %v", err)
	}
}

func TestPutProfile(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	str := func(s string) *string { return &s }
	at := time.Date(2026, 12, 20, 9, 0, 0, 0, time.UTC)
	p := Profile{ID: "gpt-oss-20b", TuningKind: TuningAccuracy, GGUFPath: "/m/gpt-oss.gguf", LlamaCommit: "e14727229", TotalParamsB: 20.9,
		ActiveParamsB: 3.6, CtxSize: 16384, SandboxMemMiB: 768,
		Tuning: Tuning{ThreadsGen: 8, ThreadsBatch: 8, KVTypeK: "q8_0", KVTypeV: "q8_0", FlashAttn: true, UBatch: 512,
			SpecType: "ngram-mod", SpecNgramModNMin: 8, SpecNgramModNMax: 16, AvgGenTPS: 5.7, AvgPromptTPS: 17.9},
		ThinkStartTag:       str("<|channel|>analysis<|message|>"),
		ThinkEndTagsJSON:    str(`["<|end|><|start|>assistant<|channel|>final<|message|>","<|constrain|>"]`),
		GrammarTriggersJSON: str(`[{"type":1,"value":"<|channel|>final<|message|>"},{"type":1,"value":"<|constrain|>"}]`),
		PreservedTokensJSON: str(`["<|start|>","<|end|>","<|channel|>","<|message|>","<|constrain|>"]`),
		PhaseCapsJSON:       `{"max_act_turns":10}`, PeakRSSMiB: 13609, TunedAt: at}
	if err := s.PutProfiles(ctx, p); err != nil {
		t.Fatal(err)
	}
	if err := s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.Exec(`UPDATE model_profiles SET is_secondary = 1, eval_pass_rate = 0.75 WHERE id = 'gpt-oss-20b'`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	type row struct {
		start, triggers, caps sql.NullString
		nmin                  sql.NullInt64
		total                 sql.NullFloat64
		rate                  sql.NullFloat64
		fa, cb, sec, ctx      int
		at                    string
	}
	get := func() row {
		var r row
		if err := s.Read().QueryRowContext(ctx, `SELECT think_start_tag, grammar_triggers_json, phase_caps_json,
			spec_ngram_mod_n_min, total_params_b, eval_pass_rate, flash_attn, client_budget, is_secondary, ctx_size, tuned_at
			FROM model_profiles WHERE id = 'gpt-oss-20b'`).Scan(&r.start, &r.triggers, &r.caps, &r.nmin, &r.total,
			&r.rate, &r.fa, &r.cb, &r.sec, &r.ctx, &r.at); err != nil {
			t.Fatal(err)
		}
		return r
	}
	r := get()
	if r.start.String != *p.ThinkStartTag || r.triggers.String != *p.GrammarTriggersJSON || r.caps.String != p.PhaseCapsJSON ||
		r.nmin.Int64 != 8 || r.total.Float64 != 20.9 || r.fa != 1 || r.cb != 0 || r.at != "2026-12-20T09:00:00Z" {
		t.Fatalf("row %+v", r)
	}

	// Onboarding again replaces the measured columns, keeps the role and
	// clears the old eval rate; nil think fields are NULL.
	p.CtxSize, p.ThinkStartTag, p.GrammarTriggersJSON, p.ClientBudget = 12288, nil, nil, true
	p.Tuning.SpecType, p.Tuning.SpecNgramModNMin, p.Tuning.SpecNgramModNMax = "none", 0, 0
	if err := s.PutProfiles(ctx, p); err != nil {
		t.Fatal(err)
	}
	r = get()
	if r.start.Valid || r.triggers.Valid || r.nmin.Valid || r.rate.Valid || r.sec != 1 || r.ctx != 12288 || r.cb != 1 {
		t.Fatalf("replaced row %+v", r)
	}

	got, err := s.GetProfile(ctx, "gpt-oss-20b")
	if err != nil {
		t.Fatal(err)
	}
	if got.ID != p.ID || got.TuningKind != TuningAccuracy || got.CtxSize != 12288 || got.ThinkStartTag != nil || !got.ClientBudget || got.Tuning.SpecType != "none" ||
		got.Tuning.UBatch != 512 || !got.Tuning.FlashAttn || *got.ThinkEndTagsJSON != *p.ThinkEndTagsJSON || got.PeakRSSMiB != 13609 ||
		got.TotalParamsB != 20.9 || !got.TunedAt.Equal(at) || got.PhaseCapsJSON != p.PhaseCapsJSON {
		t.Errorf("GetProfile %+v", got)
	}
	if _, err := s.GetProfile(ctx, "nope"); !errors.Is(err, ErrNoProfile) {
		t.Errorf("unknown profile: %v", err)
	}

	if err := s.PutProfiles(ctx, Profile{ID: "x"}); err == nil {
		t.Error("an incomplete profile was stored")
	}
}

// Onboarding writes a model's two tunings together (§4.3 item 2, LTRL-265):
// both rows or neither, each with its own tuning.
func TestPutProfilesBothTunings(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	at := time.Date(2026, 12, 21, 9, 0, 0, 0, time.UTC)
	mk := func(id, kind string, ctxSize int, fa bool) Profile {
		return Profile{ID: id, TuningKind: kind, GGUFPath: "/m/qwen.gguf", LlamaCommit: "e14727229", CtxSize: ctxSize,
			SandboxMemMiB: 768, Tuning: Tuning{ThreadsGen: 8, ThreadsBatch: 8, KVTypeK: "q8_0", KVTypeV: "f16",
				FlashAttn: fa, UBatch: 256, SpecType: "none"}, TunedAt: at}
	}
	speed := mk("qwen-speed", TuningSpeed, 16384, false)
	accuracy := mk("qwen-accuracy", TuningAccuracy, 24576, true)
	if err := s.PutProfiles(ctx, speed, accuracy); err != nil {
		t.Fatal(err)
	}
	rs, err := s.Roles(ctx)
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]ProfileRole{}
	for _, r := range rs {
		got[r.ID] = r
	}
	if len(got) != 2 || got["qwen-speed"].Tuning != TuningSpeed || got["qwen-speed"].CtxSize != 16384 ||
		got["qwen-accuracy"].Tuning != TuningAccuracy || got["qwen-accuracy"].CtxSize != 24576 {
		t.Fatalf("roles %+v", rs)
	}

	// A bad second profile stores neither.
	if err := s.PutProfiles(ctx, mk("glm-speed", TuningSpeed, 16384, false), mk("glm-accuracy", "", 16384, false)); err == nil {
		t.Error("a profile without a tuning was stored")
	}
	if _, err := s.GetProfile(ctx, "glm-speed"); !errors.Is(err, ErrNoProfile) {
		t.Errorf("glm-speed after a refused pair: %v", err)
	}
	// The column's CHECK holds without the Go check too.
	if err := s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.Exec(`UPDATE model_profiles SET tuning = 'fast' WHERE id = 'qwen-speed'`)
		return err
	}); err == nil {
		t.Error("tuning 'fast' was stored")
	}
	// A row written without one is a speed tuning.
	if err := s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.Exec(`INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, threads_gen, threads_batch,
			speculative_mode, tuned_at) VALUES ('old', '/m.gguf', 'e14727229', 16384, 8, 8, 'none', '2026-12-21T09:00:00Z')`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if p, err := s.GetProfile(ctx, "old"); err != nil || p.TuningKind != TuningSpeed {
		t.Errorf("default tuning: %+v %v", p.TuningKind, err)
	}
}
