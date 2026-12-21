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

// The two tunings onboarding stores for each model (§4.3 item 2, user
// decision LTRL-265), as model_profiles.tuning.
const (
	TuningSpeed    = "speed"    // the fastest valid cell, as <id>-speed
	TuningAccuracy = "accuracy" // the fastest at the largest valid context, as <id>-accuracy
)

// Profile is a whole model_profiles row as onboarding writes it (§4.3):
// the fit probe's context and cache setting, the throughput search's
// Tuning and the capability checks' fields. The roles and eval_pass_rate
// are set elsewhere.
type Profile struct {
	ID, GGUFPath, LlamaCommit   string
	TuningKind                  string  // TuningSpeed or TuningAccuracy
	TotalParamsB, ActiveParamsB float64 // 0 is stored as NULL
	CtxSize                     int
	SwaFull, EvalOnly           bool
	SandboxMemMiB               int
	Tuning                      Tuning
	DraftPath                   string // "" is NULL
	// Think fields: nil for a non-thinking model (and Triggers for a
	// client_budget one).
	ThinkStartTag, ThinkEndTagsJSON, GrammarTriggersJSON, PreservedTokensJSON *string
	ClientBudget                                                              bool
	PhaseCapsJSON                                                             string // "" is NULL
	PeakRSSMiB                                                                int    // 0 is NULL
	RatesJSON                                                                 string // "" is NULL
	TunedAt                                                                   time.Time
}

// PutProfiles inserts onboarded profiles, or replaces every measured
// column of existing ones, as onboarding again after a pin move does, all
// in one transaction: onboarding writes a model's speed and accuracy
// profiles together. A replaced profile keeps its roles; its
// eval_pass_rate is cleared, since it was measured with other settings.
func (s *Store) PutProfiles(ctx context.Context, ps ...Profile) error {
	for _, p := range ps {
		if p.ID == "" || p.GGUFPath == "" || p.LlamaCommit == "" || p.CtxSize <= 0 || p.Tuning.ThreadsGen <= 0 ||
			p.Tuning.ThreadsBatch <= 0 || p.Tuning.SpecType == "" || p.TunedAt.IsZero() {
			return fmt.Errorf("profile %q: missing required fields", p.ID)
		}
		if p.TuningKind != TuningSpeed && p.TuningKind != TuningAccuracy {
			return fmt.Errorf("profile %q: tuning %q: want %q or %q", p.ID, p.TuningKind, TuningSpeed, TuningAccuracy)
		}
	}
	nullInt := func(n int) any {
		if n == 0 {
			return nil
		}
		return n
	}
	nullFloat := func(f float64) any {
		if f == 0 {
			return nil
		}
		return f
	}
	nullStr := func(s string) any {
		if s == "" {
			return nil
		}
		return s
	}
	return s.Write(ctx, func(tx *sql.Tx) error {
		for _, p := range ps {
			t := p.Tuning
			_, err := tx.ExecContext(ctx, `INSERT INTO model_profiles(id, tuning, gguf_path, llama_commit, total_params_b,
			active_params_b, ctx_size, kv_type_k, kv_type_v, flash_attn, ubatch, swa_full, eval_only, sandbox_mem_mib,
			threads_gen, threads_batch, speculative_mode, spec_ngram_mod_n_min, spec_ngram_mod_n_max, draft_gguf_path,
			think_start_tag, think_end_tags_json, grammar_triggers_json, preserved_tokens_json, client_budget,
			phase_caps_json, peak_rss_mib, avg_gen_tps, avg_prompt_tps, rates_json, tuned_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(id) DO UPDATE SET tuning = excluded.tuning, gguf_path = excluded.gguf_path,
			llama_commit = excluded.llama_commit,
			total_params_b = excluded.total_params_b, active_params_b = excluded.active_params_b,
			ctx_size = excluded.ctx_size, kv_type_k = excluded.kv_type_k, kv_type_v = excluded.kv_type_v,
			flash_attn = excluded.flash_attn, ubatch = excluded.ubatch, swa_full = excluded.swa_full,
			eval_only = excluded.eval_only, sandbox_mem_mib = excluded.sandbox_mem_mib,
			threads_gen = excluded.threads_gen, threads_batch = excluded.threads_batch,
			speculative_mode = excluded.speculative_mode, spec_ngram_mod_n_min = excluded.spec_ngram_mod_n_min,
			spec_ngram_mod_n_max = excluded.spec_ngram_mod_n_max, draft_gguf_path = excluded.draft_gguf_path,
			think_start_tag = excluded.think_start_tag, think_end_tags_json = excluded.think_end_tags_json,
			grammar_triggers_json = excluded.grammar_triggers_json, preserved_tokens_json = excluded.preserved_tokens_json,
			client_budget = excluded.client_budget, phase_caps_json = excluded.phase_caps_json,
			peak_rss_mib = excluded.peak_rss_mib, avg_gen_tps = excluded.avg_gen_tps,
			avg_prompt_tps = excluded.avg_prompt_tps, rates_json = excluded.rates_json, tuned_at = excluded.tuned_at,
			eval_pass_rate = NULL`,
				p.ID, p.TuningKind, p.GGUFPath, p.LlamaCommit, nullFloat(p.TotalParamsB), nullFloat(p.ActiveParamsB), p.CtxSize,
				t.KVTypeK, t.KVTypeV, boolInt(t.FlashAttn), t.UBatch, boolInt(p.SwaFull), boolInt(p.EvalOnly), p.SandboxMemMiB,
				t.ThreadsGen, t.ThreadsBatch, t.SpecType, nullInt(t.SpecNgramModNMin), nullInt(t.SpecNgramModNMax),
				nullStr(p.DraftPath), p.ThinkStartTag, p.ThinkEndTagsJSON, p.GrammarTriggersJSON, p.PreservedTokensJSON,
				boolInt(p.ClientBudget), nullStr(p.PhaseCapsJSON), nullInt(p.PeakRSSMiB), nullFloat(t.AvgGenTPS),
				nullFloat(t.AvgPromptTPS), nullStr(p.RatesJSON), p.TunedAt.UTC().Format(time.RFC3339))
			if err != nil {
				return fmt.Errorf("profile %q: %w", p.ID, err)
			}
		}
		return nil
	})
}

// GetProfile reads a whole profile, as lr model tune needs it. Its
// is_active and is_secondary are not part of Profile; Roles has them.
func (s *Store) GetProfile(ctx context.Context, id string) (Profile, error) {
	var p Profile
	var total, active sql.NullFloat64
	var nmin, nmax, peak sql.NullInt64
	var draft, start, ends, triggers, preserved, caps, rates sql.NullString
	var gen, prompt sql.NullFloat64
	var fa, swa, eval, cb int
	var at string
	t := &p.Tuning
	err := s.Read().QueryRowContext(ctx, `SELECT id, tuning, gguf_path, llama_commit, total_params_b, active_params_b, ctx_size,
		kv_type_k, kv_type_v, flash_attn, ubatch, swa_full, eval_only, sandbox_mem_mib, threads_gen, threads_batch,
		speculative_mode, spec_ngram_mod_n_min, spec_ngram_mod_n_max, draft_gguf_path, think_start_tag,
		think_end_tags_json, grammar_triggers_json, preserved_tokens_json, client_budget, phase_caps_json,
		peak_rss_mib, avg_gen_tps, avg_prompt_tps, rates_json, tuned_at FROM model_profiles WHERE id = ?`, id).Scan(
		&p.ID, &p.TuningKind, &p.GGUFPath, &p.LlamaCommit, &total, &active, &p.CtxSize, &t.KVTypeK, &t.KVTypeV, &fa, &t.UBatch, &swa,
		&eval, &p.SandboxMemMiB, &t.ThreadsGen, &t.ThreadsBatch, &t.SpecType, &nmin, &nmax, &draft, &start, &ends,
		&triggers, &preserved, &cb, &caps, &peak, &gen, &prompt, &rates, &at)
	if errors.Is(err, sql.ErrNoRows) {
		return p, fmt.Errorf("%q: %w", id, ErrNoProfile)
	}
	if err != nil {
		return p, err
	}
	str := func(s sql.NullString) *string {
		if !s.Valid {
			return nil
		}
		return &s.String
	}
	p.TotalParamsB, p.ActiveParamsB = total.Float64, active.Float64
	t.FlashAttn, p.SwaFull, p.EvalOnly, p.ClientBudget = fa == 1, swa == 1, eval == 1, cb == 1
	t.SpecNgramModNMin, t.SpecNgramModNMax = int(nmin.Int64), int(nmax.Int64)
	t.AvgGenTPS, t.AvgPromptTPS = gen.Float64, prompt.Float64
	p.DraftPath, p.PhaseCapsJSON, p.RatesJSON = draft.String, caps.String, rates.String
	p.ThinkStartTag, p.ThinkEndTagsJSON, p.GrammarTriggersJSON, p.PreservedTokensJSON = str(start), str(ends), str(triggers), str(preserved)
	p.PeakRSSMiB = int(peak.Int64)
	if p.TunedAt, err = time.Parse(time.RFC3339, at); err != nil {
		return p, fmt.Errorf("profile %q tuned_at %q: %w", id, at, err)
	}
	return p, nil
}
