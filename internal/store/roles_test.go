package store

import (
	"database/sql"
	"errors"
	"reflect"
	"testing"
)

func TestSecondaryRole(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	add := func(id string, evalOnly, active int) {
		t.Helper()
		if err := s.Write(ctx, func(tx *sql.Tx) error {
			_, err := tx.Exec(`INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, threads_gen, threads_batch,
				speculative_mode, eval_only, is_active, tuned_at) VALUES (?, '/m.gguf', 'e14727229', ?, 8, 8, 'none', ?, ?, 'now')`,
				id, map[int]int{0: 16384, 1: 4096}[evalOnly], evalOnly, active)
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
	add("qwen3-coder", 0, 1)
	add("gpt-oss-20b", 0, 0)
	add("deepseek-lite", 0, 0)
	add("ling-coder-lite", 1, 0)

	roles := func() map[string]string {
		t.Helper()
		rs, err := s.Roles(ctx)
		if err != nil {
			t.Fatal(err)
		}
		out := map[string]string{}
		for _, r := range rs {
			switch {
			case r.Primary:
				out[r.ID] = "primary"
			case r.Secondary:
				out[r.ID] = "secondary"
			case r.EvalOnly:
				out[r.ID] = "eval_only"
			default:
				out[r.ID] = ""
			}
		}
		return out
	}

	if err := s.SetSecondary(ctx, "gpt-oss-20b"); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"qwen3-coder": "primary", "gpt-oss-20b": "secondary", "deepseek-lite": "", "ling-coder-lite": "eval_only"}
	if got := roles(); !reflect.DeepEqual(got, want) {
		t.Fatalf("roles %v, want %v", got, want)
	}
	// Setting it again is harmless.
	if err := s.SetSecondary(ctx, "gpt-oss-20b"); err != nil {
		t.Fatal(err)
	}
	// The flag moves.
	if err := s.SetSecondary(ctx, "deepseek-lite"); err != nil {
		t.Fatal(err)
	}
	want["gpt-oss-20b"], want["deepseek-lite"] = "", "secondary"
	if got := roles(); !reflect.DeepEqual(got, want) {
		t.Fatalf("after moving: %v, want %v", got, want)
	}

	for id, wantErr := range map[string]error{
		"ling-coder-lite": ErrEvalOnly,
		"qwen3-coder":     ErrIsPrimary,
		"no-such-model":   ErrNoProfile,
	} {
		err := s.SetSecondary(ctx, id)
		if !errors.Is(err, wantErr) {
			t.Errorf("SetSecondary(%s) = %v, want %v", id, err, wantErr)
		}
	}
	if got := roles(); !reflect.DeepEqual(got, want) {
		t.Fatalf("a refusal changed the roles: %v", got)
	}

	rs, _ := s.Roles(ctx)
	if rs[0].ID != "qwen3-coder" || rs[1].ID != "deepseek-lite" {
		t.Errorf("order %v: want the primary, then the secondary", rs)
	}

	if err := s.ClearSecondary(ctx); err != nil {
		t.Fatal(err)
	}
	if got := roles()["deepseek-lite"]; got != "" {
		t.Errorf("after clear: %q", got)
	}
}

func TestPrimaryRole(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	for _, p := range []struct {
		id         string
		eval, prim int
	}{{"qwen3-coder", 0, 1}, {"gpt-oss-20b", 0, 0}, {"deepseek-lite", 0, 0}, {"ling-coder-lite", 1, 0}} {
		if err := s.Write(ctx, func(tx *sql.Tx) error {
			_, err := tx.Exec(`INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, threads_gen, threads_batch,
				speculative_mode, eval_only, is_active, tuned_at) VALUES (?, '/m.gguf', 'e14727229', 16384, 8, 8, 'none', ?, ?, 'now')`,
				p.id, p.eval, p.prim)
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.SetSecondary(ctx, "gpt-oss-20b"); err != nil {
		t.Fatal(err)
	}
	for id, want := range map[string]error{"nope": ErrNoProfile, "ling-coder-lite": ErrEvalOnly, "gpt-oss-20b": ErrIsSecondary} {
		if err := s.SetPrimary(ctx, id); !errors.Is(err, want) {
			t.Errorf("SetPrimary(%s): %v, want %v", id, err, want)
		}
	}
	if err := s.SetPrimary(ctx, "deepseek-lite"); err != nil {
		t.Fatal(err)
	}
	rs, err := s.Roles(ctx)
	if err != nil || rs[0].ID != "deepseek-lite" || !rs[0].Primary || rs[1].ID != "gpt-oss-20b" || !rs[1].Secondary {
		t.Fatalf("roles %+v %v", rs, err)
	}
	for _, r := range rs[2:] {
		if r.Primary || r.Secondary {
			t.Errorf("%+v", r)
		}
	}
	p, ok, err := s.ActiveProfile(ctx)
	if !ok || err != nil || p.ID != "deepseek-lite" {
		t.Fatalf("active %+v %v %v", p, ok, err)
	}
}
