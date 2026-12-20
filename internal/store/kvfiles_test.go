package store

import (
	"database/sql"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

func primaryKey() llama.KVKey {
	return llama.KVKey{
		ModelID: "qwen3-coder-iq3xxs", LlamaCommit: "e14727229fb6b5abacc03f2e4d77e02a3f30b861", CtxSize: 16384,
		KVTypeK: "q8_0", KVTypeV: "f16", FlashAttn: false, SwaFull: false, PrefixHash: "abc",
	}
}

func TestKVFilesLookupMatchesEveryKeyField(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	if err := s.Write(ctx, addRun("r1")); err != nil {
		t.Fatal(err)
	}
	base := primaryKey()
	t0 := time.Date(2026, 12, 20, 3, 0, 0, 0, time.UTC)
	for i, f := range []llama.KVFile{
		{Name: "zone0.bin", Key: base, NTokens: 900, CreatedAt: t0},
		{Name: "r1_frame_0_t3.bin", RunID: "r1", Key: base, NTokens: 900, ByteSize: 123456, CreatedAt: t0.Add(time.Minute)},
	} {
		if err := s.AddKVFile(ctx, f); err != nil {
			t.Fatalf("%d: %v", i, err)
		}
	}
	got, ok, err := s.FindKVFile(ctx, base)
	if err != nil || !ok || got.Name != "r1_frame_0_t3.bin" || got.RunID != "r1" || got.ByteSize != 123456 || got.Key != base || !got.CreatedAt.Equal(t0.Add(time.Minute)) {
		t.Fatalf("newest: %+v %v %v", got, ok, err)
	}
	for name, mutate := range map[string]func(*llama.KVKey){
		"model":      func(k *llama.KVKey) { k.ModelID = "gpt-oss" },
		"commit":     func(k *llama.KVKey) { k.LlamaCommit = "0000000" },
		"ctx":        func(k *llama.KVKey) { k.CtxSize = 8192 },
		"k type":     func(k *llama.KVKey) { k.KVTypeK = "f16" },
		"v type":     func(k *llama.KVKey) { k.KVTypeV = "q8_0" },
		"flash attn": func(k *llama.KVKey) { k.FlashAttn = true },
		"swa full":   func(k *llama.KVKey) { k.SwaFull = true },
		"prefix":     func(k *llama.KVKey) { k.PrefixHash = "abd" },
	} {
		k := base
		mutate(&k)
		if f, ok, err := s.FindKVFile(ctx, k); ok || err != nil {
			t.Errorf("%s changed: found %+v (%v)", name, f, err)
		}
	}
	files, err := s.RunKVFiles(ctx, "r1")
	if err != nil || len(files) != 1 {
		t.Fatalf("run files %+v %v", files, err)
	}
	if err := s.RemoveKVFiles(ctx, "r1_frame_0_t3.bin"); err != nil {
		t.Fatal(err)
	}
	if got, ok, _ := s.FindKVFile(ctx, base); !ok || got.Name != "zone0.bin" {
		t.Errorf("after removing the newest: %+v", got)
	}
	// Deleting the run deletes its rows too (ON DELETE CASCADE).
	s.AddKVFile(ctx, llama.KVFile{Name: "r1_b.bin", RunID: "r1", Key: base, NTokens: 1, CreatedAt: t0})
	if err := s.Write(ctx, func(tx *sql.Tx) error { _, err := tx.Exec("DELETE FROM runs WHERE id = 'r1'"); return err }); err != nil {
		t.Fatal(err)
	}
	if files, _ := s.RunKVFiles(ctx, "r1"); len(files) != 0 {
		t.Errorf("rows left after the run was deleted: %+v", files)
	}
}
