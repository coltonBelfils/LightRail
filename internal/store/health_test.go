package store

import (
	"database/sql"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

func TestHealthCounts(t *testing.T) {
	s := open(t, t.TempDir()+"/state.db")
	ctx := t.Context()
	files, bytes, err := s.KVFileStats(ctx)
	if err != nil || files != 0 || bytes != 0 {
		t.Fatalf("empty: %d %d %v", files, bytes, err)
	}
	if n, err := s.QueueDepth(ctx); err != nil || n != 0 {
		t.Fatalf("empty queue: %d %v", n, err)
	}
	for _, id := range []string{"r1", "r2", "r3"} {
		if err := s.Write(ctx, addRun(id)); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.Exec(`UPDATE runs SET status = 'running' WHERE id = 'r3'`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if n, err := s.QueueDepth(ctx); err != nil || n != 2 {
		t.Errorf("queue depth %d %v, want 2", n, err)
	}
	for i, size := range []int64{1000, 2500} {
		f := llama.KVFile{Name: []string{"a.bin", "b.bin"}[i], Key: primaryKey(), NTokens: 10, ByteSize: size, CreatedAt: time.Now()}
		if err := s.AddKVFile(ctx, f); err != nil {
			t.Fatal(err)
		}
	}
	files, bytes, err = s.KVFileStats(ctx)
	if err != nil || files != 2 || bytes != 3500 {
		t.Errorf("KV stats %d %d %v, want 2 3500", files, bytes, err)
	}
}
