package store

import (
	"maps"
	"path/filepath"
	"testing"
)

func TestQueuePauses(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state.db")
	s := open(t, path)
	ctx := t.Context()
	if err := s.PauseQueue(ctx, PauseLlamaCrash, "3 crashes"); err != nil {
		t.Fatal(err)
	}
	if err := s.PauseQueue(ctx, PauseManual, "by hand"); err != nil {
		t.Fatal(err)
	}
	if err := s.PauseQueue(ctx, PauseLlamaCrash, "4 crashes"); err != nil {
		t.Fatal(err)
	}
	if err := s.PauseQueue(ctx, "Bad Reason", ""); err == nil {
		t.Error("bad reason accepted")
	}
	got, err := s.QueuePauses(ctx)
	if err != nil || !maps.Equal(got, map[string]string{"llama_crash": "4 crashes", "manual": "by hand"}) {
		t.Fatalf("%v %v", got, err)
	}
	// Pauses survive a restart.
	s.Close()
	s = open(t, path)
	if err := s.ResumeQueue(ctx, PauseManual); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.QueuePauses(ctx); !maps.Equal(got, map[string]string{"llama_crash": "4 crashes"}) {
		t.Errorf("after resuming manual: %v", got)
	}
	s.PauseQueue(ctx, PauseMaintenance, "upgrade")
	if err := s.ResumeQueue(ctx, ""); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.QueuePauses(ctx); len(got) != 0 {
		t.Errorf("after resuming all: %v", got)
	}
}
