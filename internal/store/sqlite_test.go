package store

import (
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func open(t *testing.T, path string) *Store {
	t.Helper()
	s, err := Open(t.Context(), path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func conn(t *testing.T, db *sql.DB) *sql.Conn {
	t.Helper()
	c, err := db.Conn(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func addRun(id string) func(*sql.Tx) error {
	return func(tx *sql.Tx) error {
		_, err := tx.Exec(insertRun, id, nil, "queued")
		return err
	}
}

func countRuns(t *testing.T, s *Store) int {
	t.Helper()
	var n int
	if err := s.Read().QueryRowContext(t.Context(), "SELECT count(*) FROM runs").Scan(&n); err != nil {
		t.Fatal(err)
	}
	return n
}

func TestPragmasOnEveryConnection(t *testing.T) {
	// The name has characters that mean something in a URL.
	s := open(t, filepath.Join(t.TempDir(), "state 100%?#.db"))
	if s.writer.Stats().MaxOpenConnections != 1 || s.readers.Stats().MaxOpenConnections != 2 {
		t.Fatal("want 1 writer and 2 readers")
	}
	// Held at the same time, so these are all the connections there can be.
	conns := map[string]*sql.Conn{"writer": conn(t, s.writer), "reader 1": conn(t, s.readers), "reader 2": conn(t, s.readers)}
	cacheKiB := 0
	for name, c := range conns {
		cache := "-2048"
		if name == "writer" {
			cache = "-8192"
		}
		for pragma, want := range map[string]string{
			"journal_mode": "wal", "synchronous": "2", "foreign_keys": "1",
			"busy_timeout": "5000", "mmap_size": "0", "cache_size": cache,
		} {
			var got string
			if err := c.QueryRowContext(t.Context(), "PRAGMA "+pragma).Scan(&got); err != nil || got != want {
				t.Errorf("%s: %s = %q, want %q (error %v)", name, pragma, got, want, err)
			}
		}
		var n int
		if err := c.QueryRowContext(t.Context(), "PRAGMA cache_size").Scan(&n); err != nil {
			t.Fatal(err)
		}
		cacheKiB -= n
	}
	if cacheKiB > 12*1024 {
		t.Errorf("page cache is %d KiB, want at most 12 MiB", cacheKiB)
	}
}

func TestReadersCannotWrite(t *testing.T) {
	s := open(t, filepath.Join(t.TempDir(), "state.db"))
	_, err := s.Read().Exec(insertRun, "a", nil, "queued")
	if err == nil || !strings.Contains(err.Error(), "readonly") {
		t.Errorf("got error %v", err)
	}
}

func TestReadsDuringAWrite(t *testing.T) {
	s := open(t, filepath.Join(t.TempDir(), "state.db"))
	err := s.Write(t.Context(), func(tx *sql.Tx) error {
		if err := addRun("a")(tx); err != nil {
			return err
		}
		var wg sync.WaitGroup
		for range 8 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for range 50 {
					var n int
					if err := s.Read().QueryRow("SELECT count(*) FROM runs").Scan(&n); err != nil || n != 0 {
						t.Errorf("read %d runs during the write, error %v", n, err)
						return
					}
				}
			}()
		}
		wg.Wait()
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if n := countRuns(t, s); n != 1 {
		t.Errorf("read %d runs after the commit", n)
	}
}

func TestWriteRollsBack(t *testing.T) {
	s := open(t, filepath.Join(t.TempDir(), "state.db"))
	stop := errors.New("stop")
	if err := s.Write(t.Context(), func(tx *sql.Tx) error { return errors.Join(addRun("a")(tx), stop) }); !errors.Is(err, stop) {
		t.Errorf("got error %v", err)
	}
	func() {
		defer func() { recover() }()
		s.Write(t.Context(), func(tx *sql.Tx) error { addRun("b")(tx); panic("boom") })
	}()
	if n := countRuns(t, s); n != 0 {
		t.Errorf("%d runs stayed", n)
	}
	// The panic must not have kept the only writer connection.
	if err := s.Write(t.Context(), addRun("c")); err != nil {
		t.Error(err)
	}
}

func TestConcurrentWritesAllLand(t *testing.T) {
	s := open(t, filepath.Join(t.TempDir(), "state.db"))
	var wg sync.WaitGroup
	for i := range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := s.Write(t.Context(), addRun(fmt.Sprint(i))); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if n := countRuns(t, s); n != 20 {
		t.Errorf("%d of 20 runs landed", n)
	}
}

// Another process, such as a backup, may hold the write lock for a moment.
func TestWriteWaitsForAnotherProcess(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state.db")
	s, other := open(t, path), open(t, path)
	locked := make(chan struct{})
	done := make(chan error)
	go func() {
		done <- other.Write(t.Context(), func(tx *sql.Tx) error {
			close(locked)
			time.Sleep(100 * time.Millisecond)
			return addRun("a")(tx)
		})
	}()
	<-locked
	if err := s.Write(t.Context(), addRun("b")); err != nil {
		t.Error(err)
	}
	if err := <-done; err != nil {
		t.Error(err)
	}
}

func TestReopenKeepsData(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state.db")
	s := open(t, path)
	if err := s.Write(t.Context(), addRun("a")); err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if n := countRuns(t, open(t, path)); n != 1 {
		t.Errorf("%d runs after reopening", n)
	}
}

func TestOpenReportsThePath(t *testing.T) {
	path := filepath.Join(t.TempDir(), "missing", "state.db")
	if _, err := Open(t.Context(), path); err == nil || !strings.Contains(err.Error(), path) {
		t.Errorf("got error %v", err)
	}
}
