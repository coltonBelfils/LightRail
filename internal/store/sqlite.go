package store

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"errors"
	"fmt"
	"net/url"

	"github.com/mattn/go-sqlite3"
)

const (
	maxReaders     = 2
	writerCacheKiB = 8192
	readerCacheKiB = 2048
)

// Store is the open database. It has one writer connection and at most two
// readers, which bounds the page cache at 12 MiB (§10).
type Store struct {
	writer  *sql.DB
	readers *sql.DB
}

// Open opens the database file, creates it if needed and applies the missing
// migrations.
func Open(ctx context.Context, path string) (*Store, error) {
	s := &Store{
		// Write transactions take the lock when they begin, so none of them
		// fails halfway because it has to upgrade from a read.
		writer:  pool(path, url.Values{"mode": {"rwc"}, "_txlock": {"immediate"}}, writerCacheKiB, 1),
		readers: pool(path, url.Values{"mode": {"ro"}}, readerCacheKiB, maxReaders),
	}
	if err := s.migrate(ctx); err != nil {
		return nil, fmt.Errorf("open %s: %w", path, errors.Join(err, s.Close()))
	}
	return s, nil
}

func (s *Store) migrate(ctx context.Context) error {
	conn, err := s.writer.Conn(ctx)
	if err != nil {
		return err
	}
	defer conn.Close()
	return migrate(ctx, conn, migrations)
}

// Close closes every connection.
func (s *Store) Close() error {
	return errors.Join(s.readers.Close(), s.writer.Close())
}

// Read returns the read-only pool. Close its rows soon: a reader that is kept
// open holds one of the two connections and stops WAL checkpoints.
func (s *Store) Read() *sql.DB { return s.readers }

// Write runs fn in a write transaction. It commits if fn returns nil and rolls
// back if fn returns an error or panics. Writes wait for each other, so fn must
// not call Write and must not do slow work.
func (s *Store) Write(ctx context.Context, fn func(*sql.Tx) error) error {
	tx, err := s.writer.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := fn(tx); err != nil {
		return err
	}
	return tx.Commit()
}

func pool(path string, params url.Values, cacheKiB, size int) *sql.DB {
	db := sql.OpenDB(&connector{
		dsn: "file:" + (&url.URL{Path: path}).EscapedPath() + "?" + params.Encode(),
		pragmas: fmt.Sprintf(`PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
			PRAGMA foreign_keys=ON; PRAGMA mmap_size=0; PRAGMA cache_size=-%d;`, cacheKiB),
	})
	db.SetMaxOpenConns(size)
	db.SetMaxIdleConns(size)
	return db
}

// connector sets the pragmas on each new connection. database/sql opens
// connections when it wants to, so setting them once on the pool would miss
// some.
type connector struct{ dsn, pragmas string }

func (c *connector) Driver() driver.Driver {
	return &sqlite3.SQLiteDriver{ConnectHook: func(conn *sqlite3.SQLiteConn) error {
		_, err := conn.Exec(c.pragmas, nil)
		return err
	}}
}

func (c *connector) Connect(context.Context) (driver.Conn, error) {
	return c.Driver().Open(c.dsn)
}
