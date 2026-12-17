// Package store holds LightRail's SQLite database (§10).
package store

import (
	"context"
	"database/sql"
	"embed"
	"fmt"
	"io/fs"
	"strings"
)

//go:embed migrations/*.sql
var migrations embed.FS

// migrate brings the database up to the newest file in migrations/. The files
// are named 001_name.sql, 002_name.sql and so on without gaps, and the number
// of the last one applied is kept in user_version. Each file and its number
// commit together, so a crash leaves a whole version.
func migrate(ctx context.Context, conn *sql.Conn, fsys fs.FS) error {
	names, err := fs.Glob(fsys, "migrations/*.sql") // sorted
	if err != nil {
		return err
	}
	var version int
	if err := conn.QueryRowContext(ctx, "PRAGMA user_version").Scan(&version); err != nil {
		return fmt.Errorf("read database version: %w", err)
	}
	if version > len(names) {
		return fmt.Errorf("the database has version %d, which is newer than this program (%d)", version, len(names))
	}
	for i, name := range names {
		n := i + 1
		if !strings.HasPrefix(name, fmt.Sprintf("migrations/%03d_", n)) {
			return fmt.Errorf("expected migration %03d, found %s", n, name)
		}
		if n <= version {
			continue
		}
		if err := apply(ctx, conn, fsys, name, n); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	return nil
}

func apply(ctx context.Context, conn *sql.Conn, fsys fs.FS, name string, version int) error {
	script, err := fs.ReadFile(fsys, name)
	if err != nil {
		return err
	}
	tx, err := conn.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.ExecContext(ctx, string(script)); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, fmt.Sprintf("PRAGMA user_version = %d", version)); err != nil {
		return err
	}
	return tx.Commit()
}
