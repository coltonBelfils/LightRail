package store

import (
	"context"
	"database/sql"
	"fmt"
	"regexp"
	"strings"
	"time"
)

// Queue pause reasons (§8.3). The queue runs only while none is set.
const (
	PauseManual      = "manual"
	PauseLlamaCrash  = "llama_crash"
	PauseMaintenance = "maintenance"
)

const pausePrefix = "queue_pause:"

var reasonRE = regexp.MustCompile(`^[a-z_]{1,32}$`)

// PauseQueue sets a pause reason in service_state, with a description, so
// that a daemon restart does not resume the queue.
func (s *Store) PauseQueue(ctx context.Context, reason, detail string) error {
	if !reasonRE.MatchString(reason) {
		return fmt.Errorf("pause reason %q", reason)
	}
	return s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.ExecContext(ctx, `INSERT INTO service_state(key, value, updated_at) VALUES (?, ?, ?)
			ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at`,
			pausePrefix+reason, detail, time.Now().UTC().Format(time.RFC3339Nano))
		return err
	})
}

// ResumeQueue clears one pause reason, or all of them for "".
func (s *Store) ResumeQueue(ctx context.Context, reason string) error {
	return s.Write(ctx, func(tx *sql.Tx) error {
		if reason == "" {
			_, err := tx.ExecContext(ctx, `DELETE FROM service_state WHERE key LIKE 'queue\_pause:%' ESCAPE '\'`)
			return err
		}
		_, err := tx.ExecContext(ctx, `DELETE FROM service_state WHERE key = ?`, pausePrefix+reason)
		return err
	})
}

// QueuePauses returns the pause reasons set, with their descriptions.
func (s *Store) QueuePauses(ctx context.Context) (map[string]string, error) {
	rows, err := s.Read().QueryContext(ctx, `SELECT key, value FROM service_state WHERE key LIKE 'queue\_pause:%' ESCAPE '\'`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]string{}
	for rows.Next() {
		var k, v string
		if err := rows.Scan(&k, &v); err != nil {
			return nil, err
		}
		out[strings.TrimPrefix(k, pausePrefix)] = v
	}
	return out, rows.Err()
}
