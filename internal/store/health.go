package store

import (
	"context"
)

// KVFileStats returns how many KV files kv_files lists and their total size
// in bytes, for /v1/health.
func (s *Store) KVFileStats(ctx context.Context) (files int, bytes int64, err error) {
	err = s.Read().QueryRowContext(ctx, `SELECT count(*), coalesce(sum(byte_size), 0) FROM kv_files`).Scan(&files, &bytes)
	return files, bytes, err
}

// QueueDepth returns how many runs are waiting to start.
func (s *Store) QueueDepth(ctx context.Context) (int, error) {
	var n int
	err := s.Read().QueryRowContext(ctx, `SELECT count(*) FROM runs WHERE status = 'queued'`).Scan(&n)
	return n, err
}
