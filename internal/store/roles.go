package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
)

// Errors of SetSecondary. Each message says what to do instead.
var (
	ErrNoProfile = errors.New("no such model profile; lr model list shows the onboarded ones")
	ErrEvalOnly  = errors.New("the profile was onboarded below min_ctx with --allow-small-ctx and is for evaluation only")
	ErrIsPrimary = errors.New("the profile is the primary; the secondary must be a different model (§8.6)")
)

// ProfileRole is one model profile as lr model list shows it.
type ProfileRole struct {
	ID        string
	Tuning    string // TuningSpeed or TuningAccuracy
	CtxSize   int
	EvalOnly  bool
	Primary   bool // is_active
	Secondary bool // is_secondary
}

// Roles returns every model profile with its role, primary first, then
// the secondary, then the rest by ID.
func (s *Store) Roles(ctx context.Context) ([]ProfileRole, error) {
	rows, err := s.Read().QueryContext(ctx, `SELECT id, tuning, ctx_size, eval_only, is_active, is_secondary FROM model_profiles
		ORDER BY is_active DESC, is_secondary DESC, id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ProfileRole
	for rows.Next() {
		var p ProfileRole
		var eval, active, secondary int
		if err := rows.Scan(&p.ID, &p.Tuning, &p.CtxSize, &eval, &active, &secondary); err != nil {
			return nil, err
		}
		p.EvalOnly, p.Primary, p.Secondary = eval == 1, active == 1, secondary == 1
		out = append(out, p)
	}
	return out, rows.Err()
}

// SetSecondary makes id the escalation secondary (§8.6), clearing the flag
// from any other profile in the same transaction. It refuses an unknown
// profile, an eval_only one and the primary. The secondary is read when an
// escalated run is retried, so the change needs no restart.
func (s *Store) SetSecondary(ctx context.Context, id string) error {
	return s.Write(ctx, func(tx *sql.Tx) error {
		var eval, active int
		err := tx.QueryRowContext(ctx, `SELECT eval_only, is_active FROM model_profiles WHERE id = ?`, id).Scan(&eval, &active)
		if errors.Is(err, sql.ErrNoRows) {
			return fmt.Errorf("%q: %w", id, ErrNoProfile)
		}
		if err != nil {
			return err
		}
		if eval == 1 {
			return fmt.Errorf("%q: %w", id, ErrEvalOnly)
		}
		if active == 1 {
			return fmt.Errorf("%q: %w", id, ErrIsPrimary)
		}
		if _, err := tx.ExecContext(ctx, `UPDATE model_profiles SET is_secondary = 0 WHERE is_secondary = 1 AND id != ?`, id); err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, `UPDATE model_profiles SET is_secondary = 1 WHERE id = ?`, id)
		return err
	})
}

// ClearSecondary removes the secondary role, which turns the escalation
// retry off until another is set.
func (s *Store) ClearSecondary(ctx context.Context) error {
	return s.Write(ctx, func(tx *sql.Tx) error {
		_, err := tx.ExecContext(ctx, `UPDATE model_profiles SET is_secondary = 0 WHERE is_secondary = 1`)
		return err
	})
}

// ErrIsSecondary is SetPrimary's refusal of the secondary.
var ErrIsSecondary = errors.New("the profile is the escalation secondary; clear or move the secondary role first (§8.6)")

// SetPrimary makes id the primary (is_active), clearing the flag from any
// other profile in the same transaction. It refuses an unknown profile, an
// eval_only one and the secondary. lightraild loads the new primary
// between runs.
func (s *Store) SetPrimary(ctx context.Context, id string) error {
	return s.Write(ctx, func(tx *sql.Tx) error {
		var eval, secondary int
		err := tx.QueryRowContext(ctx, `SELECT eval_only, is_secondary FROM model_profiles WHERE id = ?`, id).Scan(&eval, &secondary)
		if errors.Is(err, sql.ErrNoRows) {
			return fmt.Errorf("%q: %w", id, ErrNoProfile)
		}
		if err != nil {
			return err
		}
		if eval == 1 {
			return fmt.Errorf("%q: %w", id, ErrEvalOnly)
		}
		if secondary == 1 {
			return fmt.Errorf("%q: %w", id, ErrIsSecondary)
		}
		if _, err := tx.ExecContext(ctx, `UPDATE model_profiles SET is_active = 0 WHERE is_active = 1 AND id != ?`, id); err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, `UPDATE model_profiles SET is_active = 1 WHERE id = ?`, id)
		return err
	})
}
