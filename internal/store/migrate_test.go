package store

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"

	_ "github.com/mattn/go-sqlite3"
)

func testConn(t *testing.T) *sql.Conn {
	t.Helper()
	db, err := sql.Open("sqlite3", "file:"+filepath.Join(t.TempDir(), "state.db")+"?_foreign_keys=1")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	conn, err := db.Conn(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	return conn
}

func migrated(t *testing.T) *sql.Conn {
	t.Helper()
	conn := testConn(t)
	if err := migrate(t.Context(), conn, migrations); err != nil {
		t.Fatal(err)
	}
	return conn
}

func exec(t *testing.T, c *sql.Conn, query string, args ...any) {
	t.Helper()
	if _, err := c.ExecContext(t.Context(), query, args...); err != nil {
		t.Fatalf("%s: %v", query, err)
	}
}

func refused(t *testing.T, c *sql.Conn, constraint, query string, args ...any) {
	t.Helper()
	_, err := c.ExecContext(t.Context(), query, args...)
	if err == nil || !strings.Contains(err.Error(), constraint+" constraint failed") {
		t.Errorf("%s: got error %v, want a failed %s constraint", query, err, constraint)
	}
}

func schema(t *testing.T, c *sql.Conn) string {
	t.Helper()
	var s string
	if err := c.QueryRowContext(t.Context(),
		"SELECT (SELECT user_version FROM pragma_user_version) || coalesce(group_concat(type || name || coalesce(sql, '')), '') FROM sqlite_schema").Scan(&s); err != nil {
		t.Fatal(err)
	}
	return s
}

func TestInitialSchemaIsTheSpec(t *testing.T) {
	file, err := os.ReadFile("migrations/001_init.sql")
	if err != nil {
		t.Fatal(err)
	}
	spec, err := os.ReadFile("../../LIGHTRAIL_SPEC.md")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(spec), "```sql\n"+string(file)+"```") {
		t.Error("001_init.sql is not the same as the block in §10")
	}
}

func TestMigrateTwiceChangesNothing(t *testing.T) {
	c := migrated(t)
	before := schema(t, c)
	if err := migrate(t.Context(), c, migrations); err != nil {
		t.Fatal(err)
	}
	if after := schema(t, c); after != before {
		t.Errorf("schema changed:\n%s\n%s", before, after)
	}
}

const insertRun = "INSERT INTO runs(id, client_request_id, status, phase, spec_json, created_at) VALUES(?, ?, ?, 'ORIENT', '{}', '')"

func TestOneRunningRun(t *testing.T) {
	c := migrated(t)
	exec(t, c, insertRun, "a", nil, "running")
	exec(t, c, insertRun, "b", nil, "queued")
	exec(t, c, insertRun, "c", nil, "queued")
	refused(t, c, "UNIQUE", insertRun, "d", nil, "running")
	refused(t, c, "UNIQUE", "UPDATE runs SET status = 'running' WHERE id = 'b'")
	refused(t, c, "CHECK", insertRun, "e", nil, "finished")
}

func TestClientRequestIDIsUnique(t *testing.T) {
	c := migrated(t)
	exec(t, c, insertRun, "a", "job-1", "done")
	refused(t, c, "UNIQUE", insertRun, "b", "job-1", "queued")
}

func TestOneActiveModel(t *testing.T) {
	c := migrated(t)
	const insert = `INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, threads_gen, threads_batch, speculative_mode, is_active, tuned_at)
		VALUES(?, '', '', 16384, 4, 8, 'none', ?, '')`
	exec(t, c, insert, "a", 1)
	exec(t, c, insert, "b", 0)
	exec(t, c, insert, "c", 0)
	refused(t, c, "UNIQUE", insert, "d", 1)
}

// One secondary model (§8.6), and never the active one as well.
func TestOneSecondaryModel(t *testing.T) {
	c := migrated(t)
	const insert = `INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, threads_gen, threads_batch, speculative_mode, is_active, is_secondary, tuned_at)
		VALUES(?, '', '', 16384, 4, 8, 'none', ?, ?, '')`
	exec(t, c, insert, "primary", 1, 0)
	exec(t, c, insert, "secondary", 0, 1)
	exec(t, c, insert, "other", 0, 0)
	refused(t, c, "UNIQUE", insert, "second-secondary", 0, 1)
	refused(t, c, "CHECK", insert, "both", 1, 1)
}

func TestRunsStartAtAttemptOne(t *testing.T) {
	c := migrated(t)
	exec(t, c, insertRun, "r", nil, "queued")
	var attempt int
	var attempts sql.NullString
	if err := c.QueryRowContext(t.Context(), "SELECT attempt, attempts_json FROM runs WHERE id = 'r'").Scan(&attempt, &attempts); err != nil {
		t.Fatal(err)
	}
	if attempt != 1 || attempts.Valid {
		t.Errorf("attempt %d, attempts_json %v; want 1 and NULL", attempt, attempts)
	}
}

func TestOnlyTheRootFrameMayLackAParent(t *testing.T) {
	c := migrated(t)
	exec(t, c, insertRun, "a", nil, "running")
	const insert = "INSERT INTO run_frames(run_id, frame_id, parent_frame_id, depth, goal, max_turns, pushed_at_turn_no, parent_prompt_hash) VALUES('a', ?, ?, ?, '', 5, 0, ?)"
	exec(t, c, insert, 0, nil, 0, nil)
	exec(t, c, insert, 1, 0, 1, "hash")
	refused(t, c, "CHECK", insert, 2, nil, 1, nil)
}

func TestDeletingARunDeletesItsRows(t *testing.T) {
	c := migrated(t)
	exec(t, c, insertRun, "a", nil, "done")
	exec(t, c, "INSERT INTO run_turns(run_id, turn_no, phase, state, action_json, started_at) VALUES('a', 1, 'PLAN', 'committed', '{}', '')")
	exec(t, c, "DELETE FROM runs WHERE id = 'a'")
	var n int
	if err := c.QueryRowContext(t.Context(), "SELECT count(*) FROM run_turns").Scan(&n); err != nil || n != 0 {
		t.Errorf("%d turns left, error %v", n, err)
	}
	refused(t, c, "FOREIGN KEY", "INSERT INTO run_registers VALUES('gone', 'plan', 1, '')")
}

func TestBankSearchRanksTitleFirst(t *testing.T) {
	c := migrated(t)
	const insert = "INSERT INTO bank_fts(rowid, id, state, title, summary, keywords_and_imports) VALUES(?, ?, 'verified', ?, ?, '')"
	exec(t, c, insert, 1, "in_summary", "Other tool", "wraps errors")
	exec(t, c, insert, 2, "in_title", "Wrap errors", "other text")
	exec(t, c, insert, 3, "no_match", "Worker pool", "goroutines")
	rows, err := c.QueryContext(t.Context(),
		`SELECT id FROM bank_fts WHERE bank_fts MATCH '"error"' ORDER BY bm25(bank_fts, 0.0, 0.0, 5.0, 2.0, 3.0)`)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	var got []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			t.Fatal(err)
		}
		got = append(got, id)
	}
	if err := rows.Err(); err != nil {
		t.Fatal(err)
	}
	if strings.Join(got, " ") != "in_title in_summary" {
		t.Errorf("got %v", got)
	}
}

func TestLaterMigrationsApplyInOrder(t *testing.T) {
	c := testConn(t)
	one := fstest.MapFS{"migrations/001_a.sql": {Data: []byte("CREATE TABLE a(x); INSERT INTO a VALUES(1);")}}
	two := fstest.MapFS{
		"migrations/001_a.sql": one["migrations/001_a.sql"],
		"migrations/002_b.sql": {Data: []byte("ALTER TABLE a ADD COLUMN y DEFAULT 2;")},
	}
	for _, fsys := range []fstest.MapFS{one, two, two} {
		if err := migrate(t.Context(), c, fsys); err != nil {
			t.Fatal(err)
		}
	}
	var n, y int
	if err := c.QueryRowContext(t.Context(), "SELECT count(*), max(y) FROM a").Scan(&n, &y); err != nil || n != 1 || y != 2 {
		t.Errorf("got %d rows, y = %d, error %v", n, y, err)
	}
	if err := migrate(t.Context(), c, one); err == nil || !strings.Contains(err.Error(), "newer") {
		t.Errorf("an older program opened a newer database: %v", err)
	}
}

func TestFailedMigrationLeavesNothing(t *testing.T) {
	c := testConn(t)
	before := schema(t, c)
	bad := fstest.MapFS{"migrations/001_a.sql": {Data: []byte("CREATE TABLE a(x); CREATE TABLE a(x);")}}
	if err := migrate(context.Background(), c, bad); err == nil || !strings.Contains(err.Error(), "001_a.sql") {
		t.Fatalf("got error %v", err)
	}
	if after := schema(t, c); after != before {
		t.Errorf("half a migration stayed: %s", after)
	}
	gap := fstest.MapFS{"migrations/002_b.sql": {Data: []byte("CREATE TABLE b(x);")}}
	if err := migrate(t.Context(), c, gap); err == nil {
		t.Error("a missing migration 001 was not noticed")
	}
}
