package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/api"
)

// fakeDaemon answers the admin routes from canned replies and records the
// requests.
type fakeDaemon struct {
	mu   sync.Mutex
	reqs []string
	jobs []api.Job // successive GET /job replies; the last repeats
}

func (f *fakeDaemon) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	f.mu.Lock()
	f.reqs = append(f.reqs, r.Method+" "+r.URL.Path+" "+strings.TrimSpace(string(body)))
	f.mu.Unlock()
	reply := func(status int, v any) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		json.NewEncoder(w).Encode(v)
	}
	refuse := func(status int, msg string) {
		reply(status, api.ErrorResponse{Error: &api.Error{Code: api.InvalidRequest, Message: msg}})
	}
	if r.Method == "POST" && r.Header.Get("Content-Type") != "application/json" && len(body) > 0 {
		refuse(415, "content type")
		return
	}
	switch {
	case r.URL.Path == "/v1/admin/models":
		reply(200, api.AdminModels{Loaded: "qwen3-coder-speed", Models: []api.AdminModel{
			{ID: "qwen3-coder-speed", Tuning: "speed", CtxSize: 16384, Role: api.RolePrimary},
			{ID: "gpt-oss-20b-accuracy", Tuning: "accuracy", CtxSize: 16384, Role: api.RoleSecondary},
			{ID: "ling-coder-lite-speed", Tuning: "speed", CtxSize: 4096, EvalOnly: true},
		}})
	case r.URL.Path == "/v1/admin/models/job":
		f.mu.Lock()
		defer f.mu.Unlock()
		if len(f.jobs) == 0 {
			refuse(404, "no onboarding or tuning job has run since lightraild started")
			return
		}
		j := f.jobs[0]
		if len(f.jobs) > 1 {
			f.jobs = f.jobs[1:]
		}
		reply(200, j)
	case r.URL.Path == "/v1/admin/models/onboard":
		reply(202, api.Job{ID: 1, Kind: api.JobOnboard, Model: "m", State: api.JobWaiting})
	case r.URL.Path == "/v1/admin/models/gpt-oss-20b/tune":
		reply(202, api.Job{ID: 2, Kind: api.JobTune, Model: "gpt-oss-20b", State: api.JobWaiting})
	case r.URL.Path == "/v1/admin/models/ling-coder-lite/activate":
		refuse(409, `"ling-coder-lite": the profile was onboarded below min_ctx with --allow-small-ctx and is for evaluation only`)
	case strings.HasSuffix(r.URL.Path, "/activate"):
		var req api.ActivateRequest
		json.Unmarshal(body, &req)
		id := strings.TrimSuffix(strings.TrimPrefix(r.URL.Path, "/v1/admin/models/"), "/activate")
		applies := api.AppliesAfterRun
		if req.Role == api.RoleSecondary {
			applies = api.AppliesNextEscalation
		}
		reply(200, api.ActivateResponse{ID: id, Role: req.Role, Applies: applies})
	default:
		refuse(404, "no route")
	}
}

func lr(t *testing.T, f *fakeDaemon, args ...string) (int, string, string) {
	t.Helper()
	srv := httptest.NewServer(f)
	defer srv.Close()
	t.Setenv("LIGHTRAIL_ADDR", srv.URL)
	var out, errOut bytes.Buffer
	code := run(args, &out, &errOut)
	return code, out.String(), errOut.String()
}

func TestModelList(t *testing.T) {
	code, out, _ := lr(t, &fakeDaemon{}, "model", "list")
	if code != 0 {
		t.Fatal(code)
	}
	for _, want := range []string{"ID                     TUNING    CTX    ROLE       NOTES", "qwen3-coder-speed      speed     16384  primary    loaded",
		"gpt-oss-20b-accuracy   accuracy  16384  secondary", "ling-coder-lite-speed  speed     4096              eval only"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in\n%s", want, out)
		}
	}
}

func TestModelActivate(t *testing.T) {
	f := &fakeDaemon{}
	code, out, _ := lr(t, f, "model", "activate", "deepseek-lite")
	if code != 0 || out != "deepseek-lite is now the primary; it is loaded when the current run ends.\n" {
		t.Errorf("%d %q", code, out)
	}
	code, out, _ = lr(t, f, "model", "activate", "gpt-oss-20b", "--secondary")
	if code != 0 || !strings.Contains(out, "secondary; the next escalated run is retried on it") {
		t.Errorf("%d %q", code, out)
	}
	code, out, errOut := lr(t, f, "model", "activate", "ling-coder-lite")
	if code != 1 || out != "" || !strings.Contains(errOut, "is for evaluation only") {
		t.Errorf("eval_only: %d %q %q", code, out, errOut)
	}
	if f.reqs[0] != `POST /v1/admin/models/deepseek-lite/activate {"role":"primary"}` ||
		f.reqs[1] != `POST /v1/admin/models/gpt-oss-20b/activate {"role":"secondary"}` {
		t.Errorf("requests %q", f.reqs)
	}
}

func TestModelOnboardWait(t *testing.T) {
	done := time.Date(2026, 12, 20, 12, 0, 0, 0, time.UTC)
	f := &fakeDaemon{jobs: []api.Job{
		{ID: 1, State: api.JobRunning, Log: []string{"a", "b"}},
		// Two lines dropped from the front, two new ones.
		{ID: 1, State: api.JobRunning, Log: []string{"c", "d"}, LogDropped: 2},
		{ID: 1, State: api.JobDone, Log: []string{"c", "d", "e"}, LogDropped: 2, FinishedAt: &done},
	}}
	srv := httptest.NewServer(f)
	defer srv.Close()
	var out, errOut bytes.Buffer
	code := runModelWith([]string{"onboard", "models/m.gguf", "--id", "m", "--wait"}, &out, &errOut, srv.URL, time.Millisecond)
	if code != 0 {
		t.Fatalf("%d %s", code, errOut.String())
	}
	if got := strings.Count(out.String(), "\n  "); got != 5 {
		t.Errorf("printed %d log lines:\n%s", got, out.String())
	}
	if !strings.HasSuffix(out.String(), "  e\njob 1 done\n") {
		t.Errorf("output\n%s", out.String())
	}
	var req api.OnboardRequest
	json.Unmarshal([]byte(strings.SplitN(f.reqs[0], " ", 3)[2]), &req)
	if !strings.HasPrefix(req.GGUFPath, "/") || !strings.HasSuffix(req.GGUFPath, "/models/m.gguf") || req.ID != "m" {
		t.Errorf("request %+v", req)
	}

	// A failed job exits 1 with its reason.
	f = &fakeDaemon{jobs: []api.Job{{ID: 2, State: api.JobFailed, Error: "model refused: special-token leak"}}}
	srv2 := httptest.NewServer(f)
	defer srv2.Close()
	out.Reset()
	errOut.Reset()
	code = runModelWith([]string{"tune", "gpt-oss-20b", "--wait"}, &out, &errOut, srv2.URL, time.Millisecond)
	if code != 1 || !strings.Contains(errOut.String(), "job 2 failed: model refused: special-token leak") {
		t.Errorf("%d %q", code, errOut.String())
	}
}

func TestModelStatus(t *testing.T) {
	code, out, _ := lr(t, &fakeDaemon{}, "model", "status")
	if code != 0 || !strings.Contains(out, "no onboarding or tuning job") {
		t.Errorf("%d %q", code, out)
	}
	at := time.Date(2026, 12, 20, 9, 0, 0, 0, time.UTC)
	end := at.Add(30 * time.Minute)
	code, out, _ = lr(t, &fakeDaemon{jobs: []api.Job{{ID: 3, Kind: api.JobOnboard, Model: "m", GGUFPath: "/m.gguf", State: api.JobFailed,
		StartedAt: at, FinishedAt: &end, Error: "the model does not fit", Log: []string{"x"}}}}, "model", "status")
	head := "job 3: onboard m (/m.gguf), failed, started " + at.Local().Format(time.DateTime) + "\n"
	tail := "job 3 failed at " + end.Local().Format(time.DateTime) + ": the model does not fit\n"
	if code != 0 || !strings.HasPrefix(out, head) || !strings.HasSuffix(out, tail) {
		t.Errorf("%d %q", code, out)
	}
}

func TestModelUsage(t *testing.T) {
	for _, args := range [][]string{
		{"model"}, {"model", "nope"}, {"model", "list", "x"}, {"model", "onboard"}, {"model", "activate", "a", "b"},
		{"model", "list", "--wait"}, {"model", "tune", "x", "--secondary"}, {"model", "activate", "x", "--bogus"},
	} {
		code, out, errOut := lr(t, &fakeDaemon{}, args...)
		if code != 2 || out != "" || !strings.Contains(errOut, "usage:") {
			t.Errorf("%q: %d %q %q", args, code, out, errOut)
		}
	}
}

func TestModelDaemonDown(t *testing.T) {
	t.Setenv("LIGHTRAIL_ADDR", "http://127.0.0.1:1")
	var out, errOut bytes.Buffer
	if code := run([]string{"model", "list"}, &out, &errOut); code != 1 || !strings.Contains(errOut.String(), "is it running?") {
		t.Errorf("%d %q", code, errOut.String())
	}
}
