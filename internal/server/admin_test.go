package server

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/api"
	"github.com/coltonBelfils/lightrail/internal/store"
	"github.com/coltonBelfils/lightrail/internal/tuner"
)

// fakeOnboarding records what it was asked and whether llama-server was
// stopped meanwhile.
type fakeOnboarding struct {
	running  *atomic.Int32
	mu       sync.Mutex
	gate     chan struct{} // closed to let the job finish; nil: at once
	err      error
	onboard  []tuner.OnboardRequest
	retune   []tuner.TuneProfile
	whileRun []int32
}

func (f *fakeOnboarding) wait() {
	f.mu.Lock()
	f.whileRun = append(f.whileRun, f.running.Load())
	gate := f.gate
	f.mu.Unlock()
	if gate != nil {
		<-gate
	}
}

func (f *fakeOnboarding) Onboard(_ context.Context, req tuner.OnboardRequest) (tuner.Onboarded, error) {
	f.mu.Lock()
	f.onboard = append(f.onboard, req)
	f.mu.Unlock()
	f.wait()
	if f.err != nil {
		return tuner.Onboarded{}, f.err
	}
	fields, _ := tuner.Capabilities{PhaseCaps: tuner.DefaultPhaseCaps()}.Fields()
	speed := tuner.Pick{
		Run:        tuner.ProbeRun{Ctx: 16384},
		Fields:     fields,
		Tuning:     tuner.Tuning{ThreadsGen: 8, ThreadsBatch: 8, KVTypeK: "q8_0", KVTypeV: "f16", UBatch: 128, SpecType: "none", AvgGenTPS: 5.1},
		PeakRSSMiB: 13787,
	}
	accuracy := speed
	accuracy.Run = tuner.ProbeRun{Ctx: 24576, Setting: tuner.CacheSetting{TypeK: "q8_0", TypeV: "q8_0", FlashAttn: true}}
	accuracy.Fields.SwaFull = true
	accuracy.Tuning = tuner.Tuning{ThreadsGen: 8, ThreadsBatch: 8, KVTypeK: "q8_0", KVTypeV: "q8_0", FlashAttn: true, UBatch: 256,
		SpecType: "ngram-mod", AvgGenTPS: 4.6}
	accuracy.PeakRSSMiB = 14120
	return tuner.Onboarded{Fit: tuner.FitReport{Ctx: 24576}, Speed: speed, Accuracy: accuracy}, nil
}

func (f *fakeOnboarding) Retune(_ context.Context, p tuner.TuneProfile) (tuner.Tuning, error) {
	f.mu.Lock()
	f.retune = append(f.retune, p)
	f.mu.Unlock()
	f.wait()
	return tuner.Tuning{ThreadsGen: 8, ThreadsBatch: 8, KVTypeK: p.Setting.TypeK, KVTypeV: p.Setting.TypeV,
		FlashAttn: p.Setting.FlashAttn, UBatch: p.UBatch, SpecType: "ngram-mod", SpecNgramModNMin: 8, SpecNgramModNMax: 16, AvgGenTPS: 6}, f.err
}

type adminFixture struct {
	st    *store.Store
	host  *hostFixture
	admin *Admin
	onb   *fakeOnboarding
	h     http.Handler
	gguf  string
}

func newAdminFixture(t *testing.T) *adminFixture {
	t.Helper()
	ctx := context.Background()
	st, err := store.Open(ctx, filepath.Join(t.TempDir(), "state.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	for _, p := range []struct {
		id         string
		eval, prim int
	}{{"qwen3-coder", 0, 1}, {"gpt-oss-20b", 0, 0}, {"ling-coder-lite", 1, 0}} {
		if err := st.Write(ctx, func(tx *sql.Tx) error {
			_, err := tx.Exec(`INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, kv_type_k, kv_type_v, flash_attn,
				ubatch, threads_gen, threads_batch, speculative_mode, eval_only, is_active, think_start_tag, tuned_at)
				VALUES (?, '/m/'||?||'.gguf', 'e14727229', 16384, 'q8_0', 'q8_0', 1, 512, 8, 8, 'none', ?, ?, ?, '2026-12-20T00:00:00Z')`,
				p.id, p.id, p.eval, p.prim, map[bool]any{true: "<|channel|>analysis<|message|>", false: nil}[p.id == "gpt-oss-20b"])
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
	f := &adminFixture{st: st}
	f.host = newHostFixture(t, "")
	// The host reads the real store's primary.
	f.host.h.Active = st.ActiveProfile
	f.onb = &fakeOnboarding{running: &f.host.running}
	f.admin = &Admin{Store: st, Host: f.host.h, LlamaCommit: "e14727229", MinCtx: 16384, SandboxMemMiB: 768,
		IdleEvery: 5 * time.Millisecond,
		NewOnboarding: func(logf func(string, ...any)) Onboarding {
			logf("onboarding started")
			return f.onb
		}}
	t.Cleanup(f.admin.Wait)
	f.host.h.Reload()
	f.host.h.Step(ctx)
	waitFor(t, "qwen3-coder loaded", func() bool { return f.host.h.ActiveID() == "qwen3-coder" && f.host.running.Load() == 1 })
	f.h = NewHandler(testGuard(), &Health{}, f.admin)
	f.gguf = filepath.Join(t.TempDir(), "DeepSeek-Coder-V2-Lite.gguf")
	if err := os.WriteFile(f.gguf, []byte("GGUF"), 0o600); err != nil {
		t.Fatal(err)
	}
	return f
}

// do sends a request as if it arrived on local from remote.
func (f *adminFixture) do(t *testing.T, method, path, body, local, remote string) (*httptest.ResponseRecorder, map[string]any) {
	t.Helper()
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	r.Host = "127.0.0.1:8420"
	if body != "" {
		r.Header.Set("Content-Type", "application/json")
	}
	la, err := net.ResolveTCPAddr("tcp", local)
	if err != nil {
		t.Fatal(err)
	}
	r = r.WithContext(context.WithValue(r.Context(), http.LocalAddrContextKey, la))
	r.RemoteAddr = remote
	rec := httptest.NewRecorder()
	f.h.ServeHTTP(rec, r)
	var out map[string]any
	json.Unmarshal(rec.Body.Bytes(), &out)
	return rec, out
}

func (f *adminFixture) local(t *testing.T, method, path, body string) (*httptest.ResponseRecorder, map[string]any) {
	return f.do(t, method, path, body, "127.0.0.1:8420", "127.0.0.1:50000")
}

func (f *adminFixture) roles(t *testing.T) map[string]string {
	t.Helper()
	rec, body := f.local(t, "GET", "/v1/admin/models", "")
	if rec.Code != 200 {
		t.Fatalf("list: %d %v", rec.Code, body)
	}
	var out api.AdminModels
	json.Unmarshal(rec.Body.Bytes(), &out)
	m := map[string]string{}
	for _, p := range out.Models {
		m[p.ID] = p.Role
	}
	return m
}

func TestAdminLoopbackOnly(t *testing.T) {
	f := newAdminFixture(t)
	for _, c := range []struct{ local, remote string }{
		{"100.110.248.57:8420", "100.115.121.63:40000"}, // a tailnet caller
		{"100.110.248.57:8420", "127.0.0.1:40000"},      // forwarded onto the tailnet listener
		{"[fd7a:115c:a1e0::ca4d:f83a]:8420", "[fd7a:115c:a1e0::1]:40000"},
	} {
		for _, req := range [][3]string{
			{"GET", "/v1/admin/models", ""},
			{"POST", "/v1/admin/models/gpt-oss-20b/activate", `{"role":"primary"}`},
			{"POST", "/v1/admin/models/onboard", `{"gguf_path":"` + f.gguf + `"}`},
		} {
			rec, body := f.do(t, req[0], req[1], req[2], c.local, c.remote)
			unknown, ubody := f.do(t, req[0], "/v1/nope", req[2], c.local, c.remote)
			if rec.Code != 404 || unknown.Code != 404 || !strings.HasPrefix(body["error"].(map[string]any)["message"].(string), "no route") ||
				len(body) != len(ubody) {
				t.Errorf("%s %s from %s: %d %v", req[0], req[1], c.remote, rec.Code, body)
			}
		}
	}
	if got := f.roles(t); got["qwen3-coder"] != "primary" {
		t.Errorf("roles changed from the tailnet: %v", got)
	}
	// Loopback over IPv6 is loopback.
	if rec, _ := f.do(t, "GET", "/v1/admin/models", "", "[::1]:8420", "[::1]:40000"); rec.Code != 200 {
		t.Errorf("::1: %d", rec.Code)
	}
}

func TestAdminActivate(t *testing.T) {
	f := newAdminFixture(t)
	for _, c := range []struct {
		id, body string
		code     int
		msg      string
	}{
		{"ling-coder-lite", `{"role":"primary"}`, 409, "evaluation only"},
		{"ling-coder-lite", `{"role":"secondary"}`, 409, "evaluation only"},
		{"qwen3-coder", `{"role":"secondary"}`, 409, "is the primary"},
		{"nope", `{"role":"primary"}`, 404, "no such model profile"},
		{"gpt-oss-20b", `{"role":"boss"}`, 400, "role"},
		{"gpt-oss-20b", `{"role":"primary","x":1}`, 400, "unknown field"},
	} {
		rec, body := f.local(t, "POST", "/v1/admin/models/"+c.id+"/activate", c.body)
		msg, _ := body["error"].(map[string]any)["message"].(string)
		if rec.Code != c.code || !strings.Contains(msg, c.msg) {
			t.Errorf("%s %s: %d %q", c.id, c.body, rec.Code, msg)
		}
	}

	rec, body := f.local(t, "POST", "/v1/admin/models/gpt-oss-20b/activate", `{"role":"secondary"}`)
	if rec.Code != 200 || body["applies"] != api.AppliesNextEscalation {
		t.Fatalf("secondary: %d %v", rec.Code, body)
	}
	// The secondary cannot become the primary without moving the role.
	rec, body = f.local(t, "POST", "/v1/admin/models/gpt-oss-20b/activate", `{"role":"primary"}`)
	if rec.Code != 409 || !strings.Contains(body["error"].(map[string]any)["message"].(string), "secondary") {
		t.Fatalf("secondary to primary: %d %v", rec.Code, body)
	}

	// During a run the new primary waits for it to end.
	if err := f.st.Write(context.Background(), func(tx *sql.Tx) error {
		_, err := tx.Exec(`INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, threads_gen, threads_batch,
			speculative_mode, tuned_at) VALUES ('deepseek-lite', '/m/d.gguf', 'e14727229', 16384, 8, 8, 'none', 'now')`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	f.host.idle.Store(false)
	rec, body = f.local(t, "POST", "/v1/admin/models/deepseek-lite/activate", `{"role":"primary"}`)
	if rec.Code != 200 || body["applies"] != api.AppliesAfterRun {
		t.Fatalf("during a run: %d %v", rec.Code, body)
	}
	f.host.h.Step(context.Background())
	time.Sleep(30 * time.Millisecond)
	if got := f.host.h.ActiveID(); got != "qwen3-coder" {
		t.Fatalf("switched during the run: %s", got)
	}
	var list api.AdminModels
	rec, _ = f.local(t, "GET", "/v1/admin/models", "")
	json.Unmarshal(rec.Body.Bytes(), &list)
	if list.Loaded != "qwen3-coder" || !list.ReloadPending || list.Models[0].ID != "deepseek-lite" || list.Models[0].Role != api.RolePrimary {
		t.Fatalf("list during the run: %+v", list)
	}
	f.host.idle.Store(true)
	f.host.h.Step(context.Background())
	waitFor(t, "deepseek-lite loaded", func() bool { return f.host.h.ActiveID() == "deepseek-lite" })

	// With no run, the reload starts at once: nothing is left pending for
	// the scheduler's next tick.
	if err := f.st.Write(context.Background(), func(tx *sql.Tx) error {
		_, err := tx.Exec(`INSERT INTO model_profiles(id, gguf_path, llama_commit, ctx_size, threads_gen, threads_batch,
			speculative_mode, tuned_at) VALUES ('qwen3-coder-b', '/m/q.gguf', 'e14727229', 16384, 8, 8, 'none', 'now')`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	rec, body = f.local(t, "POST", "/v1/admin/models/qwen3-coder-b/activate", `{"role":"primary"}`)
	if rec.Code != 200 || body["applies"] != api.AppliesNow {
		t.Fatalf("idle: %d %v", rec.Code, body)
	}
	rec, _ = f.local(t, "GET", "/v1/admin/models", "")
	list = api.AdminModels{}
	json.Unmarshal(rec.Body.Bytes(), &list)
	if list.ReloadPending {
		t.Fatalf("list right after an idle activation: %+v", list)
	}
	waitFor(t, "qwen3-coder-b loaded", func() bool { return f.host.h.ActiveID() == "qwen3-coder-b" })
}

func waitJob(t *testing.T, f *adminFixture, states ...string) api.Job {
	t.Helper()
	var j api.Job
	waitFor(t, "job "+strings.Join(states, "/"), func() bool {
		rec, _ := f.local(t, "GET", "/v1/admin/models/job", "")
		json.Unmarshal(rec.Body.Bytes(), &j)
		for _, s := range states {
			if j.State == s {
				return true
			}
		}
		return false
	})
	return j
}

func TestAdminOnboard(t *testing.T) {
	f := newAdminFixture(t)
	if rec, _ := f.local(t, "GET", "/v1/admin/models/job", ""); rec.Code != 404 {
		t.Fatalf("job before any: %d", rec.Code)
	}
	for body, msg := range map[string]string{
		`{"gguf_path":"m.gguf"}`:                                                "absolute path",
		`{"gguf_path":"/nope/m.gguf"}`:                                          "not a readable file",
		`{"gguf_path":"` + f.gguf + `","id":"../x"}`:                            "id",
		`{"gguf_path":"` + f.gguf + `","id":"` + strings.Repeat("a", 92) + `"}`: "at most 91",
		`{"gguf_path":"` + f.gguf + `","unknown":true}`:                         "unknown field",
	} {
		rec, out := f.local(t, "POST", "/v1/admin/models/onboard", body)
		if rec.Code != 400 || !strings.Contains(out["error"].(map[string]any)["message"].(string), msg) {
			t.Errorf("%s: %d %v", body, rec.Code, out)
		}
	}

	// A run is going: the job waits, and llama-server keeps running.
	f.host.idle.Store(false)
	f.onb.gate = make(chan struct{})
	rec, out := f.local(t, "POST", "/v1/admin/models/onboard", `{"gguf_path":"`+f.gguf+`"}`)
	if rec.Code != 202 || out["state"] != api.JobWaiting || out["model"] != "DeepSeek-Coder-V2-Lite" {
		t.Fatalf("onboard: %d %v", rec.Code, out)
	}
	time.Sleep(30 * time.Millisecond)
	if j := waitJob(t, f, api.JobWaiting); j.State != api.JobWaiting || f.host.running.Load() != 1 {
		t.Fatalf("job %+v, %d running", j, f.host.running.Load())
	}
	// One job at a time.
	if rec, out := f.local(t, "POST", "/v1/admin/models/qwen3-coder/tune", ""); rec.Code != 409 {
		t.Fatalf("second job: %d %v", rec.Code, out)
	}
	// The run ends: the job holds the model's memory.
	f.host.idle.Store(true)
	waitJob(t, f, api.JobRunning)
	waitFor(t, "llama-server stopped", func() bool { return f.host.running.Load() == 0 })
	var list api.AdminModels
	rec, _ = f.local(t, "GET", "/v1/admin/models", "")
	json.Unmarshal(rec.Body.Bytes(), &list)
	if !list.Held || list.Loaded != "" || list.Job == nil || list.Job.State != api.JobRunning {
		t.Fatalf("list while held: %+v", list)
	}
	close(f.onb.gate)
	j := waitJob(t, f, api.JobDone, api.JobFailed)
	if j.State != api.JobDone || j.FinishedAt == nil || len(j.Log) < 2 {
		t.Fatalf("job %+v", j)
	}
	waitFor(t, "primary back", func() bool { return f.host.h.ActiveID() == "qwen3-coder" && f.host.running.Load() == 1 })
	if f.onb.whileRun[0] != 0 || f.onb.onboard[0].MinCtx != 16384 || f.onb.onboard[0].Path != f.gguf {
		t.Errorf("onboarding saw %d running, request %+v", f.onb.whileRun[0], f.onb.onboard[0])
	}
	// Both tunings, each with its own context and cache setting (LTRL-265).
	p, err := f.st.GetProfile(context.Background(), "DeepSeek-Coder-V2-Lite-speed")
	if err != nil {
		t.Fatal(err)
	}
	if p.TuningKind != store.TuningSpeed || p.CtxSize != 16384 || p.Tuning.FlashAttn || p.Tuning.KVTypeV != "f16" ||
		p.Tuning.UBatch != 128 || p.SwaFull || p.PeakRSSMiB != 13787 || p.LlamaCommit != "e14727229" ||
		p.SandboxMemMiB != 768 || p.ThinkStartTag != nil || !strings.Contains(p.PhaseCapsJSON, `"max_act_turns":10`) {
		t.Errorf("stored speed profile %+v", p)
	}
	p, err = f.st.GetProfile(context.Background(), "DeepSeek-Coder-V2-Lite-accuracy")
	if err != nil {
		t.Fatal(err)
	}
	if p.TuningKind != store.TuningAccuracy || p.CtxSize != 24576 || !p.Tuning.FlashAttn || p.Tuning.KVTypeV != "q8_0" ||
		p.Tuning.UBatch != 256 || p.Tuning.SpecType != "ngram-mod" || !p.SwaFull || p.PeakRSSMiB != 14120 ||
		p.GGUFPath != f.gguf || !strings.Contains(p.PhaseCapsJSON, `"max_act_turns":10`) {
		t.Errorf("stored accuracy profile %+v", p)
	}
	if got := f.roles(t); got["DeepSeek-Coder-V2-Lite-speed"] != "" || got["DeepSeek-Coder-V2-Lite-accuracy"] != "" {
		t.Errorf("onboarding gave it a role: %v", got)
	}
	rec, _ = f.local(t, "GET", "/v1/admin/models", "")
	list = api.AdminModels{}
	json.Unmarshal(rec.Body.Bytes(), &list)
	tunings := map[string]string{}
	for _, m := range list.Models {
		tunings[m.ID] = m.Tuning
	}
	if tunings["DeepSeek-Coder-V2-Lite-speed"] != "speed" || tunings["DeepSeek-Coder-V2-Lite-accuracy"] != "accuracy" ||
		tunings["qwen3-coder"] != "speed" {
		t.Errorf("listed tunings %v", tunings)
	}

	// A refused model: the job fails with the reason and stores nothing.
	f.onb.gate, f.onb.err = nil, errors.New("model refused: special-token leak")
	rec, _ = f.local(t, "POST", "/v1/admin/models/onboard", `{"gguf_path":"`+f.gguf+`","id":"refused"}`)
	if rec.Code != 202 {
		t.Fatal(rec.Code)
	}
	j = waitJob(t, f, api.JobDone, api.JobFailed)
	if j.State != api.JobFailed || !strings.Contains(j.Error, "special-token leak") {
		t.Fatalf("job %+v", j)
	}
	if _, err := f.st.GetProfile(context.Background(), "refused-speed"); !errors.Is(err, store.ErrNoProfile) {
		t.Errorf("refused profile stored: %v", err)
	}
	waitFor(t, "primary back after a failure", func() bool { return f.host.running.Load() == 1 })
}

func TestAdminTune(t *testing.T) {
	f := newAdminFixture(t)
	if rec, _ := f.local(t, "POST", "/v1/admin/models/nope/tune", ""); rec.Code != 404 {
		t.Fatalf("unknown: %d", rec.Code)
	}
	rec, out := f.local(t, "POST", "/v1/admin/models/gpt-oss-20b/tune", "")
	if rec.Code != 202 || out["kind"] != api.JobTune {
		t.Fatalf("tune: %d %v", rec.Code, out)
	}
	if j := waitJob(t, f, api.JobDone, api.JobFailed); j.State != api.JobDone {
		t.Fatalf("job %+v", j)
	}
	tp := f.onb.retune[0]
	if tp.Path != "/m/gpt-oss-20b.gguf" || tp.Ctx != 16384 || tp.UBatch != 512 || !tp.Setting.FlashAttn ||
		tp.Fields.ThinkStartTag == nil || *tp.Fields.ThinkStartTag != "<|channel|>analysis<|message|>" {
		t.Errorf("retune request %+v", tp)
	}
	p, _ := f.st.GetProfile(context.Background(), "gpt-oss-20b")
	if p.Tuning.SpecType != "ngram-mod" || p.Tuning.SpecNgramModNMin != 8 || p.Tuning.AvgGenTPS != 6 {
		t.Errorf("tuning %+v", p.Tuning)
	}
}
