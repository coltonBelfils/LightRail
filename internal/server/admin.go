package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/coltonBelfils/lightrail/internal/api"
	"github.com/coltonBelfils/lightrail/internal/store"
	"github.com/coltonBelfils/lightrail/internal/tuner"
)

// Local model administration (§11.5): lr model onboard, tune, list and
// activate. The routes are served only to connections that arrived on the
// loopback listener; a tailnet caller gets the same 404 as for any unknown
// route. The daemon runs each job itself, between runs and while it holds
// the model's memory, so it stays the only owner of llama-server and the
// only writer of state.db.

// AdminStore is the part of the store the admin routes use.
type AdminStore interface {
	Roles(ctx context.Context) ([]store.ProfileRole, error)
	SetPrimary(ctx context.Context, id string) error
	SetSecondary(ctx context.Context, id string) error
	GetProfile(ctx context.Context, id string) (store.Profile, error)
	PutProfiles(ctx context.Context, ps ...store.Profile) error
	UpdateTuning(ctx context.Context, id string, t store.Tuning, at time.Time) error
}

// Onboarding runs §4.3's items; *tuner.Onboarder implements it.
type Onboarding interface {
	Onboard(ctx context.Context, req tuner.OnboardRequest) (tuner.Onboarded, error)
	Retune(ctx context.Context, p tuner.TuneProfile) (tuner.Tuning, error)
}

// Admin serves the routes and runs their jobs.
type Admin struct {
	Store AdminStore
	Host  *ModelHost
	// NewOnboarding returns the onboarding steps, logging to logf.
	NewOnboarding func(logf func(format string, args ...any)) Onboarding
	LlamaCommit   string
	MinCtx        int // [llama] min_ctx
	SandboxMemMiB int
	// IdleEvery is how often a waiting job checks for the end of the
	// current run; default 5 s.
	IdleEvery time.Duration
	Now       func() time.Time
	Log       *slog.Logger
	// Ctx bounds every job; the daemon's lifetime.
	Ctx context.Context

	mu   sync.Mutex
	job  *api.Job
	seq  int
	done chan struct{} // closed when the current job ends
}

// JobLogLines is how many log lines a job keeps.
const JobLogLines = 200

var profileIDRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$`)

const maxProfileID = 100 // profileIDRE's limit

func (a *Admin) now() time.Time {
	if a.Now != nil {
		return a.Now()
	}
	return time.Now()
}

// Register adds the routes to mux, loopback only.
func (a *Admin) Register(mux *http.ServeMux) {
	for pattern, h := range map[string]http.HandlerFunc{
		"GET /v1/admin/models":                a.list,
		"GET /v1/admin/models/job":            a.getJob,
		"POST /v1/admin/models/onboard":       a.onboard,
		"POST /v1/admin/models/{id}/tune":     a.tune,
		"POST /v1/admin/models/{id}/activate": a.activate,
	} {
		mux.Handle(pattern, loopbackOnly(h))
	}
}

// loopbackOnly serves only connections that arrived on a loopback address
// from a loopback address; anything else gets the unknown-route 404.
func loopbackOnly(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		local, _ := r.Context().Value(http.LocalAddrContextKey).(net.Addr)
		if !isLoopback(local) || !isLoopbackHostPort(r.RemoteAddr) {
			writeRefusal(w, http.StatusNotFound, fmt.Sprintf("no route %s %s", r.Method, r.URL.Path))
			return
		}
		h.ServeHTTP(w, r)
	})
}

func isLoopback(a net.Addr) bool {
	if a == nil {
		return false
	}
	return isLoopbackHostPort(a.String())
}

func isLoopbackHostPort(hp string) bool {
	host, _, err := net.SplitHostPort(hp)
	if err != nil {
		return false
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func decodeBody(r *http.Request, v any) error {
	dec := json.NewDecoder(io.LimitReader(r.Body, 64<<10))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("request body: %v", err)
	}
	return nil
}

// roleError maps the store's role refusals to a status.
func roleError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, store.ErrNoProfile):
		writeRefusal(w, http.StatusNotFound, err.Error())
	case errors.Is(err, store.ErrEvalOnly), errors.Is(err, store.ErrIsPrimary), errors.Is(err, store.ErrIsSecondary):
		writeRefusal(w, http.StatusConflict, err.Error())
	default:
		writeRefusal(w, http.StatusInternalServerError, err.Error())
	}
}

func (a *Admin) currentJob() *api.Job {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.job == nil {
		return nil
	}
	j := *a.job
	j.Log = append([]string(nil), a.job.Log...)
	return &j
}

func (a *Admin) list(w http.ResponseWriter, r *http.Request) {
	roles, err := a.Store.Roles(r.Context())
	if err != nil {
		writeRefusal(w, http.StatusInternalServerError, err.Error())
		return
	}
	out := api.AdminModels{Models: []api.AdminModel{}, Loaded: a.Host.ActiveID(), ReloadPending: a.Host.Pending(),
		Held: a.Host.Held(), Job: a.currentJob()}
	for _, p := range roles {
		m := api.AdminModel{ID: p.ID, Tuning: p.Tuning, CtxSize: p.CtxSize, EvalOnly: p.EvalOnly}
		switch {
		case p.Primary:
			m.Role = api.RolePrimary
		case p.Secondary:
			m.Role = api.RoleSecondary
		}
		out.Models = append(out.Models, m)
	}
	writeJSON(w, http.StatusOK, out)
}

func (a *Admin) getJob(w http.ResponseWriter, r *http.Request) {
	j := a.currentJob()
	if j == nil {
		writeRefusal(w, http.StatusNotFound, "no onboarding or tuning job has run since lightraild started")
		return
	}
	writeJSON(w, http.StatusOK, j)
}

func (a *Admin) activate(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var req api.ActivateRequest
	if err := decodeBody(r, &req); err != nil {
		writeRefusal(w, http.StatusBadRequest, err.Error())
		return
	}
	resp := api.ActivateResponse{ID: id, Role: req.Role}
	switch req.Role {
	case api.RoleSecondary:
		// Read when an escalated run is retried: no reload.
		if err := a.Store.SetSecondary(r.Context(), id); err != nil {
			roleError(w, err)
			return
		}
		resp.Applies = api.AppliesNextEscalation
	case api.RolePrimary:
		if err := a.Store.SetPrimary(r.Context(), id); err != nil {
			roleError(w, err)
			return
		}
		switch {
		case a.Host.ActiveID() == id && !a.Host.Held():
			resp.Applies = api.AppliesNow // already loaded
		case a.Host.Held():
			resp.Applies = api.AppliesAfterJob // the job's release reloads it
		default:
			// With no run using the model, Step applies the reload now
			// rather than at the scheduler's next tick.
			a.Host.Reload()
			a.Host.Step(r.Context())
			resp.Applies = api.AppliesNow
			if a.Host.Pending() {
				resp.Applies = api.AppliesAfterRun
			}
		}
	default:
		writeRefusal(w, http.StatusBadRequest, fmt.Sprintf("role %q: want %q or %q", req.Role, api.RolePrimary, api.RoleSecondary))
		return
	}
	a.log().Info("model role set", "id", id, "role", req.Role, "applies", resp.Applies)
	writeJSON(w, http.StatusOK, resp)
}

func (a *Admin) log() *slog.Logger {
	if a.Log == nil {
		return slog.Default()
	}
	return a.Log
}

func (a *Admin) onboard(w http.ResponseWriter, r *http.Request) {
	var req api.OnboardRequest
	if err := decodeBody(r, &req); err != nil {
		writeRefusal(w, http.StatusBadRequest, err.Error())
		return
	}
	if !filepath.IsAbs(req.GGUFPath) || !strings.HasSuffix(req.GGUFPath, ".gguf") {
		writeRefusal(w, http.StatusBadRequest, fmt.Sprintf("gguf_path %q: want an absolute path to a .gguf file", req.GGUFPath))
		return
	}
	if fi, err := os.Stat(req.GGUFPath); err != nil || !fi.Mode().IsRegular() {
		writeRefusal(w, http.StatusBadRequest, fmt.Sprintf("gguf_path %q is not a readable file", req.GGUFPath))
		return
	}
	if req.ID == "" {
		req.ID = strings.TrimSuffix(filepath.Base(req.GGUFPath), ".gguf")
	}
	// The profiles are <id>-speed and <id>-accuracy (§4.3 item 2).
	if !profileIDRE.MatchString(req.ID + "-" + store.TuningAccuracy) {
		writeRefusal(w, http.StatusBadRequest, fmt.Sprintf("id %q: use letters, digits, '.', '_' and '-', at most %d",
			req.ID, maxProfileID-len("-"+store.TuningAccuracy)))
		return
	}
	if req.MinCtx == 0 {
		req.MinCtx = a.MinCtx
	}
	tr := tuner.OnboardRequest{Path: req.GGUFPath, MinCtx: req.MinCtx, AllowSmallCtx: req.AllowSmallCtx}
	a.start(w, api.JobOnboard, req.ID, req.GGUFPath, func(ctx context.Context, o Onboarding) error {
		out, err := o.Onboard(ctx, tr)
		if err != nil {
			return err
		}
		// Both tunings, even when they are the same cell, so roles can
		// name either (user decision, LTRL-265).
		at := a.now()
		profile := func(kind string, res tuner.Pick) store.Profile {
			return store.Profile{
				ID: req.ID + "-" + kind, TuningKind: kind, GGUFPath: req.GGUFPath, LlamaCommit: a.LlamaCommit,
				CtxSize: res.Run.Ctx, SwaFull: res.Fields.SwaFull, EvalOnly: out.Fit.EvalOnly,
				SandboxMemMiB: a.SandboxMemMiB, Tuning: storeTuning(res.Tuning),
				ThinkStartTag: res.Fields.ThinkStartTag, ThinkEndTagsJSON: res.Fields.ThinkEndTagsJSON,
				GrammarTriggersJSON: res.Fields.GrammarTriggersJSON, PreservedTokensJSON: res.Fields.PreservedTokensJSON,
				ClientBudget: res.Fields.ClientBudget, PhaseCapsJSON: res.Fields.PhaseCapsJSON,
				PeakRSSMiB: res.PeakRSSMiB, TunedAt: at,
			}
		}
		speed, accuracy := profile(store.TuningSpeed, out.Speed), profile(store.TuningAccuracy, out.Accuracy)
		if err := a.Store.PutProfiles(ctx, speed, accuracy); err != nil {
			return err
		}
		a.logf("stored %s (ctx %d) and %s (ctx %d)", speed.ID, speed.CtxSize, accuracy.ID, accuracy.CtxSize)
		return nil
	})
}

func (a *Admin) tune(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	p, err := a.Store.GetProfile(r.Context(), id)
	if err != nil {
		roleError(w, err)
		return
	}
	tp := tuner.TuneProfile{
		Path: p.GGUFPath, Ctx: p.CtxSize, UBatch: p.Tuning.UBatch, SwaFull: p.SwaFull,
		Setting: tuner.CacheSetting{TypeK: p.Tuning.KVTypeK, TypeV: p.Tuning.KVTypeV, FlashAttn: p.Tuning.FlashAttn},
		Fields: tuner.ProfileFields{ThinkStartTag: p.ThinkStartTag, ThinkEndTagsJSON: p.ThinkEndTagsJSON,
			GrammarTriggersJSON: p.GrammarTriggersJSON, PreservedTokensJSON: p.PreservedTokensJSON, ClientBudget: p.ClientBudget},
	}
	a.start(w, api.JobTune, id, p.GGUFPath, func(ctx context.Context, o Onboarding) error {
		t, err := o.Retune(ctx, tp)
		if err != nil {
			return err
		}
		return a.Store.UpdateTuning(ctx, id, storeTuning(t), a.now())
	})
}

func storeTuning(t tuner.Tuning) store.Tuning {
	return store.Tuning{ThreadsGen: t.ThreadsGen, ThreadsBatch: t.ThreadsBatch, KVTypeK: t.KVTypeK, KVTypeV: t.KVTypeV,
		FlashAttn: t.FlashAttn, UBatch: t.UBatch, SpecType: t.SpecType, SpecNgramModNMin: t.SpecNgramModNMin,
		SpecNgramModNMax: t.SpecNgramModNMax, AvgGenTPS: t.AvgGenTPS, AvgPromptTPS: t.AvgPromptTPS}
}

// start begins a job, or refuses with 409 while another has not ended.
func (a *Admin) start(w http.ResponseWriter, kind, model, path string, work func(context.Context, Onboarding) error) {
	a.mu.Lock()
	if a.job.Active() {
		j := *a.job
		a.mu.Unlock()
		writeRefusal(w, http.StatusConflict, fmt.Sprintf("job %d (%s %s) has not ended; lr model status shows it", j.ID, j.Kind, j.Model))
		return
	}
	a.seq++
	a.job = &api.Job{ID: a.seq, Kind: kind, Model: model, GGUFPath: path, State: api.JobWaiting, StartedAt: a.now(), Log: []string{}}
	j := *a.job
	a.done = make(chan struct{})
	done := a.done
	a.mu.Unlock()
	go a.run(work, done)
	writeJSON(w, http.StatusAccepted, j)
}

func (a *Admin) logf(format string, args ...any) {
	// Local time, like lr's "since" line: the routes are loopback only, so
	// lr always runs on this host.
	line := a.now().Local().Format("15:04:05 ") + fmt.Sprintf(format, args...)
	a.mu.Lock()
	if a.job != nil {
		a.job.Log = append(a.job.Log, line)
		if n := len(a.job.Log); n > JobLogLines {
			a.job.Log = a.job.Log[n-JobLogLines:]
			a.job.LogDropped += n - JobLogLines
		}
	}
	a.mu.Unlock()
	a.log().Info("model job: " + fmt.Sprintf(format, args...))
}

func (a *Admin) setState(state string, err error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.job.State = state
	if err != nil {
		a.job.Error = err.Error()
	}
	if state == api.JobDone || state == api.JobFailed {
		t := a.now()
		a.job.FinishedAt = &t
	}
}

func (a *Admin) run(work func(context.Context, Onboarding) error, done chan struct{}) {
	defer close(done)
	ctx := a.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	every := a.IdleEvery
	if every <= 0 {
		every = 5 * time.Second
	}
	// Between runs only.
	for a.Host.Idle != nil && !a.Host.Idle(ctx) {
		select {
		case <-ctx.Done():
			a.setState(api.JobFailed, ctx.Err())
			return
		case <-time.After(every):
		}
	}
	a.setState(api.JobRunning, nil)
	a.logf("stopping llama-server to free its memory")
	release, err := a.Host.Hold(ctx)
	if err != nil {
		a.setState(api.JobFailed, err)
		return
	}
	err = work(ctx, a.NewOnboarding(a.logf))
	// Release reloads the primary from its profile, with any new settings.
	release()
	if err != nil {
		a.logf("failed: %v", err)
		a.setState(api.JobFailed, err)
		return
	}
	a.logf("done")
	a.setState(api.JobDone, nil)
}

// Wait waits for the current job to end, for tests and shutdown.
func (a *Admin) Wait() {
	a.mu.Lock()
	done := a.done
	a.mu.Unlock()
	if done != nil {
		<-done
	}
}
