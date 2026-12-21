package api

import "time"

// The local model administration routes (§11.5). lightraild serves them
// only on its loopback listener; over the tailnet they do not exist.

// Model roles.
const (
	RolePrimary   = "primary"
	RoleSecondary = "secondary"
)

// AdminModel is one onboarded profile.
type AdminModel struct {
	ID       string `json:"id"`
	Tuning   string `json:"tuning"` // "speed" or "accuracy" (§4.3 item 2)
	CtxSize  int    `json:"ctx_size"`
	EvalOnly bool   `json:"eval_only"`
	Role     string `json:"role,omitempty"` // RolePrimary, RoleSecondary or ""
}

// AdminModels answers GET /v1/admin/models.
type AdminModels struct {
	Models []AdminModel `json:"models"`
	// Loaded is the profile whose llama-server runs now; it differs from
	// the primary while a change waits for the current run to end, or while
	// a job holds the model's memory.
	Loaded        string `json:"loaded"`
	ReloadPending bool   `json:"reload_pending"`
	Held          bool   `json:"held"`
	Job           *Job   `json:"job"`
}

// OnboardRequest is POST /v1/admin/models/onboard.
type OnboardRequest struct {
	GGUFPath      string `json:"gguf_path"`
	ID            string `json:"id,omitempty"`      // default: the file name without .gguf
	MinCtx        int    `json:"min_ctx,omitempty"` // default: [llama] min_ctx
	AllowSmallCtx bool   `json:"allow_small_ctx,omitempty"`
}

// ActivateRequest is POST /v1/admin/models/{id}/activate.
type ActivateRequest struct {
	Role string `json:"role"` // RolePrimary or RoleSecondary
}

// When an activation takes effect.
const (
	AppliesNow            = "now"
	AppliesAfterRun       = "after_current_run"
	AppliesAfterJob       = "after_current_job"
	AppliesNextEscalation = "next_escalation"
)

// ActivateResponse answers an activation.
type ActivateResponse struct {
	ID      string `json:"id"`
	Role    string `json:"role"`
	Applies string `json:"applies"`
}

// Job kinds and states.
const (
	JobOnboard = "onboard"
	JobTune    = "tune"

	JobWaiting = "waiting" // for the current run to end
	JobRunning = "running"
	JobDone    = "done"
	JobFailed  = "failed"
)

// Job is an onboarding or tuning job, which holds the model's memory while
// it runs. One runs at a time.
type Job struct {
	ID         int        `json:"id"`
	Kind       string     `json:"kind"`
	Model      string     `json:"model"`
	GGUFPath   string     `json:"gguf_path"`
	State      string     `json:"state"`
	StartedAt  time.Time  `json:"started_at"`
	FinishedAt *time.Time `json:"finished_at,omitempty"`
	Error      string     `json:"error,omitempty"`
	Log        []string   `json:"log"`         // the last lines
	LogDropped int        `json:"log_dropped"` // earlier lines no longer kept
}

// Active reports a job that has not ended.
func (j *Job) Active() bool { return j != nil && (j.State == JobWaiting || j.State == JobRunning) }
