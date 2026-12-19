package api

import (
	"encoding/json"
	"time"
)

type Status string

const (
	StatusQueued    Status = "queued"
	StatusRunning   Status = "running"
	StatusPaused    Status = "paused"
	StatusDone      Status = "done"
	StatusEscalated Status = "escalated"
	StatusFailed    Status = "failed"
	StatusCanceled  Status = "canceled"
)

// Final reports whether a run with this status has ended.
func (s Status) Final() bool {
	switch s {
	case StatusDone, StatusEscalated, StatusFailed, StatusCanceled:
		return true
	}
	return false
}

// SubmitResponse answers POST /v1/runs.
type SubmitResponse struct {
	RunID     string    `json:"run_id"`
	Status    Status    `json:"status"`
	EventsURL string    `json:"events_url"`
	Warnings  []Warning `json:"warnings,omitempty"`
}

// Warning reports something that does not stop a run.
type Warning struct {
	Code    WarningCode `json:"code"`
	Message string      `json:"message"`
}

type WarningCode string

const (
	BudgetMayNotFit    WarningCode = "budget_may_not_fit"     // §4.3
	TaskFrameMayNotFit WarningCode = "task_frame_may_not_fit" // §5.1
)

// Verification says how strong the evidence for a result is (§8.2), strongest
// first.
type Verification string

const (
	FailToPass     Verification = "fail_to_pass"
	NewSymbolOnly  Verification = "new_symbol_only"
	RegressionOnly Verification = "regression_only"
	NoRegression   Verification = "no_regression"
	NoVerification Verification = "none"
)

// RunReceipt answers GET /v1/runs/{id}.
type RunReceipt struct {
	RunID            string       `json:"run_id"`
	ClientRequestID  string       `json:"client_request_id,omitempty"`
	Status           Status       `json:"status"`
	EscalationReason Code         `json:"escalation_reason,omitempty"` // for failed and escalated
	ResolutionReport string       `json:"resolution_report,omitempty"`
	ChangedFiles     ChangedFiles `json:"changed_files,omitzero"`
	UnifiedDiff      string       `json:"unified_diff,omitempty"`
	Telemetry        Telemetry    `json:"telemetry"`

	Verification  Verification      `json:"verification,omitempty"`
	Evidence      []Evidence        `json:"evidence,omitempty"`
	Criteria      []CriterionReport `json:"criteria,omitempty"`
	Baseline      []BaselineResult  `json:"baseline,omitempty"`
	Steering      []Steering        `json:"steering,omitempty"`
	RecoveryCount int               `json:"recovery_count"`

	RemovedTests         []string `json:"removed_tests,omitempty"`
	MissingSubtests      []string `json:"missing_subtests,omitempty"`
	OutOfScopeFiles      []string `json:"out_of_scope_files,omitempty"`
	RestoredFiles        []string `json:"restored_files,omitempty"`
	RegeneratedLockFiles []string `json:"regenerated_lock_files,omitempty"`

	Graveyard   string `json:"graveyard,omitempty"`    // escalated runs
	FailureCard string `json:"failure_card,omitempty"` // escalated runs

	ResponseText string            `json:"response_text,omitempty"` // inline runs
	InlineFiles  map[string]string `json:"inline_files,omitempty"`  // inline runs
}

// ChangedFiles lists what the patch does to each file, with the digest of the
// new content. Deleted files have no digest.
type ChangedFiles struct {
	Created  []ChangedFile `json:"created,omitempty"`
	Modified []ChangedFile `json:"modified,omitempty"`
	Deleted  []ChangedFile `json:"deleted,omitempty"`
}

type ChangedFile struct {
	Path   string `json:"path"`
	BLAKE3 string `json:"blake3,omitempty"`
}

type Telemetry struct {
	Model          string `json:"model,omitempty"`
	InputTokens    int    `json:"input_tokens"`
	CachedTokens   int    `json:"cached_tokens"`
	OutputTokens   int    `json:"output_tokens"`
	DurationMS     int64  `json:"duration_ms"` // active time only
	VerifyAttempts int    `json:"verify_attempts"`
	VerifyPassed   bool   `json:"verify_passed"`
}

// Evidence is one test that supports the verification label.
type Evidence struct {
	TestID string     `json:"test_id"`
	Origin TestOrigin `json:"origin"`
}

// TestOrigin tells a test the caller wrote from one the run wrote or changed.
// Only an existing test is independent proof.
type TestOrigin string

const (
	TestExisting TestOrigin = "existing"
	TestAdded    TestOrigin = "added"
)

// CriterionReport is the model's own claim about one acceptance criterion. It
// never changes the verification label.
type CriterionReport struct {
	ID       int             `json:"id"` // 1-based position
	Text     string          `json:"text"`
	Status   CriterionStatus `json:"status"`
	Evidence string          `json:"evidence,omitempty"`
}

type CriterionStatus string

const (
	CriterionMet        CriterionStatus = "met"
	CriterionUnmet      CriterionStatus = "unmet"
	CriterionUnverified CriterionStatus = "unverified"
)

// BaselineResult is how one verify command behaved before any change.
type BaselineResult struct {
	Command      VerifyCmd             `json:"command"`
	ExitCode     int                   `json:"exit_code"`
	ExitCodeOnly bool                  `json:"exit_code_only"` // no per-test results
	Tests        map[string]TestResult `json:"tests,omitempty"`
}

type TestResult string

const (
	TestPassed  TestResult = "pass"
	TestFailed  TestResult = "fail"
	TestSkipped TestResult = "skip"
)

// Steering is a stored steering message and whether the result reflects it.
type Steering struct {
	SteeringMessage
	Applied   bool      `json:"applied"`
	CreatedAt time.Time `json:"created_at"`
}

// QueueItem is one run in GET /v1/queue.
type QueueItem struct {
	RunID          string    `json:"run_id"`
	Title          string    `json:"title"`
	Priority       Priority  `json:"priority"`
	Status         Status    `json:"status"`
	CreatedAt      time.Time `json:"created_at"`
	EstimatedStart time.Time `json:"estimated_start,omitzero"`
}

// Event is one entry of the event stream. ID is zero for token events, which
// are not stored and cannot be resumed from.
type Event struct {
	ID        int64           `json:"id,omitempty"`
	RunID     string          `json:"run_id,omitempty"`
	Type      EventType       `json:"type"`
	Data      json.RawMessage `json:"data"`
	CreatedAt time.Time       `json:"created_at"`
}

type EventType string

const (
	EventPhaseChange       EventType = "phase_change"
	EventPrefillProgress   EventType = "prefill_progress"
	EventToken             EventType = "token"
	EventThinkCapTriggered EventType = "think_cap_triggered"
	EventToolCall          EventType = "tool_call"
	EventToolResult        EventType = "tool_result"
	EventBankHit           EventType = "bank_hit"
	EventVerifyResult      EventType = "verify_result"
	EventCompaction        EventType = "compaction"
	EventSteered           EventType = "steered"
	EventModelSwitch       EventType = "model_switch" // the retry on the secondary model starts (§8.6)
	EventRecovered         EventType = "recovered"
	EventWarning           EventType = "warning"
	EventDone              EventType = "done" // sent exactly once, for every final status
)

var EventTypes = []EventType{
	EventPhaseChange, EventPrefillProgress, EventToken, EventThinkCapTriggered, EventToolCall,
	EventToolResult, EventBankHit, EventVerifyResult, EventCompaction, EventSteered, EventModelSwitch, EventRecovered,
	EventWarning, EventDone,
}
