package api

import "net/http"

// Code says why a request was rejected or why a run ended without a verified
// result. The lists below are complete (§11.1), so a caller can act on a code
// without reading any prose.
type Code string

// Rejected requests. Nothing is created or changed.
const (
	InvalidRequest       Code = "invalid_request"
	RequestIDConflict    Code = "request_id_conflict"
	InvalidCriteria      Code = "invalid_criteria"
	InvalidScope         Code = "invalid_scope"
	InvalidBudget        Code = "invalid_budget"
	VerifyCmdUnsafe      Code = "verify_cmd_unsafe"
	BaselineNotParseable Code = "baseline_not_parseable"
	SourceNotAllowed     Code = "source_not_allowed"
	InvalidArchive       Code = "invalid_archive"
	MissingBlobs         Code = "missing_blobs"
	MessageTooLong       Code = "message_too_long"
	RunFinished          Code = "run_finished"
)

// Codes of failed runs: the source could not be staged, or LightRail broke.
const (
	FetchFailed           Code = "fetch_failed"
	InvalidSubpath        Code = "invalid_subpath"
	SubmodulesUnsupported Code = "submodules_unsupported"
	LFSUnsupported        Code = "lfs_unsupported"
	UnsafeSymlink         Code = "unsafe_symlink"
	CrashLoop             Code = "crash_loop"
	ClientGone            Code = "client_gone"
	InternalError         Code = "internal_error"
)

// Codes of escalated runs: staged, but without a verified result.
const (
	DependenciesUnavailable Code = "dependencies_unavailable"
	TaskFrameTooLarge       Code = "task_frame_too_large"
	StuckInPhase            Code = "stuck_in_phase"
	HypothesesExhausted     Code = "hypotheses_exhausted"
	VerifyAttemptsExhausted Code = "verify_attempts_exhausted"
	TurnsExhausted          Code = "turns_exhausted"
	TimeExhausted           Code = "time_exhausted"
	CriteriaUnmet           Code = "criteria_unmet"
	NoChangeNeeded          Code = "no_change_needed"
)

var (
	RejectionCodes = []Code{
		InvalidRequest, RequestIDConflict, InvalidCriteria, InvalidScope, InvalidBudget, VerifyCmdUnsafe,
		BaselineNotParseable, SourceNotAllowed, InvalidArchive, MissingBlobs, MessageTooLong, RunFinished,
	}
	FailureCodes = []Code{
		FetchFailed, InvalidSubpath, SubmodulesUnsupported, LFSUnsupported, UnsafeSymlink, CrashLoop,
		ClientGone, InternalError,
	}
	EscalationCodes = []Code{
		DependenciesUnavailable, TaskFrameTooLarge, StuckInPhase, HypothesesExhausted,
		VerifyAttemptsExhausted, TurnsExhausted, TimeExhausted, CriteriaUnmet, NoChangeNeeded,
	}
)

// HTTPStatus is the response status for a rejection code.
func (c Code) HTTPStatus() int {
	switch c {
	case RequestIDConflict, RunFinished:
		return http.StatusConflict
	}
	return http.StatusBadRequest
}

// Error is a rejected request.
type Error struct {
	Code    Code   `json:"code"`
	Message string `json:"message"`
}

func (e *Error) Error() string { return string(e.Code) + ": " + e.Message }

// ErrorResponse is the body of every rejection.
type ErrorResponse struct {
	Error *Error `json:"error"`
}
