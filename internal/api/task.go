// Package api defines what callers send to LightRail and what they get back
// (§11.1). The JSON field names are the caller contract.
package api

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// TaskPacket is the body of POST /v1/runs. Decoding checks its shape only:
// defaults, limits and rules that need the configuration are applied when the
// run is submitted.
type TaskPacket struct {
	ClientRequestID string    `json:"client_request_id,omitempty"` // opaque, never interpreted
	Priority        Priority  `json:"priority,omitempty"`
	Workspace       Workspace `json:"workspace"`
	Spec            TaskSpec  `json:"spec"`
	Budget          Budget    `json:"budget,omitzero"`
}

type Priority string

const (
	PriorityInteractive Priority = "interactive"
	PriorityNormal      Priority = "normal"
	PriorityBackground  Priority = "background"
)

type TaskSpec struct {
	Title                 string          `json:"title"`
	Description           string          `json:"description"`
	AcceptanceCriteria    Criteria        `json:"acceptance_criteria,omitempty"`
	FileRefs              []string        `json:"file_refs,omitempty"`
	FileScopePolicy       FileScopePolicy `json:"file_scope_policy,omitempty"`
	TestEditPolicy        TestEditPolicy  `json:"test_edit_policy,omitempty"`
	AllowBaselineFailures bool            `json:"allow_baseline_failures"`
	VerifyCmds            []VerifyCmd     `json:"verify_cmds,omitempty"`
	ScopedNotes           []string        `json:"scoped_notes,omitempty"`
}

type FileScopePolicy string

const (
	ScopeOff    FileScopePolicy = "off"
	ScopeWarn   FileScopePolicy = "warn"
	ScopeStrict FileScopePolicy = "strict"
)

type TestEditPolicy string

const (
	TestsAddOnly TestEditPolicy = "add_only"
	TestsAllow   TestEditPolicy = "allow"
	TestsForbid  TestEditPolicy = "forbid"
)

// MaxCriteria is the most acceptance criteria that one REVIEW turn can answer.
const MaxCriteria = 12

// Criteria is a list of at most MaxCriteria strings, one criterion each.
// LightRail never splits text itself, so a single string is refused.
type Criteria []string

func (c *Criteria) UnmarshalJSON(b []byte) error {
	var list []string
	if err := json.Unmarshal(b, &list); err != nil || len(list) > MaxCriteria {
		return &Error{InvalidCriteria, fmt.Sprintf("acceptance_criteria must be a list of at most %d strings", MaxCriteria)}
	}
	*c = list
	return nil
}

// Budget holds the caller's limits. Zero means not set.
type Budget struct {
	MaxTurns             int        `json:"max_turns,omitempty"`
	MaxVerifyAttempts    int        `json:"max_verify_attempts,omitempty"`
	MaxWallSeconds       int        `json:"max_wall_seconds,omitempty"`
	VerifyTimeoutSeconds int        `json:"verify_timeout_seconds,omitempty"`
	PhaseCaps            *PhaseCaps `json:"phase_caps,omitempty"` // nil: the model profile's caps
}

// UnmarshalJSON refuses an explicit zero, which would otherwise read as "not
// set" and silently get the default.
func (b *Budget) UnmarshalJSON(data []byte) error {
	var in struct {
		MaxTurns             *int       `json:"max_turns"`
		MaxVerifyAttempts    *int       `json:"max_verify_attempts"`
		MaxWallSeconds       *int       `json:"max_wall_seconds"`
		VerifyTimeoutSeconds *int       `json:"verify_timeout_seconds"`
		PhaseCaps            *PhaseCaps `json:"phase_caps"`
	}
	if err := decodeStrict(bytes.NewReader(data), &in); err != nil {
		return err
	}
	if err := atLeast("budget.", 1, []positive{
		{"max_turns", in.MaxTurns, &b.MaxTurns},
		{"max_verify_attempts", in.MaxVerifyAttempts, &b.MaxVerifyAttempts},
		{"max_wall_seconds", in.MaxWallSeconds, &b.MaxWallSeconds},
		{"verify_timeout_seconds", in.VerifyTimeoutSeconds, &b.VerifyTimeoutSeconds},
	}); err != nil {
		return err
	}
	b.PhaseCaps = in.PhaseCaps
	return nil
}

// PhaseCaps overrides the active model profile's per-phase caps for one task
// (§8). A cap left out keeps the profile's value. Whether the token caps fit
// Zone 3 depends on the profiles, so that is checked at submission.
type PhaseCaps struct {
	MaxPlanTurns        int         `json:"max_plan_turns,omitempty"` // each PLAN or DIAGNOSE visit
	MaxActTurns         int         `json:"max_act_turns,omitempty"`  // each ACT cycle
	MaxFrameTurns       int         `json:"max_frame_turns,omitempty"`
	MaxFailedHypotheses int         `json:"max_failed_hypotheses,omitempty"`
	MaxThinkTokens      PhaseTokens `json:"max_think_tokens,omitzero"`  // 0 is allowed: a zero-think phase
	MaxActionTokens     PhaseTokens `json:"max_action_tokens,omitzero"` // at least 1
}

// PhaseTokens holds one token cap for each LLM phase. Nil means not set, so
// that a think cap of 0 can be told apart from a missing one.
type PhaseTokens struct {
	Plan     *int `json:"plan,omitempty"`
	Act      *int `json:"act,omitempty"`
	Diagnose *int `json:"diagnose,omitempty"`
	Review   *int `json:"review,omitempty"`
}

func (t *PhaseTokens) entries() []struct {
	name string
	v    *int
} {
	return []struct {
		name string
		v    *int
	}{{"plan", t.Plan}, {"act", t.Act}, {"diagnose", t.Diagnose}, {"review", t.Review}}
}

// UnmarshalJSON refuses unknown keys, turn and action caps below 1, and think
// caps below 0.
func (c *PhaseCaps) UnmarshalJSON(data []byte) error {
	var in struct {
		MaxPlanTurns        *int        `json:"max_plan_turns"`
		MaxActTurns         *int        `json:"max_act_turns"`
		MaxFrameTurns       *int        `json:"max_frame_turns"`
		MaxFailedHypotheses *int        `json:"max_failed_hypotheses"`
		MaxThinkTokens      PhaseTokens `json:"max_think_tokens"`
		MaxActionTokens     PhaseTokens `json:"max_action_tokens"`
	}
	if err := decodeStrict(bytes.NewReader(data), &in); err != nil {
		return err
	}
	const prefix = "budget.phase_caps."
	if err := atLeast(prefix, 1, []positive{
		{"max_plan_turns", in.MaxPlanTurns, &c.MaxPlanTurns},
		{"max_act_turns", in.MaxActTurns, &c.MaxActTurns},
		{"max_frame_turns", in.MaxFrameTurns, &c.MaxFrameTurns},
		{"max_failed_hypotheses", in.MaxFailedHypotheses, &c.MaxFailedHypotheses},
	}); err != nil {
		return err
	}
	for _, f := range []struct {
		name  string
		min   int
		phase PhaseTokens
	}{
		{"max_think_tokens", 0, in.MaxThinkTokens},
		{"max_action_tokens", 1, in.MaxActionTokens},
	} {
		for _, e := range f.phase.entries() {
			if e.v != nil && *e.v < f.min {
				return &Error{InvalidBudget, fmt.Sprintf("%s%s.%s must be at least %d", prefix, f.name, e.name, f.min)}
			}
		}
	}
	c.MaxThinkTokens, c.MaxActionTokens = in.MaxThinkTokens, in.MaxActionTokens
	return nil
}

// positive is one optional integer field: from is what the JSON held (nil if
// absent) and to is where an accepted value goes.
type positive struct {
	name string
	from *int
	to   *int
}

func atLeast(prefix string, min int, fields []positive) error {
	for _, f := range fields {
		if f.from == nil {
			continue
		}
		if *f.from < min {
			return &Error{InvalidBudget, fmt.Sprintf("%s%s must be at least %d", prefix, f.name, min)}
		}
		*f.to = *f.from
	}
	return nil
}

// VerifyCmd is one verification command: an argument list, or a string that is
// parsed as a shell command (§6.3). Exactly one of the two is set.
type VerifyCmd struct {
	Argv  []string
	Shell string
}

func (c VerifyCmd) MarshalJSON() ([]byte, error) {
	if c.Argv != nil {
		return json.Marshal(c.Argv)
	}
	return json.Marshal(c.Shell)
}

func (c *VerifyCmd) UnmarshalJSON(b []byte) error {
	*c = VerifyCmd{}
	var err error
	if bytes.HasPrefix(b, []byte("[")) {
		err = json.Unmarshal(b, &c.Argv)
	} else {
		err = json.Unmarshal(b, &c.Shell)
	}
	if err != nil || (len(c.Argv) == 0 && strings.TrimSpace(c.Shell) == "") {
		return invalid("each entry of verify_cmds must be a non-empty list of strings or a non-empty string")
	}
	return nil
}

// Workspace says where the files of a run come from (§2.2). Exactly one field
// is set; in JSON, "type" names it.
type Workspace struct {
	GitRef      *GitRef
	CASManifest *CASManifest
	Archive     *Archive
	LocalPath   *LocalPath
	Inline      *Inline
}

// GitRef is one commit, fetched over Smart HTTP.
type GitRef struct {
	RepoURL   string `json:"repo_url"`
	CommitSHA string `json:"commit_sha"`
	Subpath   string `json:"subpath,omitempty"`
}

// CASManifest is a tree whose files were uploaded to the content store.
type CASManifest struct {
	Files []FileEntry `json:"files"`
}

// Archive is a tree uploaded as one tar.zst.
type Archive struct {
	ManifestHash string `json:"manifest_hash"`
}

// LocalPath is a directory on the LightRail host.
type LocalPath struct {
	Path string `json:"path"`
}

// Inline holds the files themselves, or prompt text that may contain fenced
// code blocks.
type Inline struct {
	Files  map[string]string `json:"files,omitempty"`
	Prompt string            `json:"prompt,omitempty"`
}

// FileEntry is one file of a manifest (§2.3).
type FileEntry struct {
	Path   string   `json:"path"`
	BLAKE3 string   `json:"blake3"`
	Size   int64    `json:"size"`
	Mode   FileMode `json:"mode"`
}

// FileMode holds Unix permission bits. In JSON it is an octal string such as
// "0644", because a plain number would leave open whether 644 is decimal.
type FileMode uint32

func (m FileMode) MarshalJSON() ([]byte, error) {
	return json.Marshal(fmt.Sprintf("%04o", uint32(m)))
}

func (m *FileMode) UnmarshalJSON(b []byte) error {
	var s string
	err := json.Unmarshal(b, &s)
	n, perr := strconv.ParseUint(s, 8, 32)
	if err != nil || perr != nil || n > 0o777 {
		return invalid(`a file mode must be an octal string from "0000" to "0777"`)
	}
	*m = FileMode(n)
	return nil
}

func (w Workspace) MarshalJSON() ([]byte, error) {
	switch {
	case w.GitRef != nil:
		return json.Marshal(struct {
			Type string `json:"type"`
			*GitRef
		}{"git_ref", w.GitRef})
	case w.CASManifest != nil:
		return json.Marshal(struct {
			Type string `json:"type"`
			*CASManifest
		}{"cas_manifest", w.CASManifest})
	case w.Archive != nil:
		return json.Marshal(struct {
			Type string `json:"type"`
			*Archive
		}{"archive", w.Archive})
	case w.LocalPath != nil:
		return json.Marshal(struct {
			Type string `json:"type"`
			*LocalPath
		}{"local_path", w.LocalPath})
	case w.Inline != nil:
		return json.Marshal(struct {
			Type string `json:"type"`
			*Inline
		}{"inline", w.Inline})
	}
	return nil, errors.New("api: workspace has no source")
}

func (w *Workspace) UnmarshalJSON(b []byte) error {
	*w = Workspace{}
	var head struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(b, &head); err != nil {
		return invalid("workspace must be an object with a type")
	}
	// Each case decodes into a struct that has only "type" and the fields of
	// that variant, so a field of another variant is refused.
	var dst any
	switch head.Type {
	case "git_ref":
		w.GitRef = &GitRef{}
		dst = &struct {
			Type string `json:"type"`
			*GitRef
		}{GitRef: w.GitRef}
	case "cas_manifest":
		w.CASManifest = &CASManifest{}
		dst = &struct {
			Type string `json:"type"`
			*CASManifest
		}{CASManifest: w.CASManifest}
	case "archive":
		w.Archive = &Archive{}
		dst = &struct {
			Type string `json:"type"`
			*Archive
		}{Archive: w.Archive}
	case "local_path":
		w.LocalPath = &LocalPath{}
		dst = &struct {
			Type string `json:"type"`
			*LocalPath
		}{LocalPath: w.LocalPath}
	case "inline":
		w.Inline = &Inline{}
		dst = &struct {
			Type string `json:"type"`
			*Inline
		}{Inline: w.Inline}
	default:
		return invalid("workspace.type must be git_ref, cas_manifest, archive, local_path or inline")
	}
	return decodeStrict(bytes.NewReader(b), dst)
}

// SteeringMessage is the body of POST /v1/runs/{id}/messages (§8.3).
type SteeringMessage struct {
	Text      string `json:"text,omitempty"`
	Replan    bool   `json:"replan"`
	Interrupt bool   `json:"interrupt"`
	Amend     *Amend `json:"amend,omitempty"`
}

// Amend changes the task itself, which free text cannot do.
type Amend struct {
	FileRefsAdd []string    `json:"file_refs_add,omitempty"`
	VerifyCmds  []VerifyCmd `json:"verify_cmds,omitempty"` // replaces the whole list
}

// DecodeTaskPacket reads exactly one TaskPacket. Every error is an *Error.
func DecodeTaskPacket(r io.Reader) (*TaskPacket, error) {
	var p TaskPacket
	if err := decodeStrict(r, &p); err != nil {
		return nil, err
	}
	if p.Workspace == (Workspace{}) {
		return nil, invalid("workspace is required")
	}
	return &p, nil
}

// DecodeSteeringMessage reads exactly one SteeringMessage. Every error is an
// *Error.
func DecodeSteeringMessage(r io.Reader) (*SteeringMessage, error) {
	var m SteeringMessage
	if err := decodeStrict(r, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// decodeStrict reads one JSON value, refusing unknown fields and anything
// after it. The types above with their own UnmarshalJSON call it again, because
// encoding/json does not pass that setting on to them.
func decodeStrict(r io.Reader, v any) error {
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		var e *Error
		if errors.As(err, &e) {
			return e
		}
		return invalid(strings.TrimPrefix(err.Error(), "json: "))
	}
	if _, err := d.Token(); err != io.EOF {
		return invalid("unexpected data after the JSON value")
	}
	return nil
}

func invalid(msg string) *Error { return &Error{InvalidRequest, msg} }
