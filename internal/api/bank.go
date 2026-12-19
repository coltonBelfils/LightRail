package api

import "time"

type BankMode string

const (
	BankInspect   BankMode = "inspect"
	BankTransform BankMode = "transform"
	BankSnippet   BankMode = "snippet"
	BankCard      BankMode = "card"
)

type BankState string

const (
	BankVerified   BankState = "verified"
	BankStaging    BankState = "staging"
	BankQuarantine BankState = "quarantine"
)

// BankEntry is one version of a Capability Bank entry (§7).
type BankEntry struct {
	ID               string            `json:"id"`
	State            BankState         `json:"state"`
	Version          int               `json:"version"`
	QuarantineReason string            `json:"quarantine_reason,omitempty"`
	Mode             BankMode          `json:"mode"`
	Languages        []string          `json:"languages"`
	Title            string            `json:"title"`
	Summary          string            `json:"summary"`
	PackageHash      string            `json:"package_hash"`
	ManifestTOML     string            `json:"manifest_toml,omitempty"` // single entry only
	Files            map[string]string `json:"files,omitempty"`         // single entry only
	Stats            BankStats         `json:"stats"`
	CreatedAt        time.Time         `json:"created_at"`
	UpdatedAt        time.Time         `json:"updated_at"`
}

// BankStats counts use. The run counts are for reporting only: they never
// decide about quarantine.
type BankStats struct {
	Invocations    int `json:"invocations"`
	ExecErrors     int `json:"exec_errors"`
	RunsUsed       int `json:"runs_used"`
	RunsPassed     int `json:"runs_passed"`
	LinesSurvived  int `json:"lines_survived"`
	TokensSavedEst int `json:"tokens_saved_est"`
}
