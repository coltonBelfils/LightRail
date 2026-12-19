// Package config loads /etc/lightrail/lightrail.toml (§12.4).
package config

import (
	"errors"
	"fmt"
	"net/netip"
	"path/filepath"
	"reflect"
	"regexp"

	"github.com/BurntSushi/toml"
)

type Config struct {
	Server    Server    `toml:"server"`
	Auth      Auth      `toml:"auth"`
	Llama     Llama     `toml:"llama"`
	Queue     Queue     `toml:"queue"`
	Sandbox   Sandbox   `toml:"sandbox"`
	Watchdog  Watchdog  `toml:"watchdog"`
	Retention Retention `toml:"retention"`
}

type Server struct {
	BindLoopback       string   `toml:"bind_loopback"`
	BindTailscaleIface string   `toml:"bind_tailscale_iface"`
	Port               int      `toml:"port"`
	AllowedHosts       []string `toml:"allowed_hosts"`
	AllowedSourceHosts []string `toml:"allowed_source_hosts"` // names, addresses or CIDR ranges
	AllowedLocalRoots  []string `toml:"allowed_local_roots"`
}

type Auth struct {
	Mode string `toml:"mode"`
}

type Llama struct {
	Bin          string `toml:"bin"`
	PinnedCommit string `toml:"pinned_commit"`
	Host         string `toml:"host"`
	Port         int    `toml:"port"`
	MinCtx       int    `toml:"min_ctx"`
	LoadMode     string `toml:"load_mode"`
	// EscalationRetry retries an escalated run once on the secondary model (§8.6).
	EscalationRetry bool `toml:"escalation_retry"`
}

type Queue struct {
	ChatMaxWaitS             int  `toml:"chat_max_wait_s"`
	PreemptBackgroundForChat bool `toml:"preempt_background_for_chat"`
	IdleEvals                bool `toml:"idle_evals"`
}

type Sandbox struct {
	DefaultMemMiB     int  `toml:"default_mem_mib"`
	VerifyTimeoutS    int  `toml:"verify_timeout_s"`
	VerifyTimeoutMaxS int  `toml:"verify_timeout_max_s"`
	ArchiveMaxMiB     int  `toml:"archive_max_mib"`
	PidsMax           int  `toml:"pids_max"`
	AllowPythonSdist  bool `toml:"allow_python_sdist"`
}

type Watchdog struct {
	MemCritMiB int `toml:"mem_crit_mib"`
	CPUPauseC  int `toml:"cpu_pause_c"`
	CPUResumeC int `toml:"cpu_resume_c"`
	NVMeWarnC  int `toml:"nvme_warn_c"`
}

type Retention struct {
	WorkspacesDays   int `toml:"workspaces_days"`
	TurnsEventsDays  int `toml:"turns_events_days"`
	ASTBlobsDays     int `toml:"ast_blobs_days"`
	MirrorsIdleDays  int `toml:"mirrors_idle_days"`
	GocacheMaxGiB    int `toml:"gocache_max_gib"`
	GomodcacheMaxGiB int `toml:"gomodcache_max_gib"`
	VenvsMaxGiB      int `toml:"venvs_max_gib"`
	MinFreeDiskGiB   int `toml:"min_free_disk_gib"`
}

// Default returns the built-in settings. configs/lightrail.example.toml holds
// the same values.
func Default() *Config {
	return &Config{
		Server: Server{
			BindLoopback:       "127.0.0.1",
			BindTailscaleIface: "tailscale0",
			Port:               8420,
			AllowedHosts:       []string{"127.0.0.1:8420", "localhost:8420", "lenovo-llm:8420"},
			AllowedSourceHosts: []string{"100.64.0.0/10"},
			AllowedLocalRoots:  []string{},
		},
		Auth: Auth{Mode: "none"},
		Llama: Llama{
			Bin:             "/usr/local/bin/llama-server",
			PinnedCommit:    "e14727229fb6b5abacc03f2e4d77e02a3f30b861",
			Host:            "127.0.0.1",
			Port:            8081,
			MinCtx:          16384,
			LoadMode:        "none",
			EscalationRetry: true,
		},
		Queue: Queue{ChatMaxWaitS: 60},
		Sandbox: Sandbox{
			DefaultMemMiB:     768,
			VerifyTimeoutS:    300,
			VerifyTimeoutMaxS: 1800,
			ArchiveMaxMiB:     512,
			PidsMax:           256,
		},
		Watchdog: Watchdog{MemCritMiB: 300, CPUPauseC: 86, CPUResumeC: 76, NVMeWarnC: 72},
		Retention: Retention{
			WorkspacesDays:   3,
			TurnsEventsDays:  30,
			ASTBlobsDays:     60,
			MirrorsIdleDays:  90,
			GocacheMaxGiB:    4,
			GomodcacheMaxGiB: 4,
			VenvsMaxGiB:      4,
			MinFreeDiskGiB:   20,
		},
	}
}

// Load reads path over the defaults and checks the result. Unknown keys are
// refused, so a misspelled setting cannot be ignored silently.
func Load(path string) (*Config, error) {
	c := Default()
	meta, err := toml.DecodeFile(path, c)
	if err != nil {
		return nil, fmt.Errorf("config %s: %w", path, err)
	}
	var errs []error
	for _, key := range meta.Undecoded() {
		errs = append(errs, fmt.Errorf("%s: unknown setting", key))
	}
	errs = append(errs, c.check()...)
	if len(errs) > 0 {
		return nil, fmt.Errorf("config %s:\n%w", path, errors.Join(errs...))
	}
	return c, nil
}

var (
	hostName   = regexp.MustCompile(`^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$`)
	fullCommit = regexp.MustCompile(`^[0-9a-f]{40}$`)
)

func (c *Config) check() (errs []error) {
	bad := func(key, format string, args ...any) {
		errs = append(errs, fmt.Errorf(key+": "+format, args...))
	}

	// Every number here is a size, a limit or a duration.
	v := reflect.ValueOf(*c)
	for i := range v.NumField() {
		for j := range v.Field(i).NumField() {
			if f := v.Field(i).Field(j); f.Kind() == reflect.Int && f.Int() < 1 {
				bad(v.Type().Field(i).Tag.Get("toml")+"."+v.Field(i).Type().Field(j).Tag.Get("toml"), "must be at least 1")
			}
		}
	}

	// The API has no login, so it must never listen on the Wi-Fi address (§11).
	if !isLoopback(c.Server.BindLoopback) {
		bad("server.bind_loopback", "must be a loopback address, not %q", c.Server.BindLoopback)
	}
	if c.Server.BindTailscaleIface == "" {
		bad("server.bind_tailscale_iface", "must name the Tailscale interface")
	}
	if c.Server.Port > 65535 {
		bad("server.port", "must be at most 65535")
	}
	if c.Server.Port == c.Llama.Port {
		bad("server.port", "must differ from llama.port")
	}
	for _, h := range c.Server.AllowedSourceHosts {
		_, err := netip.ParsePrefix(h)
		if _, addrErr := netip.ParseAddr(h); err != nil && addrErr != nil && !hostName.MatchString(h) {
			bad("server.allowed_source_hosts", "%q is not a host name, an address or a CIDR range", h)
		}
	}
	for _, r := range c.Server.AllowedLocalRoots {
		if !filepath.IsAbs(r) {
			bad("server.allowed_local_roots", "%q is not an absolute path", r)
		}
	}

	switch c.Auth.Mode {
	case "none":
	case "bearer":
		bad("auth.mode", `"bearer" is reserved and not built yet; use "none" and keep the port on the tailnet`)
	default:
		bad("auth.mode", `must be "none"`)
	}

	if !filepath.IsAbs(c.Llama.Bin) {
		bad("llama.bin", "must be an absolute path")
	}
	if !fullCommit.MatchString(c.Llama.PinnedCommit) {
		bad("llama.pinned_commit", "must be a full 40-digit commit hash")
	}
	if !isLoopback(c.Llama.Host) {
		bad("llama.host", "must be a loopback address, not %q", c.Llama.Host)
	}
	if c.Llama.Port > 65535 {
		bad("llama.port", "must be at most 65535")
	}
	// With any other mode the weights count as page cache, MemAvailable looks
	// healthy on a full host, and the watchdog limits mean nothing (§9.4).
	if c.Llama.LoadMode != "none" {
		bad("llama.load_mode", `must be "none", because the watchdog limits depend on it`)
	}

	if c.Sandbox.VerifyTimeoutS > c.Sandbox.VerifyTimeoutMaxS {
		bad("sandbox.verify_timeout_s", "must not exceed sandbox.verify_timeout_max_s")
	}
	if c.Watchdog.CPUResumeC >= c.Watchdog.CPUPauseC {
		bad("watchdog.cpu_resume_c", "must be below watchdog.cpu_pause_c")
	}
	return errs
}

func isLoopback(s string) bool {
	a, err := netip.ParseAddr(s)
	return err == nil && a.IsLoopback()
}
