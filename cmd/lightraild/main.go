// Command lightraild is the LightRail daemon that runs on lenovo-llm.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/coltonBelfils/lightrail/internal/config"
	"github.com/coltonBelfils/lightrail/internal/llama"
	"github.com/coltonBelfils/lightrail/internal/sandbox"
	"github.com/coltonBelfils/lightrail/internal/server"
	"github.com/coltonBelfils/lightrail/internal/store"
	"github.com/coltonBelfils/lightrail/internal/version"
)

const usage = "usage: lightraild --version | lightraild --config /etc/lightrail/lightrail.toml"

// DefaultStateDir is used when systemd's StateDirectory= did not set
// $STATE_DIRECTORY (§12.1).
const DefaultStateDir = "/var/lib/lightrail"

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("lightraild", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	showVersion := fs.Bool("version", false, "")
	cfgPath := fs.String("config", "", "")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 || *showVersion == (*cfgPath != "") {
		fmt.Fprintln(stderr, usage)
		return 2
	}
	if *showVersion {
		fmt.Fprintln(stdout, "lightraild", version.String())
		return 0
	}
	log := slog.New(slog.NewTextHandler(stderr, nil))
	if err := daemon(*cfgPath, stderr, log); err != nil {
		log.Error("lightraild stopped", "err", err)
		return 1
	}
	return 0
}

func stateDir() string {
	if d := os.Getenv("STATE_DIRECTORY"); d != "" {
		return strings.Split(d, ":")[0]
	}
	return DefaultStateDir
}

func daemon(cfgPath string, stderr io.Writer, log *slog.Logger) error {
	cfg, err := config.Load(cfgPath)
	if err != nil {
		return err
	}
	notify, every, err := server.NotifierFromEnv()
	if err != nil {
		return err
	}
	defer notify.Close()
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()

	dir := stateDir()
	st, err := store.Open(ctx, filepath.Join(dir, "state.db"))
	if err != nil {
		return err
	}
	defer st.Close()

	// Under systemd the unit delegates its cgroup, and llama-server must run
	// in llama/ (§9.3). Started by hand, the daemon has no delegation and
	// llama-server stays in the daemon's own cgroup.
	llamaCgroup := ""
	if os.Getenv("INVOCATION_ID") != "" {
		tree, err := sandbox.Setup()
		if err != nil {
			return fmt.Errorf("cgroups: %w", err)
		}
		llamaCgroup = tree.Llama.Path
	} else {
		log.Warn("not started by systemd: no cgroup tree, llama-server runs in the daemon's cgroup")
	}

	profile, haveModel, err := st.ActiveProfile(ctx)
	if err != nil {
		return fmt.Errorf("active model profile: %w", err)
	}
	var model server.Model
	modelID := ""
	if haveModel {
		slots := filepath.Join(dir, "kv_slots")
		if err := os.MkdirAll(slots, 0o750); err != nil {
			return err
		}
		model = &llama.Supervisor{
			Config:       serverConfig(cfg, profile, slots),
			PinnedCommit: cfg.Llama.PinnedCommit,
			Cgroup:       llamaCgroup,
			Log:          stderr,
			Pause: func(ctx context.Context, detail string) error {
				return st.PauseQueue(ctx, store.PauseLlamaCrash, detail)
			},
			Events: func(e llama.SupervisorEvent) {
				log.Info("llama-server "+e.Kind, "pid", e.PID, "err", e.Err, "delay", e.Delay)
			},
		}
		modelID = profile.ID
		log.Info("active model", "id", profile.ID, "gguf", profile.GGUFPath)
	} else {
		log.Warn("no active model profile; serving /v1/health only")
	}

	binder := &server.Binder{
		Loopback: cfg.Server.BindLoopback, Iface: cfg.Server.BindTailscaleIface, Port: cfg.Server.Port, Log: log,
	}
	guard := &server.Guard{
		Allowed: cfg.Server.AllowedHosts, Port: cfg.Server.Port,
		Tailnet: binder.HostNames, MagicDNS: (&server.MagicDNS{}).Name, Log: log,
	}
	health := &server.Health{Store: st, Model: func() string { return modelID }}
	srv := &http.Server{
		Handler:           server.NewHandler(guard, health),
		ReadHeaderTimeout: 10 * time.Second,
		ErrorLog:          slog.NewLogLogger(log.Handler(), slog.LevelWarn),
	}
	serve := func(ctx context.Context) error {
		go func() {
			<-ctx.Done()
			sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if srv.Shutdown(sctx) != nil {
				srv.Close() // an SSE stream that would not end
			}
		}()
		return binder.Run(ctx, func(ln net.Listener) {
			if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Error("serving", "addr", ln.Addr(), "err", err)
			}
		})
	}

	d := &server.Daemon{Notify: notify, WatchdogEvery: every, Serve: serve, Model: model, Log: log}
	return d.Run(ctx)
}

// serverConfig joins the host settings and the active profile into
// llama-server's settings (§4.1).
func serverConfig(cfg *config.Config, p store.ServerProfile, slots string) llama.ServerConfig {
	return llama.ServerConfig{
		Bin: cfg.Llama.Bin, Host: cfg.Llama.Host, Port: cfg.Llama.Port,
		ModelPath: p.GGUFPath, Ctx: p.CtxSize, ThreadsGen: p.ThreadsGen, ThreadsBatch: p.ThreadsBatch,
		KVTypeK: p.KVTypeK, KVTypeV: p.KVTypeV, FlashAttn: p.FlashAttn, UBatch: p.UBatch, SwaFull: p.SwaFull,
		SlotSavePath: slots, SpecType: p.SpecType,
		SpecNgramModNMin: p.SpecNgramModNMin, SpecNgramModNMax: p.SpecNgramModNMax, DraftPath: p.DraftPath,
	}
}
