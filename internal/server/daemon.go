package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"
)

// Model is the supervised llama-server; *llama.Supervisor implements it.
type Model interface {
	Run(ctx context.Context) error
	WaitReady(ctx context.Context) error
}

// Daemon is lightraild's lifetime (§12.2): start serving, wait for the
// model while asking systemd for more start time, say READY=1, run the
// scheduler loop that sends the watchdog pings, and on SIGTERM stop
// within TimeoutStopSec.
type Daemon struct {
	Notify *Notifier
	// WatchdogEvery is the ping interval, half of WATCHDOG_USEC; 0 sends
	// no pings.
	WatchdogEvery time.Duration
	// Serve runs the listeners until ctx ends (Binder.Run plus the HTTP
	// server). An early return with an error stops the daemon.
	Serve func(ctx context.Context) error
	// Model is nil when no profile is active.
	Model Model
	// Step is one pass of the scheduler loop. It must not block: model
	// loads and long prefills run on their own goroutines, so that a ping
	// that stops coming means the loop itself is stuck.
	Step func(ctx context.Context)
	// OnStop runs first during shutdown, with the time left, to save the KV
	// slot of a running turn if time allows (§12.2).
	OnStop func(ctx context.Context)

	Tick         time.Duration // scheduler pass interval; default 1 s
	ExtendEvery  time.Duration // EXTEND_TIMEOUT_USEC interval during start; default 20 s
	ExtendBy     time.Duration // each extension; default 60 s
	MaxModelWait time.Duration // give up waiting for the model at start; default 15 min
	StopTimeout  time.Duration // whole shutdown; default 50 s, inside TimeoutStopSec=60s
	Log          *slog.Logger
}

func (d *Daemon) defaults() {
	set := func(p *time.Duration, v time.Duration) {
		if *p <= 0 {
			*p = v
		}
	}
	set(&d.Tick, time.Second)
	set(&d.ExtendEvery, 20*time.Second)
	set(&d.ExtendBy, 60*time.Second)
	set(&d.MaxModelWait, 15*time.Minute)
	set(&d.StopTimeout, 50*time.Second)
	if d.Log == nil {
		d.Log = slog.Default()
	}
}

// Run returns nil after a clean shutdown when ctx ends, or the error that
// stopped the daemon.
func (d *Daemon) Run(ctx context.Context) error {
	d.defaults()
	log := d.Log

	serveCtx, stopServe := context.WithCancel(context.Background())
	defer stopServe()
	serveErr := make(chan error, 1)
	serveDone := make(chan struct{})
	go func() {
		defer close(serveDone)
		if d.Serve != nil {
			if err := d.Serve(serveCtx); err != nil {
				serveErr <- err
			}
		}
	}()

	modelCtx, stopModel := context.WithCancel(context.Background())
	defer stopModel()
	// modelExit is closed when Supervisor.Run returns, with modelErr set;
	// it stays nil, never ready, without a model.
	var modelExit chan struct{}
	var modelErr error
	if d.Model != nil {
		modelExit = make(chan struct{})
		go func() {
			modelErr = d.Model.Run(modelCtx)
			close(modelExit)
		}()
	}

	shutdown := func(reason string, cause error) error {
		d.Notify.Stopping(reason)
		log.Info("shutting down", "reason", reason)
		sctx, cancel := context.WithTimeout(context.Background(), d.StopTimeout)
		defer cancel()
		if d.OnStop != nil {
			d.OnStop(sctx)
		}
		stopServe()
		stopModel()
		if d.Model != nil {
			select {
			case <-modelExit:
			case <-sctx.Done():
				log.Error("llama-server did not stop in time; the kernel kills it when lightraild exits (Pdeathsig)")
			}
		}
		select {
		case <-serveDone:
		case <-sctx.Done():
		}
		return cause
	}

	// Start: wait for the model, keeping TimeoutStartSec away.
	if d.Model != nil {
		if err := d.waitModel(ctx, serveErr, modelExit, &modelErr); err != nil {
			if errors.Is(err, context.Canceled) && ctx.Err() != nil {
				return shutdown("stopped during start", nil)
			}
			return shutdown("start failed", err)
		}
	}
	status := "serving"
	if d.Model == nil {
		status = "serving; no active model profile"
	}
	d.Notify.Ready(status)
	log.Info("ready", "status", status)

	// The scheduler loop. Its pings prove the loop itself still runs.
	tick := d.Tick
	if d.WatchdogEvery > 0 && d.WatchdogEvery < tick {
		tick = d.WatchdogEvery
	}
	t := time.NewTicker(tick)
	defer t.Stop()
	for {
		if d.Step != nil {
			d.Step(ctx)
		}
		if d.WatchdogEvery > 0 {
			d.Notify.Watchdog()
		}
		select {
		case <-ctx.Done():
			return shutdown("SIGTERM", nil)
		case err := <-serveErr:
			return shutdown("listener failed", err)
		case <-modelExit:
			// Supervisor.Run returns early only for a wrong build or bad
			// settings, which a restart cannot fix either.
			return shutdown("model supervisor stopped", fmt.Errorf("llama supervisor: %w", modelErr))
		case <-t.C:
		}
	}
}

func (d *Daemon) waitModel(ctx context.Context, serveErr <-chan error, modelExit <-chan struct{}, modelErr *error) error {
	readyCtx, cancel := context.WithTimeout(ctx, d.MaxModelWait)
	defer cancel()
	ready := make(chan error, 1)
	go func() { ready <- d.Model.WaitReady(readyCtx) }()

	d.Notify.Extend(d.ExtendBy, "loading the model")
	ext := time.NewTicker(d.ExtendEvery)
	defer ext.Stop()
	for {
		select {
		case err := <-ready:
			if err == nil {
				return nil
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			// The model is still loading or crash-looping: serve anyway so
			// /v1/health shows why, and let the supervisor keep trying.
			d.Log.Warn("starting without a ready model", "waited", d.MaxModelWait, "err", err)
			return nil
		case err := <-serveErr:
			return fmt.Errorf("listener: %w", err)
		case <-modelExit:
			return fmt.Errorf("llama supervisor: %w", *modelErr)
		case <-ext.C:
			d.Notify.Extend(d.ExtendBy, "loading the model")
		}
	}
}
