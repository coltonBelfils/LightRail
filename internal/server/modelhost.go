package server

import (
	"context"
	"log/slog"
	"sync"
	"time"

	"github.com/coltonBelfils/lightrail/internal/store"
)

// ModelHost is the Model the daemon runs: the primary profile's
// llama-server. It loads another profile when the primary changes, but
// only between runs, and it gives the model's memory up while onboarding
// or tuning holds it (§4.3, §11.5).
type ModelHost struct {
	// Active returns the primary's profile, or false when none is set.
	Active func(ctx context.Context) (store.ServerProfile, bool, error)
	// New returns the supervised llama-server for a profile.
	New func(p store.ServerProfile) Model
	// Idle reports that no run is using the model; nil means always (Layer
	// 1 has no runs yet).
	Idle func(ctx context.Context) bool
	Log  *slog.Logger

	mu      sync.Mutex
	cur     Model  // nil while no model runs
	curID   string // its profile
	started bool   // Run has looked for a profile at least once
	held    int    // Hold calls not yet released
	pending bool   // the primary changed; reload when idle
	stopped chan struct{}
	wake    chan struct{}
}

func (h *ModelHost) init() {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.wake == nil {
		h.wake = make(chan struct{}, 1)
	}
}

func (h *ModelHost) signal() {
	h.init()
	select {
	case h.wake <- struct{}{}:
	default:
	}
}

func (h *ModelHost) log() *slog.Logger {
	if h.Log == nil {
		return slog.Default()
	}
	return h.Log
}

// Run runs the primary's llama-server until ctx ends. It returns early only
// if a supervisor gives up (a wrong build or bad settings), which stops the
// daemon.
func (h *ModelHost) Run(ctx context.Context) error {
	h.init()
	for {
		h.mu.Lock()
		held := h.held > 0
		h.mu.Unlock()
		var p store.ServerProfile
		ok := false
		if !held {
			var err error
			if p, ok, err = h.Active(ctx); err != nil {
				h.log().Error("reading the active profile", "err", err)
				ok = false
			}
		}
		var m Model
		if ok {
			m = h.New(p)
		}
		// A Hold that came while the profile was read wins: it may already
		// have returned, seeing no model.
		h.mu.Lock()
		h.started = true
		if ok && h.held > 0 {
			ok = false
		}
		if ok {
			h.cur, h.curID = m, p.ID
		}
		h.mu.Unlock()
		if !ok {
			// Nothing to run: wait for an activation, a release or the end.
			h.setCurrent(nil, "")
			select {
			case <-ctx.Done():
				return nil
			case <-h.wake:
				continue
			case <-time.After(time.Minute):
				continue // a profile written by hand is noticed too
			}
		}
		mctx, cancel := context.WithCancel(ctx)
		done := make(chan error, 1)
		h.log().Info("loading model", "id", p.ID)
		go func() { done <- m.Run(mctx) }()
		select {
		case <-ctx.Done():
			cancel()
			<-done
			h.setCurrent(nil, "")
			return nil
		case err := <-done:
			cancel()
			h.setCurrent(nil, "")
			if ctx.Err() != nil {
				return nil
			}
			return err
		case <-h.wake:
			h.log().Info("stopping model", "id", p.ID)
			cancel()
			<-done
			h.setCurrent(nil, "")
		}
	}
}

func (h *ModelHost) setCurrent(m Model, id string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.cur, h.curID = m, id
	if m == nil && h.stopped != nil {
		close(h.stopped)
		h.stopped = nil
	}
}

// WaitReady waits for the model Run started first; it returns at once if
// there is no active profile.
func (h *ModelHost) WaitReady(ctx context.Context) error {
	for {
		h.mu.Lock()
		m, started := h.cur, h.started
		h.mu.Unlock()
		if m != nil {
			return m.WaitReady(ctx)
		}
		if started {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
	}
}

// ActiveID is the profile whose llama-server runs now, or "".
func (h *ModelHost) ActiveID() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.curID
}

// Held reports that onboarding or tuning holds the model's memory; the
// scheduler starts no run meanwhile.
func (h *ModelHost) Held() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.held > 0
}

// Hold stops llama-server and keeps it stopped until release is called,
// so that onboarding can use its memory. It returns once llama-server has
// exited.
func (h *ModelHost) Hold(ctx context.Context) (release func(), err error) {
	h.init()
	h.mu.Lock()
	h.held++
	var wait chan struct{}
	if h.cur != nil {
		if h.stopped == nil {
			h.stopped = make(chan struct{})
		}
		wait = h.stopped
	}
	h.mu.Unlock()
	var once sync.Once
	release = func() {
		once.Do(func() {
			h.mu.Lock()
			h.held--
			h.mu.Unlock()
			h.signal()
		})
	}
	h.signal()
	if wait != nil {
		select {
		case <-wait:
		case <-ctx.Done():
			release()
			return nil, ctx.Err()
		}
	}
	return release, nil
}

// Reload asks for the primary to be loaded again from its profile, at the
// next Step at which no run uses the model.
func (h *ModelHost) Reload() {
	h.mu.Lock()
	h.pending = true
	h.mu.Unlock()
}

// Pending reports a reload that waits for the current run to end.
func (h *ModelHost) Pending() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.pending
}

// Step applies a pending reload when no run uses the model. The daemon
// calls it from its scheduler loop; it never blocks.
func (h *ModelHost) Step(ctx context.Context) {
	h.mu.Lock()
	pending := h.pending
	h.mu.Unlock()
	if !pending || (h.Idle != nil && !h.Idle(ctx)) {
		return
	}
	h.mu.Lock()
	h.pending = false
	h.mu.Unlock()
	h.signal()
}
