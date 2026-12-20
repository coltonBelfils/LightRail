package server

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coltonBelfils/lightrail/internal/store"
)

// hostModel is one fake llama-server: ready at once, running until its
// context ends.
type hostModel struct {
	id      string
	running *atomic.Int32
	err     error
	ready   chan struct{}
}

func (m *hostModel) Run(ctx context.Context) error {
	if m.err != nil {
		return m.err
	}
	if n := m.running.Add(1); n > 1 {
		panic("two llama-servers at once")
	}
	defer m.running.Add(-1)
	close(m.ready)
	<-ctx.Done()
	return nil
}

func (m *hostModel) WaitReady(ctx context.Context) error {
	select {
	case <-m.ready:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

type hostFixture struct {
	mu      sync.Mutex
	active  string
	loads   []string
	idle    atomic.Bool
	running atomic.Int32
	h       *ModelHost
}

func newHostFixture(t *testing.T, active string) *hostFixture {
	f := &hostFixture{active: active}
	f.idle.Store(true)
	f.h = &ModelHost{
		Active: func(context.Context) (store.ServerProfile, bool, error) {
			f.mu.Lock()
			defer f.mu.Unlock()
			return store.ServerProfile{ID: f.active}, f.active != "", nil
		},
		New: func(p store.ServerProfile) Model {
			f.mu.Lock()
			f.loads = append(f.loads, p.ID)
			f.mu.Unlock()
			return &hostModel{id: p.ID, running: &f.running, ready: make(chan struct{})}
		},
		Idle: func(context.Context) bool { return f.idle.Load() },
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- f.h.Run(ctx) }()
	t.Cleanup(func() {
		cancel()
		if err := <-done; err != nil {
			t.Errorf("Run: %v", err)
		}
		if n := f.running.Load(); n != 0 {
			t.Errorf("%d models still running", n)
		}
	})
	return f
}

func (f *hostFixture) setActive(id string) {
	f.mu.Lock()
	f.active = id
	f.mu.Unlock()
}

func (f *hostFixture) loaded() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.loads...)
}

func TestModelHostActivatesBetweenRuns(t *testing.T) {
	f := newHostFixture(t, "qwen")
	ctx := context.Background()
	if err := f.h.WaitReady(ctx); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "qwen running", func() bool { return f.h.ActiveID() == "qwen" && f.running.Load() == 1 })

	// A run is using the model: the new primary waits.
	f.idle.Store(false)
	f.setActive("deepseek")
	f.h.Reload()
	for range 5 {
		f.h.Step(ctx)
	}
	time.Sleep(50 * time.Millisecond)
	if id := f.h.ActiveID(); id != "qwen" || !f.h.Pending() {
		t.Fatalf("during a run: active %q, pending %v", id, f.h.Pending())
	}
	// The run ends.
	f.idle.Store(true)
	f.h.Step(ctx)
	waitFor(t, "deepseek running", func() bool { return f.h.ActiveID() == "deepseek" && f.running.Load() == 1 })
	if f.h.Pending() {
		t.Error("still pending")
	}
	if got := f.loaded(); len(got) != 2 || got[1] != "deepseek" {
		t.Errorf("loads %v", got)
	}
}

func TestModelHostHold(t *testing.T) {
	f := newHostFixture(t, "qwen")
	ctx := context.Background()
	waitFor(t, "qwen running", func() bool { return f.running.Load() == 1 })
	release, err := f.h.Hold(ctx)
	if err != nil {
		t.Fatal(err)
	}
	// Hold returns only once llama-server is gone, and nothing starts while
	// it is held, even on a reload.
	if n := f.running.Load(); n != 0 || !f.h.Held() || f.h.ActiveID() != "" {
		t.Fatalf("held: %d running, held %v, active %q", n, f.h.Held(), f.h.ActiveID())
	}
	f.h.Reload()
	f.h.Step(ctx)
	time.Sleep(50 * time.Millisecond)
	if f.running.Load() != 0 {
		t.Fatal("a model started while held")
	}
	// Two holders: the model comes back after both release.
	release2, err := f.h.Hold(ctx)
	if err != nil {
		t.Fatal(err)
	}
	release()
	release() // harmless
	time.Sleep(50 * time.Millisecond)
	if f.running.Load() != 0 {
		t.Fatal("started with one holder left")
	}
	release2()
	waitFor(t, "qwen back", func() bool { return f.running.Load() == 1 && f.h.ActiveID() == "qwen" })
}

func TestModelHostWithoutProfile(t *testing.T) {
	f := newHostFixture(t, "")
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := f.h.WaitReady(ctx); err != nil {
		t.Fatalf("WaitReady without a profile: %v", err)
	}
	if f.h.ActiveID() != "" {
		t.Fatal("a model without a profile")
	}
	// Hold with nothing running returns at once.
	release, err := f.h.Hold(ctx)
	if err != nil {
		t.Fatal(err)
	}
	release()
	// The first activation loads it.
	f.setActive("qwen")
	f.h.Reload()
	f.h.Step(ctx)
	waitFor(t, "qwen running", func() bool { return f.running.Load() == 1 })
}

func TestModelHostSupervisorGivesUp(t *testing.T) {
	want := errors.New("llama-server is not the pinned build")
	h := &ModelHost{
		Active: func(context.Context) (store.ServerProfile, bool, error) {
			return store.ServerProfile{ID: "x"}, true, nil
		},
		New: func(store.ServerProfile) Model { return &hostModel{err: want} },
	}
	if err := h.Run(context.Background()); !errors.Is(err, want) {
		t.Fatalf("Run: %v", err)
	}
}
