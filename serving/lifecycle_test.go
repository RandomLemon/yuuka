package serving

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
)

func mustBackend(t *testing.T, h *tinyHarness) Backend {
	t.Helper()
	b, err := newTestQwen35Backend(h.model, "lifecycle-test", 64, 16)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

type closeErrorBackend struct {
	Backend
	err error
}

func (b closeErrorBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	seq, err := b.Backend.NewSession(table, capacity, position, state)
	if err != nil {
		return nil, err
	}
	return closeErrorSequence{Sequence: seq, err: b.err}, nil
}

type closeErrorSequence struct {
	Sequence
	err error
}

func (s closeErrorSequence) Close() error {
	return errors.Join(s.Sequence.Close(), s.err)
}

func TestManagerExposesTaskTeardownErrors(t *testing.T) {
	h := newTinyHarness(t)
	backend := closeErrorBackend{Backend: mustBackend(t, h), err: errors.New("injected sequence close failure")}
	m := h.newStoppedManager(t, backend, 64, 64, false, scheduler.Config{MaxActive: 1, MaxQueue: 2})
	if err := m.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, err := m.Generate(context.Background(), Request{
		ID: "teardown-request", Prompt: h.prompt(t, "Hello"), MaxTokens: 2, IgnoreEOS: true,
	}); err != nil {
		t.Fatalf("generate with failing task close changed request semantics: %v", err)
	}
	metrics := m.Metrics()
	if metrics.Scheduler.TeardownErrors != 1 || metrics.TeardownErrors != 1 {
		t.Fatalf("teardown counters = scheduler %d serving %d, want 1",
			metrics.Scheduler.TeardownErrors, metrics.TeardownErrors)
	}
}

func TestManagerStartAfterCloseAndCloseBeforeStart(t *testing.T) {
	h := newTinyHarness(t)

	// Close before Start returns quickly and forbids a later Start.
	m := h.newStoppedManager(t, mustBackend(t, h), 64, 64, false, scheduler.Config{})
	done := make(chan error, 1)
	go func() { done <- m.Close() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Close before Start: %v", err)
		}
	case <-time.After(1 * time.Second):
		t.Fatal("Manager.Close before Start hung")
	}
	if err := m.Start(context.Background()); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("Start after Close error = %v, want closed error", err)
	}

	// Started manager closed twice then Start must also fail cleanly.
	m2 := h.newManager(t, 64, 16, 64, false, scheduler.Config{})
	if err := m2.Close(); err != nil {
		t.Fatal(err)
	}
	if err := m2.Close(); err != nil {
		t.Fatal(err)
	}
	if err := m2.Start(context.Background()); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("second manager Start after Close error = %v", err)
	}
}

func TestManagerCloseContextBounded(t *testing.T) {
	h := newTinyHarness(t)
	base := mustBackend(t, h)
	sb := &slowOnceBackend{
		Backend: base, delay: 250 * time.Millisecond,
		entered: make(chan struct{}), once: make(chan struct{}, 1),
	}
	m, err := NewManager(sb, h.tok, Options{
		ContextSize: 64,
		Scheduler:   scheduler.Config{MaxActive: 1, MaxQueue: 4, RequestTimeout: time.Minute},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	go func() {
		_, _ = m.Generate(context.Background(), Request{
			ID: "inflight-close", Prompt: h.prompt(t, "hello"), MaxTokens: 8, IgnoreEOS: true,
		})
	}()
	select {
	case <-sb.entered:
	case <-time.After(3 * time.Second):
		t.Fatal("decode never entered slow step")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	start := time.Now()
	if err := m.CloseContext(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Manager.CloseContext timeout error = %v, want context.DeadlineExceeded", err)
	}
	if elapsed := time.Since(start); elapsed > 150*time.Millisecond {
		t.Fatalf("Manager.CloseContext blocked %v past 30ms budget", elapsed)
	}
	closeDone := make(chan error, 1)
	go func() { closeDone <- m.Close() }()
	select {
	case cerr := <-closeDone:
		if cerr != nil {
			t.Fatalf("Close after bounded CloseContext: %v", cerr)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Manager.Close after bounded CloseContext hung")
	}
	if mt := m.Metrics(); mt.KV.Used != 0 || mt.Scheduler.Active != 0 {
		t.Fatalf("KV/active leaked after bounded close: %+v", mt)
	}
}

func TestManagerShutdownTimeoutBounded(t *testing.T) {
	h := newTinyHarness(t)
	base := mustBackend(t, h)
	sb := &slowOnceBackend{
		Backend: base, delay: 300 * time.Millisecond,
		entered: make(chan struct{}), once: make(chan struct{}, 1),
	}
	m, err := NewManager(sb, h.tok, Options{
		ContextSize: 64,
		Scheduler:   scheduler.Config{MaxActive: 1, MaxQueue: 4, RequestTimeout: time.Minute},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(context.Background()); err != nil {
		t.Fatal(err)
	}

	go func() {
		_, _ = m.Generate(context.Background(), Request{
			ID: "inflight", Prompt: h.prompt(t, "hello"), MaxTokens: 8, IgnoreEOS: true,
		})
	}()
	select {
	case <-sb.entered:
	case <-time.After(3 * time.Second):
		t.Fatal("decode never entered slow step")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	start := time.Now()
	err = m.Shutdown(ctx)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Manager.Shutdown timeout error = %v", err)
	}
	if time.Since(start) > 150*time.Millisecond {
		t.Fatalf("Manager.Shutdown blocked %v past 40ms timeout", time.Since(start))
	}
	// Close joins remaining background drain once the step finishes and must not hang.
	closeDone := make(chan error, 1)
	go func() { closeDone <- m.Close() }()
	select {
	case cerr := <-closeDone:
		if cerr != nil {
			t.Fatalf("Close after timeout shutdown: %v", cerr)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Manager.Close after Shutdown timeout hung")
	}
	if mt := m.Metrics(); mt.KV.Used != 0 || mt.Scheduler.Active != 0 {
		t.Fatalf("KV/active leaked after shutdown+close: %+v", mt)
	}
}
