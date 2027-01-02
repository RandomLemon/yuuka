package scheduler

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"
)

func TestSchedulerCloseBeforeRunAndIdempotent(t *testing.T) {
	s, err := New(Config{MaxActive: 1, MaxQueue: 4, PrefillChunk: 8})
	if err != nil {
		t.Fatal(err)
	}
	h, err := s.Submit(context.Background(), Submission{
		ID: "queued-before-run", PromptTokens: 1, MaxOutput: 1,
		Build: func(context.Context) (Task, error) {
			return newFakeTask("q", 1, 1), nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	done := make(chan error, 1)
	go func() { done <- s.Close() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("Close before Run deadlocked on s.done")
	}
	// Second Close and Shutdown-after-Close are immediate and idempotent.
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if err := s.Shutdown(context.Background()); err != nil {
		t.Fatal(err)
	}
	select {
	case <-s.Done():
	default:
		t.Fatal("Done() not closed after Close")
	}
	if _, err := s.Submit(context.Background(), Submission{
		ID: "after-close", PromptTokens: 1, MaxOutput: 1, Build: func(context.Context) (Task, error) { return nil, nil },
	}); !errors.Is(err, ErrClosed) {
		t.Fatalf("Submit after Close = %v, want ErrClosed", err)
	}
	select {
	case <-h.Done():
	default:
		t.Fatal("queued handle before Run was not finished by Close before Run")
	}
	// A late Run call after Close must also return promptly and never close s.done twice.
	runDone := make(chan struct{})
	go func() {
		defer close(runDone)
		s.Run(context.Background())
	}()
	select {
	case <-runDone:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("Run after Close did not return promptly")
	}
}

func TestSchedulerCloseContextBoundsSlowDrain(t *testing.T) {
	s, err := New(Config{
		MaxActive: 1, MaxQueue: 4, PrefillChunk: 8,
		PrefillPerCycle: 1, DecodePerCycle: 1, RequestTimeout: time.Minute, QueueTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	task := newFakeTask("slow", 2, 4)
	task.stepDelay = 300 * time.Millisecond
	entered := make(chan struct{})
	var once atomic.Bool
	s.cfg.OnStep = func(st Step) {
		if len(st.Decode) > 0 && once.CompareAndSwap(false, true) {
			close(entered)
		}
	}
	go s.Run(context.Background())
	if _, err := s.Submit(context.Background(), Submission{
		ID: "slow-close", PromptTokens: 2, MaxOutput: 4,
		Build: func(context.Context) (Task, error) { return task, nil },
	}); err != nil {
		t.Fatal(err)
	}
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		t.Fatal("task never entered slow decode")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	start := time.Now()
	if err := s.CloseContext(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("CloseContext timeout error = %v, want context.DeadlineExceeded", err)
	}
	if elapsed := time.Since(start); elapsed > 160*time.Millisecond {
		t.Fatalf("CloseContext blocked %v past its 40ms budget", elapsed)
	}
	select {
	case <-s.Done():
	case <-time.After(3 * time.Second):
		t.Fatal("background scheduler drain never finished after CloseContext timeout")
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close after bounded CloseContext: %v", err)
	}
}

func TestSchedulerShutdownTimeoutReturnsPromptlyAndDrainsAsync(t *testing.T) {
	s, err := New(Config{
		MaxActive: 1, MaxQueue: 4, PrefillChunk: 8,
		PrefillPerCycle: 1, DecodePerCycle: 1, RequestTimeout: time.Minute, QueueTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	task := newFakeTask("slow", 2, 4)
	task.stepDelay = 350 * time.Millisecond // ignores ctx during the simulated device step
	entered := make(chan struct{})
	var once atomic.Bool
	s.cfg.OnStep = func(st Step) {
		if len(st.Decode) > 0 && once.CompareAndSwap(false, true) {
			close(entered)
		}
	}
	runCtx := context.Background()
	go s.Run(runCtx)

	h, err := s.Submit(context.Background(), Submission{
		ID: "slow", PromptTokens: 2, MaxOutput: 4,
		Build: func(context.Context) (Task, error) { return task, nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		t.Fatal("task never entered slow decode")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	start := time.Now()
	err = s.Shutdown(ctx)
	elapsed := time.Since(start)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Shutdown timeout error = %v, want context.DeadlineExceeded", err)
	}
	if elapsed > 180*time.Millisecond {
		t.Fatalf("Shutdown blocked %v past its 50ms timeout waiting on s.Close", elapsed)
	}
	// Background drain must still join observably via Done() and close the task.
	select {
	case <-s.Done():
	case <-time.After(3 * time.Second):
		t.Fatal("background scheduler drain never finished")
	}
	if task.closedCount() != 1 {
		t.Fatalf("task Close count = %d, want 1", task.closedCount())
	}
	select {
	case <-h.Done():
	default:
		t.Fatal("handle Done not closed after drain")
	}
	_ = s.Close() // still idempotent and immediate after Run exit
}
