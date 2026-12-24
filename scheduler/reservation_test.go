package scheduler

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"
)

// countingReserveBudget implements both Budget and ReservingBudget.
type countingReserveBudget struct {
	mu        sync.Mutex
	current   int
	acquired  int
	released  int
	limit     int
	budgetErr error
}

func (b *countingReserveBudget) CheckAdmission(int, int) error { return b.budgetErr }

func (b *countingReserveBudget) ReserveAdmission(prompt, output int) (func(), error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.budgetErr != nil {
		return nil, b.budgetErr
	}
	if b.limit > 0 && b.current+1 > b.limit {
		return nil, fmt.Errorf("%w: reservation limit", ErrCapacity)
	}
	b.current++
	b.acquired++
	var once sync.Once
	return func() {
		once.Do(func() {
			b.mu.Lock()
			b.current--
			b.released++
			b.mu.Unlock()
		})
	}, nil
}

func (b *countingReserveBudget) counts() (cur, acq, rel int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.current, b.acquired, b.released
}

func TestBudgetReservationReleasedOnAllPaths(t *testing.T) {
	b := &countingReserveBudget{}
	s, err := New(Config{
		MaxActive: 2, MaxQueue: 1, PrefillChunk: 4, PrefillPerCycle: 2, DecodePerCycle: 2,
		RequestTimeout: time.Second, QueueTimeout: time.Second, Budget: b,
	})
	if err != nil {
		t.Fatal(err)
	}

	// Fill the queue with MaxQueue=1 before Run: second submit passes budget
	// reservation then fails queue-full and must release its reservation.
	h1, err := s.Submit(context.Background(), Submission{
		ID: "one", PromptTokens: 4, MaxOutput: 2,
		Build: func(context.Context) (Task, error) { return newFakeTask("one", 4, 2), nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = s.Submit(context.Background(), Submission{
		ID: "queue-full", PromptTokens: 4, MaxOutput: 2,
		Build: func(context.Context) (Task, error) { return newFakeTask("qf", 4, 2), nil },
	})
	if !errors.Is(err, ErrQueueFull) {
		t.Fatalf("second submit error = %v, want ErrQueueFull", err)
	}
	if cur, acq, rel := b.counts(); cur != 1 || acq != 2 || rel != 1 {
		t.Fatalf("after queue-full reject counts = cur=%d acq=%d rel=%d, want 1/2/1", cur, acq, rel)
	}

	// Close before Run releases h1's queued reservation.
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	waitHandle(t, h1, time.Second)
	if cur, acq, rel := b.counts(); cur != 0 || acq != 2 || rel != 2 {
		t.Fatalf("after Close-before-Run counts = %d/%d/%d, want 0/2/2", cur, acq, rel)
	}

	// Running scheduler: normal completion and Build failure both release.
	b2 := &countingReserveBudget{}
	s2, err := New(Config{
		MaxActive: 4, MaxQueue: 8, PrefillChunk: 4, PrefillPerCycle: 4, DecodePerCycle: 4,
		RequestTimeout: time.Second, QueueTimeout: time.Second, Budget: b2,
	})
	if err != nil {
		t.Fatal(err)
	}
	go s2.Run(context.Background())
	defer s2.Close()

	okH, err := s2.Submit(context.Background(), Submission{
		ID: "ok", PromptTokens: 4, MaxOutput: 2,
		Build: func(context.Context) (Task, error) { return newFakeTask("ok", 4, 2), nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	badH, err := s2.Submit(context.Background(), Submission{
		ID: "build-fail", PromptTokens: 4, MaxOutput: 2,
		Build: func(context.Context) (Task, error) { return nil, ErrCapacity },
	})
	if err != nil {
		t.Fatal(err)
	}
	waitHandle(t, okH, 2*time.Second)
	waitHandle(t, badH, 2*time.Second)
	deadline := time.Now().Add(time.Second)
	for {
		if cur, acq, rel := b2.counts(); cur == 0 && acq == 2 && rel == 2 {
			break
		}
		if time.Now().After(deadline) {
			cur, acq, rel := b2.counts()
			t.Fatalf("running counts not released = %d/%d/%d, want 0/2/2", cur, acq, rel)
		}
		time.Sleep(2 * time.Millisecond)
	}

	// Limit rejection from ReserveAdmission must not call release.
	b3 := &countingReserveBudget{limit: 1}
	s3, err := New(Config{MaxActive: 1, MaxQueue: 4, Budget: b3})
	if err != nil {
		t.Fatal(err)
	}
	h3, err := s3.Submit(context.Background(), Submission{
		ID: "a", PromptTokens: 2, MaxOutput: 2,
		Build: func(context.Context) (Task, error) { return newFakeTask("a", 2, 2), nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = s3.Submit(context.Background(), Submission{
		ID: "b", PromptTokens: 2, MaxOutput: 2,
		Build: func(context.Context) (Task, error) { return newFakeTask("b", 2, 2), nil },
	})
	if !errors.Is(err, ErrCapacity) {
		t.Fatalf("reservation limit error = %v, want ErrCapacity", err)
	}
	if cur, acq, rel := b3.counts(); cur != 1 || acq != 1 || rel != 0 {
		t.Fatalf("limit-rejected counts = %d/%d/%d, want 1/1/0", cur, acq, rel)
	}
	_ = h3
	if err := s3.Close(); err != nil {
		t.Fatal(err)
	}
	if cur, _, _ := b3.counts(); cur != 0 {
		t.Fatalf("Close-before-Run did not release s3 reservation: cur=%d", cur)
	}
}

func TestSchedulerZeroAndNegativeConfigSemantics(t *testing.T) {
	if _, err := New(Config{MaxQueue: -1}); err == nil {
		t.Fatal("MaxQueue -1 accepted, want error")
	}
	if _, err := New(Config{RequestTimeout: -time.Second}); err == nil {
		t.Fatal("RequestTimeout -1s accepted, want error")
	}
	if _, err := New(Config{QueueTimeout: -time.Second}); err == nil {
		t.Fatal("QueueTimeout -1s accepted, want error")
	}

	// RequestTimeout=0 and QueueTimeout=0 disable deadlines; MaxQueue=0 rejects
	// pending work once MaxActive requests are already in flight or queued.
	s, err := New(Config{
		MaxActive: 2, MaxQueue: 0, RequestTimeout: 0, QueueTimeout: 0,
		PrefillChunk: 4, PrefillPerCycle: 1, DecodePerCycle: 1,
	})
	if err != nil {
		t.Fatalf("New with explicit zero timeouts/MaxQueue: %v", err)
	}
	if s.Limits().MaxQueue != 0 || s.Limits().RequestTimeout != 0 || s.Limits().QueueTimeout != 0 {
		t.Fatalf("Limits rewrote zero values: %+v", s.Limits())
	}
	go s.Run(context.Background())
	defer s.Close()

	gate := make(chan struct{})
	sub := func(id string) *Handle {
		h, err := s.Submit(context.Background(), Submission{
			ID: id, PromptTokens: 2, MaxOutput: 2,
			Build: func(context.Context) (Task, error) {
				return &gatedTask{id: id, gate: gate}, nil
			},
		})
		if err != nil {
			t.Fatalf("Submit %s: %v", id, err)
		}
		return h
	}
	h1 := sub("g1")
	h2 := sub("g2")
	if _, hasDeadline := h1.Context().Deadline(); hasDeadline {
		t.Fatal("RequestTimeout=0 attached a deadline")
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		s.mu.Lock()
		n := len(s.active)
		s.mu.Unlock()
		if n == 2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("two gated tasks did not become active")
		}
		time.Sleep(2 * time.Millisecond)
	}
	// Both active slots occupied and queue empty -> third request rejected (no queueing).
	_, err = s.Submit(context.Background(), Submission{
		ID: "g3", PromptTokens: 2, MaxOutput: 2,
		Build: func(context.Context) (Task, error) { return &gatedTask{id: "g3", gate: gate}, nil },
	})
	if !errors.Is(err, ErrQueueFull) {
		t.Fatalf("MaxQueue=0 overflow submit error = %v, want ErrQueueFull", err)
	}
	// Neither h1 nor h2 times out while queued/active without deadlines.
	select {
	case <-h1.Done():
		t.Fatal("RequestTimeout=0 request completed/timed out unexpectedly")
	case <-time.After(50 * time.Millisecond):
	}
	close(gate)
	waitHandle(t, h1, 2*time.Second)
	waitHandle(t, h2, 2*time.Second)
}

type gatedTask struct {
	id   string
	gate chan struct{}
}

func (t *gatedTask) PrefillOnce(ctx context.Context, budget int) (StepStats, bool, error) {
	select {
	case <-t.gate:
		return StepStats{PrefillTime: time.Millisecond}, true, nil
	case <-ctx.Done():
		return StepStats{}, false, ctx.Err()
	}
}
func (t *gatedTask) DecodeOnce(ctx context.Context) (StepStats, bool, error) {
	return StepStats{DecodeTime: time.Millisecond, OutputTokens: 1}, true, nil
}
func (t *gatedTask) Outcome() Outcome {
	return Outcome{FinishReason: "length", PromptTokens: 2, GeneratedTokens: 2}
}
func (t *gatedTask) Close() error { return nil }
