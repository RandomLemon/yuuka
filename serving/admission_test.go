package serving

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
)

type admissionSlowBackend struct {
	Backend
	delay time.Duration
}

func (b *admissionSlowBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	seq, err := b.Backend.NewSession(table, capacity, position, state)
	if err != nil {
		return nil, err
	}
	return &admissionSlowSeq{Sequence: seq, delay: b.delay}, nil
}

type admissionSlowSeq struct {
	Sequence
	delay time.Duration
}

func (s *admissionSlowSeq) Prefill(tokens []int32, final bool) ([]float32, error) {
	time.Sleep(s.delay)
	return s.Sequence.Prefill(tokens, final)
}

func (s *admissionSlowSeq) Decode(token int32) ([]float32, error) {
	time.Sleep(s.delay)
	return s.Sequence.Decode(token)
}

func TestReserveAdmissionConcurrentNoOversell(t *testing.T) {
	h := newTinyHarness(t)
	backend, err := newTestQwen35Backend(h.model, "reserve-ledger-test", 16, 16) // 16 blocks of 16 tokens
	if err != nil {
		t.Fatal(err)
	}
	m, err := NewManager(backend, h.tok, Options{
		ContextSize: 256,
		Scheduler:   scheduler.Config{MaxActive: 4, MaxQueue: 8, RequestTimeout: time.Second},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	// Non-mutating single-request check still succeeds for a small request.
	if err := m.CheckAdmission(16, 16); err != nil {
		t.Fatalf("CheckAdmission single request: %v", err)
	}

	const workers = 32
	var wg sync.WaitGroup
	var mu sync.Mutex
	var releases []func()
	var badErrs []error
	start := make(chan struct{})
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			// 32 tokens prompt + 16 output = 48 tokens = 3 blocks; pool fits at most 5.
			rel, err := m.ReserveAdmission(32, 16)
			mu.Lock()
			defer mu.Unlock()
			if err == nil {
				releases = append(releases, rel)
			} else if !errors.Is(err, scheduler.ErrCapacity) {
				badErrs = append(badErrs, err)
			}
		}()
	}
	close(start)
	wg.Wait()
	if len(badErrs) > 0 {
		t.Fatalf("ReserveAdmission unexpected errors: %v", badErrs)
	}
	if len(releases) != 5 {
		t.Fatalf("reserved winners = %d, want exactly 5 (15/16 blocks)", len(releases))
	}
	// Only 1 block of headroom remains: a 1-block reservation fits, a 2-block one does not.
	if rel, err := m.ReserveAdmission(16, 16); err == nil {
		rel()
		t.Fatal("2-block reservation succeeded with only 1 block of headroom")
	}
	relOne, err := m.ReserveAdmission(8, 8)
	if err != nil {
		t.Fatalf("remaining 1-block headroom reservation failed: %v", err)
	}
	relOne()
	relOne() // idempotent release

	for _, r := range releases {
		r()
		r()
	}
	full, err := m.ReserveAdmission(128, 128) // 256 positions = 16 blocks
	if err != nil {
		t.Fatalf("reservation after releasing all failed: %v", err)
	}
	full()
}

func TestManagerBurstReservationsPreventOversellAndAllowRetry(t *testing.T) {
	h := newTinyHarness(t)
	base, err := newTestQwen35Backend(h.model, "burst-reserve-test", 16, 16)
	if err != nil {
		t.Fatal(err)
	}
	m, err := NewManager(&admissionSlowBackend{Backend: base, delay: 20 * time.Millisecond}, h.tok, Options{
		ContextSize: 256,
		Scheduler: scheduler.Config{
			MaxActive: 8, MaxQueue: 64, PrefillChunk: 16, PrefillPerCycle: 4, DecodePerCycle: 8,
			RequestTimeout: time.Minute, QueueTimeout: 5 * time.Second,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	p := h.prompt(t, "hello world")
	bigPrompt := make([]int32, 0, 32)
	for len(bigPrompt) < 32 {
		bigPrompt = append(bigPrompt, p...)
	}
	bigPrompt = bigPrompt[:32]

	var peakUsed atomic.Int64
	stopWatch := make(chan struct{})
	watchDone := make(chan struct{})
	go func() {
		defer close(watchDone)
		for {
			select {
			case <-stopWatch:
				return
			default:
			}
			u := int64(m.Metrics().KV.Used)
			for {
				cur := peakUsed.Load()
				if u <= cur || peakUsed.CompareAndSwap(cur, u) {
					break
				}
			}
			time.Sleep(time.Millisecond)
		}
	}()

	var wg sync.WaitGroup
	errs := make([]error, 12)
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			res, err := m.Generate(context.Background(), Request{
				ID: "wave-" + string(rune('a'+i)), Prompt: bigPrompt, MaxTokens: 16, IgnoreEOS: true,
			})
			if err == nil && (res == nil || res.OutputTokens != 16) {
				err = errors.New("incomplete output for admitted request")
			}
			errs[i] = err
		}(i)
	}
	wg.Wait()
	close(stopWatch)
	<-watchDone
	if peakUsed.Load() > 16 {
		t.Fatalf("KV Used peaked at %d blocks (> pool 16)", peakUsed.Load())
	}
	succeeded, rejected := 0, 0
	var retryIDs []string
	for i, err := range errs {
		if err == nil {
			succeeded++
		} else if errors.Is(err, scheduler.ErrCapacity) {
			rejected++
			retryIDs = append(retryIDs, "wave-"+string(rune('a'+i)))
		} else {
			t.Fatalf("unexpected request error: %v", err)
		}
	}
	if succeeded == 0 || rejected == 0 {
		t.Fatalf("expected mixed admitted and reservation-rejected wave: ok=%d rejected=%d", succeeded, rejected)
	}
	for _, id := range retryIDs {
		res, err := m.Generate(context.Background(), Request{
			ID: "retry-" + id, Prompt: bigPrompt, MaxTokens: 16, IgnoreEOS: true,
		})
		if err != nil || res.OutputTokens != 16 {
			t.Fatalf("retry %s failed after release: res=%v err=%v", id, res, err)
		}
	}
}

func TestSubmittedHookRunsAfterBuildAndSkipsPreAdmissionFailures(t *testing.T) {
	h := newTinyHarness(t)
	backend, err := newTestQwen35Backend(h.model, "submitted-order-test", 4, 16) // 4 blocks total
	if err != nil {
		t.Fatal(err)
	}
	m, err := NewManager(backend, h.tok, Options{
		ContextSize: 64,
		Scheduler:   scheduler.Config{MaxActive: 1, MaxQueue: 8, RequestTimeout: time.Minute},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	// Reserve all 4 pool blocks: next request fails at Submit budget check.
	relAll, err := m.ReserveAdmission(48, 16) // 64 positions = 4 blocks
	if err != nil {
		t.Fatal(err)
	}
	var subCount atomic.Int32
	prompt := h.prompt(t, "hi")
	_, genErr := m.Generate(context.Background(), Request{
		ID: "blocked-by-ledger", Prompt: prompt, MaxTokens: 8,
		Submitted: func() { subCount.Add(1) },
	})
	if !errors.Is(genErr, scheduler.ErrCapacity) {
		t.Fatalf("ledger-rejected Generate error = %v, want ErrCapacity", genErr)
	}
	if subCount.Load() != 0 {
		t.Fatal("Submitted fired for a reservation-rejected request")
	}
	relAll()

	// Admitted request: Submitted fires once after table allocation and before first Sink.
	var mu sync.Mutex
	var order []string
	res, err := m.Generate(context.Background(), Request{
		ID: "ok", Prompt: prompt, MaxTokens: 3, IgnoreEOS: true,
		Submitted: func() {
			mu.Lock()
			order = append(order, "submitted")
			mu.Unlock()
		},
		Sink: func(int32, string) error {
			mu.Lock()
			order = append(order, "sink")
			mu.Unlock()
			return nil
		},
	})
	if err != nil || res == nil {
		t.Fatalf("admitted Generate failed: %v", err)
	}
	mu.Lock()
	if len(order) == 0 || order[0] != "submitted" {
		mu.Unlock()
		t.Fatalf("callback order = %v, want Submitted before first sink", order)
	}
	countSub := 0
	for _, e := range order {
		if e == "submitted" {
			countSub++
		}
	}
	mu.Unlock()
	if countSub != 1 {
		t.Fatalf("Submitted count = %d, want 1", countSub)
	}

	// Closed manager: Submit returns ErrClosed and Submitted never fires.
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	subCount.Store(0)
	_, genErr = m.Generate(context.Background(), Request{
		ID: "closed", Prompt: prompt, MaxTokens: 4,
		Submitted: func() { subCount.Add(1) },
	})
	if !errors.Is(genErr, scheduler.ErrClosed) {
		t.Fatalf("Generate on closed manager error = %v, want scheduler.ErrClosed", genErr)
	}
	if subCount.Load() != 0 {
		t.Fatal("Submitted fired on closed-manager rejection")
	}

	// Queue timeout before Build/admission: Submitted never fires and error
	// matches ErrQueueTimeout (as well as context.DeadlineExceeded).
	base2, err := newTestQwen35Backend(h.model, "queue-timeout-sub-test", 64, 16)
	if err != nil {
		t.Fatal(err)
	}
	m2, err := NewManager(&admissionSlowBackend{Backend: base2, delay: 120 * time.Millisecond}, h.tok, Options{
		ContextSize: 64,
		Scheduler: scheduler.Config{
			MaxActive: 1, MaxQueue: 8, QueueTimeout: 40 * time.Millisecond, RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m2.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	firstDone := make(chan struct{})
	go func() {
		defer close(firstDone)
		_, _ = m2.Generate(context.Background(), Request{
			ID: "slow-first", Prompt: prompt, MaxTokens: 3, IgnoreEOS: true,
		})
	}()
	admitDeadline := time.Now().Add(2 * time.Second)
	for m2.Metrics().Scheduler.Active == 0 && time.Now().Before(admitDeadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if m2.Metrics().Scheduler.Active == 0 {
		t.Fatal("first request was never admitted")
	}
	subCount.Store(0)
	_, genErr = m2.Generate(context.Background(), Request{
		ID: "queue-timeout", Prompt: prompt, MaxTokens: 4,
		Submitted: func() { subCount.Add(1) },
	})
	if !errors.Is(genErr, scheduler.ErrQueueTimeout) || !errors.Is(genErr, context.DeadlineExceeded) {
		t.Fatalf("queue timeout Generate error = %v, want ErrQueueTimeout wrapping DeadlineExceeded", genErr)
	}
	if subCount.Load() != 0 {
		t.Fatal("Submitted fired for a queue-timed-out request before Build")
	}
	<-firstDone
}
