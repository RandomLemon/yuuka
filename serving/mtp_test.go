package serving

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
)

// fakeMTPBackend wraps a local backend with the optional speculative surface
// so the serving task/manager MTP contract is covered without a HIP device.
type fakeMTPBackend struct {
	Backend
	available     bool
	bytes         uint64
	resumeMutates bool
	copies        atomic.Int64
	cycleEntered  chan struct{}
	cycleRelease  chan struct{}
}

const fakeMTPSnapshotMagic = "FMTP"

func (b *fakeMTPBackend) MTPAvailable() bool      { return b.available }
func (b *fakeMTPBackend) MTPSessionBytes() uint64 { return b.bytes }
func (b *fakeMTPBackend) MTPResumeMutatesLastBlock() bool {
	return b.resumeMutates
}

func (b *fakeMTPBackend) CopyBlock(dst, src int) error {
	b.copies.Add(1)
	return b.Backend.CopyBlock(dst, src)
}

func (b *fakeMTPBackend) MTPPrefixReady(state []byte) bool {
	return b.available && strings.HasPrefix(string(state), fakeMTPSnapshotMagic)
}

func (b *fakeMTPBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	if strings.HasPrefix(string(state), fakeMTPSnapshotMagic) {
		state = state[len(fakeMTPSnapshotMagic):]
	}
	seq, err := b.Backend.NewSession(table, capacity, position, state)
	if err != nil {
		return nil, err
	}
	return &fakeMTPSequence{
		Sequence: seq, available: b.available,
		cycleEntered: b.cycleEntered, cycleRelease: b.cycleRelease,
	}, nil
}

type fakeMTPSequence struct {
	Sequence
	available    bool
	cycleEntered chan struct{}
	cycleRelease chan struct{}
	cycleOnce    sync.Once
}

func (s *fakeMTPSequence) MTPAvailable() bool { return s.available }

func (s *fakeMTPSequence) SnapshotMTP() ([]byte, error) {
	snapshot, err := s.Snapshot()
	if err != nil {
		return nil, err
	}
	return append([]byte(fakeMTPSnapshotMagic), snapshot...), nil
}

func (s *fakeMTPSequence) PrefillMTPStep(tokens []int32, final bool) ([]float32, error) {
	return s.Sequence.Prefill(tokens, final)
}

func (s *fakeMTPSequence) MTPDecodeCycle(ctx context.Context, anchor int32, limit int) (
	[]int32, int, int, int32, error) {
	if s.cycleRelease != nil {
		s.cycleOnce.Do(func() {
			if s.cycleEntered != nil {
				close(s.cycleEntered)
			}
		})
		<-s.cycleRelease
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, 0, 0, err
	}
	emit := make([]int32, 0, limit)
	cur := anchor
	for range limit {
		emit = append(emit, cur)
		logits, err := s.Decode(cur)
		if err != nil {
			return nil, 0, 0, 0, err
		}
		cur = int32(engine.Argmax(logits))
	}
	if limit == 0 {
		return nil, 0, 0, cur, nil
	}
	return emit, limit, limit - 1, cur, nil
}

func newFakeMTPBackend(t *testing.T, h *tinyHarness, available bool, bytes uint64) Backend {
	return newFakeMTPBackendWithResume(t, h, available, bytes, true)
}

func newFakeMTPBackendWithResume(t *testing.T, h *tinyHarness, available bool, bytes uint64, resumeMutates bool) *fakeMTPBackend {
	t.Helper()
	base, err := newTestQwen35Backend(h.model, "tiny-qwen35-mtp-test", 48, 8)
	if err != nil {
		t.Fatal(err)
	}
	return &fakeMTPBackend{Backend: base, available: available, bytes: bytes, resumeMutates: resumeMutates}
}

func newMTPTestManager(t *testing.T, h *tinyHarness, backend Backend, budget uint64, prefix bool, cfg scheduler.Config) *Manager {
	t.Helper()
	return newMTPTestManagerWithGrace(t, h, backend, budget, prefix, 0, cfg)
}

func newMTPTestManagerWithGrace(t *testing.T, h *tinyHarness, backend Backend, budget uint64, prefix bool, grace time.Duration, cfg scheduler.Config) *Manager {
	t.Helper()
	if cfg.MaxActive == 0 {
		cfg.MaxActive = 2
	}
	if cfg.MaxBatch == 0 {
		cfg.MaxBatch = cfg.MaxActive
	}
	if cfg.PrefillChunk == 0 {
		cfg.PrefillChunk = 4
	}
	if cfg.PrefillPerCycle == 0 {
		cfg.PrefillPerCycle = 1
	}
	if cfg.DecodePerCycle == 0 {
		cfg.DecodePerCycle = cfg.MaxActive
	}
	if cfg.RequestTimeout == 0 {
		cfg.RequestTimeout = time.Minute
	}
	manager, err := NewManager(backend, h.tok, Options{
		ContextSize: 96, PrefixEnabled: prefix, PrefixEntries: 8, PrefixCapacityBlocks: 48,
		MTPCheckpointBudgetBytes: budget, CancelGrace: grace, Scheduler: cfg,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = manager.Close() })
	return manager
}

func TestMTPBudgetHeldUntilTaskClosesAfterCancelGrace(t *testing.T) {
	h := newTinyHarness(t)
	backend := newFakeMTPBackendWithResume(t, h, true, 1024, true)
	backend.cycleEntered = make(chan struct{})
	backend.cycleRelease = make(chan struct{})
	manager := newMTPTestManagerWithGrace(t, h, backend, 4096, false, 40*time.Millisecond,
		scheduler.Config{MaxActive: 1, MaxQueue: 2})
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	reserved := func() uint64 {
		manager.mtpMu.Lock()
		defer manager.mtpMu.Unlock()
		return manager.mtpReservedBytes
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	type out struct {
		res *Result
		err error
	}
	done := make(chan out, 1)
	go func() {
		res, err := manager.Generate(ctx, Request{
			ID: "mtp-cancel-grace", Prompt: h.prompt(t, "Hello"), MaxTokens: 16,
			IgnoreEOS: true, Sink: func(int32, string) error { return nil },
			MTP: &MTPOptions{MaxDraft: 1},
		})
		done <- out{res, err}
	}()

	select {
	case <-backend.cycleEntered:
	case <-time.After(3 * time.Second):
		t.Fatal("MTP decode cycle never entered blocking step")
	}
	cancel()
	var got out
	select {
	case got = <-done:
	case <-time.After(250 * time.Millisecond):
		t.Fatal("Generate did not return within cancel grace while MTP step was blocked")
	}
	if !errors.Is(got.err, context.Canceled) {
		t.Fatalf("cancel grace error = %v, want wrapping context.Canceled", got.err)
	}
	if got := reserved(); got != 1024 {
		t.Fatalf("MTP budget released while task still alive: reserved=%d, want 1024", got)
	}
	close(backend.cycleRelease)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if reserved() == 0 && manager.sched.Metrics().Active == 0 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("MTP budget/active not released after blocked task finished: reserved=%d metrics=%+v",
		reserved(), manager.sched.Metrics())
}

func TestServingMTPMatchesPlain(t *testing.T) {
	h := newTinyHarness(t)
	prompt := h.prompt(t, "Hello world")
	for _, prefix := range []bool{false, true} {
		name := "cold"
		if prefix {
			name = "prefix"
		}
		t.Run(name, func(t *testing.T) {
			manager := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 1024), 4096, prefix, scheduler.Config{})
			if err := manager.Start(context.Background()); err != nil {
				t.Fatal(err)
			}
			plain, err := manager.Generate(context.Background(), Request{
				Prompt: prompt, MaxTokens: 7, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(plain.Tokens) != 7 || plain.FinishReason != "length" {
				t.Fatalf("plain output = %+v", plain)
			}
			var sumDraft, sumAccepted int
			for _, tc := range []struct {
				name string
				max  int
			}{{"depth1", 1}, {"depth4", 4}, {"clip", 20}} {
				result, err := manager.Generate(context.Background(), Request{
					Prompt: prompt, MaxTokens: 7, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
					MTP: &MTPOptions{MaxDraft: tc.max},
				})
				if err != nil {
					t.Fatalf("%s: %v", tc.name, err)
				}
				if len(result.Tokens) != 7 || result.FinishReason != "length" {
					t.Fatalf("%s output = %+v", tc.name, result)
				}
				if !slices.Equal(result.Tokens, plain.Tokens) {
					t.Fatalf("%s tokens %v, plain %v", tc.name, result.Tokens, plain.Tokens)
				}
				if result.DraftTokens <= 0 || result.AcceptedDraft < 0 || result.AcceptedDraft > result.DraftTokens {
					t.Fatalf("%s draft/accept = %d/%d", tc.name, result.DraftTokens, result.AcceptedDraft)
				}
				if tc.max == 1 && (result.DraftTokens != 7 || result.AcceptedDraft != 0) {
					t.Fatalf("%s draft/accept = %d/%d, want 7/0", tc.name, result.DraftTokens, result.AcceptedDraft)
				}
				sumDraft += result.DraftTokens
				sumAccepted += result.AcceptedDraft
				if !prefix && result.PrefixCacheHit {
					t.Fatalf("%s MTP request used a prefix hit without a cache", tc.name)
				}
			}
			if got := manager.Metrics().MTP; got.DraftTokens != uint64(sumDraft) || got.AcceptedDraft != uint64(sumAccepted) {
				t.Fatalf("MTP metrics = %+v, want %d/%d", got, sumDraft, sumAccepted)
			}
			if prefix {
				// A plain snapshot has no draft state, so the first MTP request
				// misses and inserts an MTP-ready prompt entry; later MTP
				// requests reuse that entry and still match the plain tokens.
				reused, err := manager.Generate(context.Background(), Request{
					Prompt: prompt, MaxTokens: 7, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
					MTP: &MTPOptions{MaxDraft: 2},
				})
				if err != nil {
					t.Fatal(err)
				}
				if !reused.PrefixCacheHit || reused.PrefixTokens != len(prompt) || !slices.Equal(reused.Tokens, plain.Tokens) {
					t.Fatalf("reused MTP result = %+v, want full prefix hit", reused)
				}
				if reused.DraftTokens <= 0 || reused.AcceptedDraft <= 0 {
					t.Fatalf("reused MTP draft/accept = %d/%d", reused.DraftTokens, reused.AcceptedDraft)
				}
				cached, err := manager.Generate(context.Background(), Request{
					Prompt: prompt, MaxTokens: 7, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
				})
				if err != nil {
					t.Fatal(err)
				}
				if !cached.PrefixCacheHit || !slices.Equal(cached.Tokens, plain.Tokens) {
					t.Fatalf("cached plain result = %+v, want prefix hit", cached)
				}
				if err := manager.Close(); err != nil {
					t.Fatal(err)
				}
				stats := manager.Metrics()
				if stats.KV.Used != 0 || stats.KV.Shared != 0 || stats.Scheduler.Active != 0 || stats.Prefix.Entries != 0 {
					t.Fatalf("prefix MTP cleanup left resources: %+v", stats)
				}
			} else {
				qwen4ServingReleased(t, manager)
			}
		})
	}
}

func TestServingMTPPrefixSuffix(t *testing.T) {
	h := newTinyHarness(t)
	manager := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 1024), 4096, true, scheduler.Config{})
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	base := h.prompt(t, "Hello world")
	long := h.prompt(t, "Hello world, the capital of France is")
	plainBase, err := manager.Generate(context.Background(), Request{
		Prompt: base, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	// The plain prompt cached a YQ4S snapshot without draft state, so the first
	// MTP request prefills fresh and replaces it with an MTP-ready snapshot.
	mtpBase, err := manager.Generate(context.Background(), Request{
		Prompt: base, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	if mtpBase.PrefixCacheHit || !slices.Equal(mtpBase.Tokens, plainBase.Tokens) {
		t.Fatalf("first MTP base = %+v, plain %+v", mtpBase, plainBase)
	}
	// A longer MTP prompt hits the cached base prefix, resumes the draft state
	// at the boundary, and prefills only the suffix.
	mtpLong, err := manager.Generate(context.Background(), Request{
		Prompt: long, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !mtpLong.PrefixCacheHit || mtpLong.PrefixTokens != len(base) {
		t.Fatalf("MTP suffix hit = %+v, want prefix %d", mtpLong, len(base))
	}
	// Compare against a fresh plain manager so the suffix result cannot inherit
	// the resumed draft state.
	fresh := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 1024), 4096, false, scheduler.Config{})
	if err := fresh.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	plainLong, err := fresh.Generate(context.Background(), Request{
		Prompt: long, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(mtpLong.Tokens, plainLong.Tokens) {
		t.Fatalf("MTP suffix tokens %v, fresh plain %v", mtpLong.Tokens, plainLong.Tokens)
	}
	// A plain request can restore the MTP envelope too, ignoring the draft
	// sidecar while reusing the target KV and snapshot.
	plainCached, err := manager.Generate(context.Background(), Request{
		Prompt: long, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !plainCached.PrefixCacheHit || !slices.Equal(plainCached.Tokens, plainLong.Tokens) {
		t.Fatalf("plain envelope reuse = %+v, want prefix hit and %v", plainCached, plainLong.Tokens)
	}
	if err := fresh.Close(); err != nil {
		t.Fatal(err)
	}
	if err := manager.Close(); err != nil {
		t.Fatal(err)
	}
	stats := manager.Metrics()
	if stats.KV.Used != 0 || stats.KV.Shared != 0 || stats.Scheduler.Active != 0 || stats.Prefix.Entries != 0 {
		t.Fatalf("prefix MTP suffix cleanup left resources: %+v", stats)
	}
}

func TestServingMTPInterleavedAndSmallBudget(t *testing.T) {
	h := newTinyHarness(t)
	backend := newFakeMTPBackend(t, h, true, 1024)
	manager := newMTPTestManager(t, h, backend, 2048, false, scheduler.Config{MaxActive: 2, MaxBatch: 2})
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	prompts := [][]int32{
		h.prompt(t, "Hello world"),
		h.prompt(t, "The capital of France is"),
	}
	want := make([][]int32, len(prompts))
	for i, ids := range prompts {
		result, err := manager.Generate(context.Background(), Request{
			Prompt: ids, MaxTokens: 6, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		want[i] = append([]int32(nil), result.Tokens...)
	}
	// The exact one-session budget admits one active MTP request at a time per
	// reservation, and the reservation is released after completion.
	for i, ids := range prompts {
		result, err := manager.Generate(context.Background(), Request{
			Prompt: ids, MaxTokens: 6, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
			MTP: &MTPOptions{MaxDraft: 3},
		})
		if err != nil {
			t.Fatalf("sequential MTP %d: %v", i, err)
		}
		if !slices.Equal(result.Tokens, want[i]) {
			t.Fatalf("MTP %d tokens %v, want %v", i, result.Tokens, want[i])
		}
	}

	// Two concurrent MTP requests interleave on the scheduler while both keep
	// their own device/session state and match the isolated continuations.
	type outcome struct {
		tokens []int32
		err    error
	}
	results := make(chan outcome, len(prompts))
	var wg sync.WaitGroup
	for _, ids := range prompts {
		wg.Add(1)
		go func(ids []int32) {
			defer wg.Done()
			result, err := manager.Generate(context.Background(), Request{
				Prompt: ids, MaxTokens: 6, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
				MTP: &MTPOptions{MaxDraft: 2},
			})
			if err != nil {
				results <- outcome{err: err}
				return
			}
			results <- outcome{tokens: result.Tokens}
		}(ids)
	}
	wg.Wait()
	close(results)
	matched := 0
	for result := range results {
		if result.err != nil {
			t.Fatal(result.err)
		}
		found := false
		for _, wantTokens := range want {
			if slices.Equal(result.tokens, wantTokens) {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("interleaved MTP tokens %v match no isolated continuation %v", result.tokens, want)
		}
		matched++
	}
	if matched != len(prompts) {
		t.Fatalf("matched %d interleaved MTP results, want %d", matched, len(prompts))
	}
	if got := manager.Metrics().Scheduler.MaxActiveObserved; got < 2 {
		t.Fatalf("interleaved MTP max active = %d, want 2", got)
	}

	// Concurrent MTP requests above the single-session budget must be rejected
	// before allocating session state.
	small := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 1024), 1023, false, scheduler.Config{})
	if err := small.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := small.Generate(context.Background(), Request{
		Prompt: prompts[0], MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	}); !errors.Is(err, ErrMTPCapacity) {
		t.Fatalf("small budget error = %v, want ErrMTPCapacity", err)
	}
	if small.Metrics().KV.Used != 0 || small.Metrics().Scheduler.Active != 0 {
		t.Fatalf("rejected MTP request left resources: %+v", small.Metrics())
	}

	zero := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 1024), 0, false, scheduler.Config{})
	if err := zero.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := zero.Generate(context.Background(), Request{
		Prompt: prompts[0], MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	}); err == nil || !strings.Contains(err.Error(), "budget") {
		t.Fatalf("zero budget error = %v, want budget error", err)
	}
}

func TestServingMTPValidationAndCancellation(t *testing.T) {
	h := newTinyHarness(t)
	prompt := h.prompt(t, "Hello world")
	manager := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 1024), 4096, false, scheduler.Config{})
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	nonGreedy, err := engine.NewSampler(engine.SamplerConfig{Temperature: 0.7, TopK: 10, Seed: 1}, h.tok.VocabSize())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.Generate(context.Background(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: nonGreedy, IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	}); err == nil || !strings.Contains(err.Error(), "greedy") {
		t.Fatalf("non-greedy error = %v, want greedy rejection", err)
	}

	unavailable := newMTPTestManager(t, h, newFakeMTPBackend(t, h, false, 1024), 4096, false, scheduler.Config{})
	if err := unavailable.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := unavailable.Generate(context.Background(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	}); err == nil || !errors.Is(err, ErrMTPUnsupported) {
		t.Fatalf("unavailable backend error = %v, want ErrMTPUnsupported", err)
	}
	if unavailable.Metrics().KV.Used != 0 {
		t.Fatalf("unavailable backend MTP request leaked blocks: %+v", unavailable.Metrics().KV)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var mu sync.Mutex
	emitted := 0
	_, err = manager.Generate(ctx, Request{
		Prompt: prompt, MaxTokens: 20, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 3},
		Sink: func(int32, string) error {
			mu.Lock()
			emitted++
			mu.Unlock()
			cancel()
			return nil
		},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled MTP error = %v, want context.Canceled", err)
	}
	deadline := time.Now().Add(time.Second)
	for manager.Metrics().KV.Used != 0 {
		if time.Now().After(deadline) {
			t.Fatalf("cancelled MTP request leaked blocks: %+v", manager.Metrics().KV)
		}
		time.Sleep(time.Millisecond)
	}
	if manager.Metrics().Scheduler.Active != 0 {
		t.Fatalf("cancelled MTP request still active: %+v", manager.Metrics().Scheduler)
	}
}
