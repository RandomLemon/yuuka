//go:build hip && linux

package qwen4exp

import (
	"context"
	"errors"
	"fmt"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestQwen4MTPTargetCheckpointAtomicRetry(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	s := rt.session
	m := s.model
	m.stepMu.Lock()

	// Fail the second NewPlan (save succeeds, restore fails) after ckpt buffer alloc.
	var calls int
	s.mtpCkptPlanHook = func() (*hip.Plan, error) {
		calls++
		if calls == 2 {
			return nil, errors.New("injected restore plan creation failure")
		}
		return m.device.NewPlan()
	}
	err = s.ensureMTPTargetCheckpointLocked()
	if err == nil || !strings.Contains(err.Error(), "injected restore plan") {
		m.stepMu.Unlock()
		t.Fatalf("expected injected restore plan error, got %v", err)
	}
	if s.mtpCkpt != nil || s.mtpSavePlan != nil || s.mtpRestorePlan != nil {
		m.stepMu.Unlock()
		t.Fatalf("failed checkpoint init left partial fields: ckpt=%v save=%v restore=%v",
			s.mtpCkpt != nil, s.mtpSavePlan != nil, s.mtpRestorePlan != nil)
	}
	// Retry with clean factory must build complete state and early-return cleanly.
	s.mtpCkptPlanHook = nil
	if err := s.ensureMTPTargetCheckpointLocked(); err != nil {
		m.stepMu.Unlock()
		t.Fatalf("retry checkpoint init after failure: %v", err)
	}
	if s.mtpCkpt == nil || s.mtpSavePlan == nil || s.mtpRestorePlan == nil {
		m.stepMu.Unlock()
		t.Fatal("retry did not install all three checkpoint fields")
	}
	if err := s.ensureMTPTargetCheckpointLocked(); err != nil {
		m.stepMu.Unlock()
		t.Fatalf("second complete ensure returned error: %v", err)
	}
	m.stepMu.Unlock()

	// Full MTP decode after retry succeeds.
	var emitted []int32
	_, _, _, _, err = s.MTPDecodeEmit(context.Background(), []int32{5, 9, 3, 7}, 2, 2, func(tok int32) (bool, error) {
		emitted = append(emitted, tok)
		return false, nil
	})
	if err != nil || len(emitted) != 2 {
		t.Fatalf("MTP decode after checkpoint retry: emitted=%v err=%v", emitted, err)
	}
	_ = rt.Close()
}

func TestQwen4MTPCallbackReentryDoesNotDeadlock(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	s := rt.session
	cleanUp := false
	t.Cleanup(func() {
		if cleanUp {
			_ = rt.Close()
		}
	})

	done := make(chan error, 1)
	go func() {
		_, _, _, _, err := s.MTPDecodeEmit(context.Background(), []int32{5, 9, 3, 7}, 3, 2,
			func(tok int32) (bool, error) {
				// Reentrant read-only calls lock m.stepMu; old implementation deadlocked.
				pos := s.Position()
				if pos < 0 {
					return false, errors.New("negative position")
				}
				if _, _, err := rt.SnapshotState(); err != nil {
					return false, fmt.Errorf("SnapshotState inside callback: %w", err)
				}
				return false, nil
			})
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("MTPDecodeEmit with reentrant callback failed: %v", err)
		}
		cleanUp = true
	case <-time.After(15 * time.Second):
		t.Fatal("MTP token callback deadlocked calling Position/SnapshotState under stepMu")
	}

	// Callback that closes the session must also return promptly without deadlock.
	s2rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	cleanUp2 := false
	t.Cleanup(func() {
		if cleanUp2 {
			_ = s2rt.Close()
		}
	})
	s2 := s2rt.session
	done2 := make(chan error, 1)
	go func() {
		_, _, _, _, err := s2.MTPDecodeEmit(context.Background(), []int32{5, 9, 3, 7}, 4, 2,
			func(tok int32) (bool, error) {
				return false, s2.Close()
			})
		done2 <- err
	}()
	select {
	case err := <-done2:
		if err == nil {
			t.Fatal("expected error after callback closed session")
		}
		cleanUp2 = true
	case <-time.After(10 * time.Second):
		t.Fatal("session Close inside MTP callback deadlocked")
	}
}

func TestQwen4MTPCancellationConsistentState(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	s := rt.session

	// Already cancelled ctx returns ctx.Err() without starting prefill.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, _, _, err = s.MTPDecodeEmit(ctx, []int32{5, 9, 3}, 4, 2, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("pre-cancelled MTPDecodeEmit error = %v, want context.Canceled", err)
	}

	// Cancel mid-cycle from the first callback: MTPDecodeEmit returns ctx.Err()
	// and does not poison the sticky failure (session remains usable for a fresh
	// reset run).
	cctx, ccancel := context.WithCancel(context.Background())
	_, _, _, _, err = s.MTPDecodeEmit(cctx, []int32{5, 9, 3, 7}, 6, 3, func(tok int32) (bool, error) {
		ccancel()
		return false, nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("mid-cycle cancelled MTPDecodeEmit error = %v, want context.Canceled", err)
	}
	s.model.stepMu.Lock()
	failed := s.gate.Raw()
	s.model.stepMu.Unlock()
	if failed != nil {
		t.Fatalf("ctx cancellation marked session failed: %v", failed)
	}
	// A fresh background MTPDecodeEmit succeeds cleanly (no half-restored state).
	_, _, _, _, err = s.MTPDecodeEmit(context.Background(), []int32{5, 9, 3, 7}, 2, 2, nil)
	if err != nil {
		t.Fatalf("subsequent clean MTPDecodeEmit after cancellation failed: %v", err)
	}
}

// TestQwen4GraphCaptureStateMachine pins the capture and replay transitions of
// the decode graph policy a qwen4exp session configures: one transient retry,
// an immediate retirement for an unsupported capture, a success that installs
// the graph, and a replay failure that retires capture. The state machine
// itself lives in engine/gpu/core; this test pins the qwen4exp configuration.
func TestQwen4GraphCaptureStateMachine(t *testing.T) {
	newPolicy := func() *core.GraphPolicy {
		p := core.NewGraphPolicy(true, 1, qwen4GraphMaxCaptureRetries, true)
		return &p
	}
	s := newPolicy()
	transient := errors.New("temporary capture failure")
	// First transient failure keeps capture possible so one retry can happen.
	s.NoteCapture(nil, transient)
	d := s.Diagnostics()
	if d.Retired || d.Retries != 1 || !errors.Is(d.LastErr, transient) {
		t.Fatalf("after first transient failure: retired=%v retries=%d err=%v", d.Retired, d.Retries, d.LastErr)
	}
	// Second transient failure exhausts retry budget and records reason.
	s.NoteCapture(nil, transient)
	d = s.Diagnostics()
	if !d.Retired || d.DisabledReason == "" || !errors.Is(d.LastErr, transient) {
		t.Fatalf("after retry exhaustion: retired=%v reason=%q err=%v", d.Retired, d.DisabledReason, d.LastErr)
	}

	// Unsupported failure disables immediately without retry.
	s2 := newPolicy()
	uns := fmt.Errorf("%w: position-dependent op", hip.ErrUnsupported)
	s2.NoteCapture(nil, uns)
	d = s2.Diagnostics()
	if !d.Retired || !strings.Contains(d.DisabledReason, "unsupported") || !errors.Is(d.LastErr, hip.ErrUnsupported) {
		t.Fatalf("unsupported capture state: retired=%v reason=%q err=%v", d.Retired, d.DisabledReason, d.LastErr)
	}

	// Success installs graph and clears disabled reason/error.
	g := new(hip.Graph)
	s.NoteCapture(g, nil)
	d = s.Diagnostics()
	if s.Graph() != g || !d.Retired || d.LastErr != nil || d.DisabledReason != "" {
		t.Fatalf("after success: graph=%v retired=%v lastErr=%v reason=%q", s.Graph(), d.Retired, d.LastErr, d.DisabledReason)
	}

	// Replay failure transition records error and clears graph handle reference.
	replayErr := errors.New("replay launch failed")
	s.Retire()
	s.NoteReplayFailure(replayErr)
	d = s.Diagnostics()
	if d.Active || !d.Retired || !errors.Is(d.LastErr, replayErr) || d.DisabledReason == "" {
		t.Fatalf("replay failure transition: active=%v retired=%v lastErr=%v reason=%q",
			d.Active, d.Retired, d.LastErr, d.DisabledReason)
	}

	// The session configuration re-arms after a reset with no live graph.
	s.Reset()
	if s.Diagnostics().Retired || s.ShouldCapture(0) != true {
		t.Fatal("reset did not re-arm the qwen4exp capture budget")
	}
}

func TestQwen4PLEPoolOwnedAndClosedByModel(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	s := rt.session
	if len(s.pleRowIDs) == 0 {
		qwen4OK(t, rt.Close())
		t.Skip("fixture has no PLE rows")
	}
	rowSize := len(s.pleRowIDs) * int(s.model.pleRowBytes)
	tokens := make([]int32, 128)
	dst := make([]byte, len(tokens)*rowSize)
	startsBefore := qwen4PLEPoolWorkerStarts()
	if _, err := s.gatherPLEBatch(dst, tokens, rowSize, nil); err != nil {
		qwen4OK(t, rt.Close())
		t.Fatal(err)
	}
	if delta := qwen4PLEPoolWorkerStarts() - startsBefore; delta != qwen4PLEWorkers {
		qwen4OK(t, rt.Close())
		t.Fatalf("first gather started %d workers, want %d per-model workers", delta, qwen4PLEWorkers)
	}
	qwen4OK(t, rt.Close())
	if _, err := rt.model.acquirePLEPool(); err == nil {
		t.Fatal("closed model still handed out its PLE pool")
	}
}

func TestQwen4PLEPoolReusesWorkersAndPureGatherIsIsolated(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	s := rt.session
	m := s.model

	rowSize := len(s.pleRowIDs) * int(m.pleRowBytes)
	if rowSize == 0 {
		t.Skip("fixture has no PLE rows")
	}
	tokens := make([]int32, 192)
	for i := range tokens {
		tokens[i] = int32((i*7)%50 + 1)
	}
	// Warm up package worker pool via direct large gather.
	dst1 := make([]byte, len(tokens)*rowSize)
	workers := make([]qwen4PLEHostWorker, qwen4PLEWorkers)
	prev1 := make([]int32, len(s.plePrev))
	copy(prev1, s.plePrev)
	nextA, err := s.gatherPLEHostPure(dst1, tokens, rowSize, len(s.pleRowIDs), prev1, workers)
	qwen4OK(t, err)

	// Pure gather must not touch committed history, shared session gather scratch,
	// or s.pleRowIDs contents, and works without holding m.stepMu.
	scratchBeforeNil := s.pleGatherScratch == nil
	idsBefore := slices.Clone(s.pleRowIDs)
	prevBefore := slices.Clone(s.plePrev)
	dst2 := make([]byte, len(tokens)*rowSize)
	nextB, err := s.gatherPLEHostPure(dst2, tokens, rowSize, len(s.pleRowIDs), prev1, workers)
	qwen4OK(t, err)
	if !slices.Equal(dst1, dst2) || !slices.Equal(nextA, nextB) {
		t.Fatal("pure gather non-deterministic or differed")
	}
	if !slices.Equal(s.plePrev, prevBefore) || !slices.Equal(s.pleRowIDs, idsBefore) {
		t.Fatal("pure gather mutated session history or rowIDs scratch")
	}
	if scratchBeforeNil && s.pleGatherScratch != nil {
		t.Fatal("pure gather allocated session-locked parallel scratch")
	}
	// Repeated batches must not start new worker goroutines after pool warm-up.
	startedBefore := qwen4PLEPoolWorkerStarts()
	for i := 0; i < 10; i++ {
		if _, err := s.gatherPLEHostPure(dst2, tokens, rowSize, len(s.pleRowIDs), prev1, workers); err != nil {
			t.Fatal(err)
		}
	}
	if delta := qwen4PLEPoolWorkerStarts() - startedBefore; delta != 0 {
		t.Fatalf("pure gather started %d new goroutines after pool warm-up, want 0", delta)
	}
}

func TestQwen4MTPCallbackMutatingSessionAbortsCleanly(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	s := rt.session

	// Callback calls session.Reset() which locks stepMu and changes stateSeq.
	// MTPDecodeEmit must not deadlock and must abort the run with an explicit error.
	done := make(chan error, 1)
	go func() {
		_, _, _, _, err := s.MTPDecodeEmit(context.Background(), []int32{5, 9, 3, 7}, 5, 2,
			func(tok int32) (bool, error) {
				return false, s.Reset()
			})
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "callback") {
			t.Fatalf("mutating callback error = %v, want explicit session-state-changed callback error", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("mutating callback (Reset) deadlocked")
	}
	// A fresh MTP run afterwards works cleanly (session not marked failed).
	_, _, _, _, err = s.MTPDecodeEmit(context.Background(), []int32{5, 9, 3, 7}, 2, 2, nil)
	if err != nil {
		t.Fatalf("fresh MTP run after mutating-callback abort failed: %v", err)
	}
}

func TestQwen4GraphDiagnosticsOnRuntime(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	rt, err := NewQwen4RuntimeWithOptions(model, 32,
		core.Options{EnableGraph: true, PrefillChunk: 1}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	prompt := qwen4Tokens(20)
	_, err = rt.Forward(prompt)
	qwen4OK(t, err)
	for i := 0; i < 4; i++ {
		_, err = rt.Step(int32(5 + i))
		qwen4OK(t, err)
	}
	active, tried, reason, lastErr := rt.session.GraphDiagnostics()
	if !active || !tried || reason != "" || lastErr != nil {
		t.Fatalf("GraphDiagnostics = active=%v tried=%v reason=%q err=%v, want active healthy graph", active, tried, reason, lastErr)
	}
}

func TestQwen4PrefillConcurrentCloseNotBlocked(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	rt, err := NewQwen4RuntimeWithOptions(model, 512,
		core.Options{PrefillChunk: 32}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { _ = rt.Close() }()
	s := rt.session
	prompt := make([]int32, 384)
	for i := range prompt {
		prompt[i] = int32((i*11)%50 + 1)
	}
	prefillDone := make(chan error, 1)
	go func() {
		_, err := s.Prefill(prompt, true)
		prefillDone <- err
	}()
	// Close immediately from another goroutine: must not block behind a long
	// stepMu-held CPU gather, and Prefill must return promptly with an error or nil.
	closeStart := time.Now()
	closeErr := rt.Close()
	if time.Since(closeStart) > 3*time.Second {
		t.Fatalf("Close blocked %v behind Prefill", time.Since(closeStart))
	}
	select {
	case perr := <-prefillDone:
		_ = perr // Either completed before close or aborted with session closed; no hang/panic.
	case <-time.After(5 * time.Second):
		t.Fatal("Prefill did not return after concurrent Close")
	}
	if closeErr != nil {
		t.Fatalf("Close returned error: %v", closeErr)
	}
}
