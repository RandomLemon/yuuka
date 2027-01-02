//go:build hip && linux

package qwen4exp

import (
	"errors"
	"testing"
)

// TestQwen4FailRecordsAndSynchronizesBothStreams pins the sticky-failure
// contract: recording a failure goes through the shared session gate, that
// recording synchronizes both model streams exactly once, and the recorded
// failure keeps the original error reachable through errors.Is.
func TestQwen4FailLockedRecordsAndSynchronizesBothStreams(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	rt, err := NewQwen4Runtime(model, 64)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, rt.Close()) })
	s := rt.Session

	calls := 0
	original := syncBothStreams
	syncBothStreams = func(*Qwen4Model) error {
		calls++
		return nil
	}
	t.Cleanup(func() { syncBothStreams = original })

	sentinel := errors.New("injected failure")
	s.model.StepMu.Lock()
	got := s.Gate.Fail(sentinel, s.SyncFailure)
	s.model.StepMu.Unlock()

	if calls != 1 {
		t.Fatalf("recording a failure synchronized %d times, want exactly 1", calls)
	}
	if !errors.Is(got, sentinel) {
		t.Fatalf("recording a failure returned %v, want an error wrapping the sentinel", got)
	}
	if !errors.Is(s.Gate.Raw(), sentinel) {
		t.Fatalf("recorded failure %v does not wrap the sentinel", s.Gate.Raw())
	}
	if err := s.Gate.Err(); err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("sticky error = %v, want an error wrapping the sentinel", err)
	}
	if err := s.Gate.CheckReady(); err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("CheckReady = %v, want an error wrapping the sentinel", err)
	}

	// A second failure keeps the contract: one more synchronization and the
	// new error stays reachable.
	second := errors.New("second failure")
	s.model.StepMu.Lock()
	_ = s.Gate.Fail(second, s.SyncFailure)
	s.model.StepMu.Unlock()
	if calls != 2 {
		t.Fatalf("second failure synchronized %d times in total, want 2", calls)
	}
	if !errors.Is(s.Gate.Raw(), second) {
		t.Fatalf("recorded failure %v does not wrap the second sentinel", s.Gate.Raw())
	}
}

// TestQwen4DefaultSyncCoversBothStreams checks that the default
// synchronization a failure path performs covers the side stream as well as
// the main stream, which is what makes an in-flight shared-expert range safe to
// reuse after the error returns.
func TestQwen4DefaultSyncCoversBothStreams(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	rt, err := NewQwen4Runtime(model, 64)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, rt.Close()) })

	if rt.Model.sideStream == nil {
		t.Fatal("model has no side stream, so the failure-path synchronization cannot be shown to cover it")
	}
	if err := syncBothStreams(rt.Model); err != nil {
		t.Fatalf("default failure-path synchronization: %v", err)
	}
}
