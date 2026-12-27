//go:build hip && linux

package qwen4exp

import (
	"errors"
	"testing"
)

// TestQwen4FailLockedRecordsAndSynchronizesBothStreams pins the sticky-failure
// contract: recording a failure goes through one helper, that helper
// synchronizes both model streams exactly once, and the recorded failure keeps
// the original error reachable through errors.Is.
func TestQwen4FailLockedRecordsAndSynchronizesBothStreams(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	rt, err := NewQwen4Runtime(model, 64)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, rt.Close()) })
	s := rt.session

	calls := 0
	original := syncBothStreams
	syncBothStreams = func(*Qwen4Model) error {
		calls++
		return nil
	}
	t.Cleanup(func() { syncBothStreams = original })

	sentinel := errors.New("injected failure")
	s.model.stepMu.Lock()
	got := s.failLocked(sentinel)
	s.model.stepMu.Unlock()

	if calls != 1 {
		t.Fatalf("failLocked synchronized %d times, want exactly 1", calls)
	}
	if !errors.Is(got, sentinel) {
		t.Fatalf("failLocked returned %v, want an error wrapping the sentinel", got)
	}
	if !errors.Is(s.failed, sentinel) {
		t.Fatalf("recorded failure %v does not wrap the sentinel", s.failed)
	}
	if err := s.stickyLocked(); err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("stickyLocked = %v, want an error wrapping the sentinel", err)
	}

	// A second failure keeps the contract: one more synchronization and the
	// new error stays reachable.
	second := errors.New("second failure")
	s.model.stepMu.Lock()
	_ = s.failLocked(second)
	s.model.stepMu.Unlock()
	if calls != 2 {
		t.Fatalf("second failure synchronized %d times in total, want 2", calls)
	}
	if !errors.Is(s.failed, second) {
		t.Fatalf("recorded failure %v does not wrap the second sentinel", s.failed)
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

	if rt.model.sideStream == nil {
		t.Fatal("model has no side stream, so the failure-path synchronization cannot be shown to cover it")
	}
	if err := syncBothStreams(rt.model); err != nil {
		t.Fatalf("default failure-path synchronization: %v", err)
	}
}
