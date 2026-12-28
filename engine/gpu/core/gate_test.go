//go:build hip && linux

package core

import (
	"errors"
	"strings"
	"testing"
)

// TestSessionGateStickyFailureContract pins the gate contract both
// architectures share: recording synchronizes exactly once, keeps the original
// error reachable, reports the recovery message, and stays until an explicit
// Clear; a closed gate reports the closed message ahead of any failure.
func TestSessionGateStickyFailureContract(t *testing.T) {
	gate := NewSessionGate("gpu: test session is closed",
		"gpu: test session needs reset", "gpu: test session failed")

	if err := gate.CheckReady(); err != nil {
		t.Fatalf("fresh gate CheckReady = %v, want nil", err)
	}
	if gate.Failed() || gate.Raw() != nil || gate.Err() != nil {
		t.Fatal("fresh gate reports a failure")
	}

	calls := 0
	sync := func() error {
		calls++
		return nil
	}
	sentinel := errors.New("injected failure")
	got := gate.Fail(sentinel, sync)
	if calls != 1 {
		t.Fatalf("Fail synchronized %d times, want exactly 1", calls)
	}
	if !errors.Is(got, sentinel) {
		t.Fatalf("Fail returned %v, want an error wrapping the sentinel", got)
	}
	if !errors.Is(gate.Raw(), sentinel) {
		t.Fatalf("recorded failure %v does not wrap the sentinel", gate.Raw())
	}
	ready := gate.CheckReady()
	if ready == nil || !errors.Is(ready, sentinel) ||
		!strings.Contains(ready.Error(), "gpu: test session needs reset") {
		t.Fatalf("CheckReady = %v, want the recovery message wrapping the sentinel", ready)
	}

	// A second failure keeps the contract: one more synchronization and the new
	// error replaces the recorded one.
	second := errors.New("second failure")
	if got := gate.Fail(second, sync); !errors.Is(got, second) {
		t.Fatalf("second Fail returned %v, want the second sentinel", got)
	}
	if calls != 2 {
		t.Fatalf("second failure synchronized %d times in total, want 2", calls)
	}
	if errors.Is(gate.Raw(), sentinel) {
		t.Fatal("second failure did not replace the recorded failure")
	}

	// Clear is the only recovery.
	gate.Clear()
	if gate.Failed() || gate.CheckReady() != nil {
		t.Fatal("Clear left a sticky failure")
	}

	// A synchronization error is joined with the failure and never lost.
	syncErr := errors.New("synchronize failed")
	if got := gate.Fail(nil, func() error { return syncErr }); !errors.Is(got, syncErr) {
		t.Fatalf("Fail with only a synchronization error = %v, want the sync error", got)
	}

	// A failure path that produced no error at all still records the fallback.
	fallback := gate.Fail(nil, func() error { return nil })
	if fallback == nil || fallback.Error() != "gpu: test session failed" {
		t.Fatalf("Fail with no error = %v, want the fallback message", fallback)
	}

	// Record keeps an already-synchronized failure without synchronizing again.
	recorded := errors.New("already synchronized")
	if got := gate.Record(recorded); !errors.Is(got, recorded) {
		t.Fatalf("Record returned %v, want the recorded error", got)
	}
	if !errors.Is(gate.Raw(), recorded) {
		t.Fatalf("recorded failure = %v, want %v", gate.Raw(), recorded)
	}
}

// TestSessionGateClosedBeforeFailure pins that a closed session reports the
// closed message even when a failure is recorded, and that Close is idempotent.
func TestSessionGateClosedBeforeFailure(t *testing.T) {
	gate := NewSessionGate("gpu: test session is closed",
		"gpu: test session needs reset", "gpu: test session failed")
	gate.Fail(errors.New("injected"), func() error { return nil })
	gate.Close()
	gate.Close()
	if !gate.Closed() {
		t.Fatal("gate is not closed after Close")
	}
	if err := gate.CheckOpen(); err == nil || err.Error() != "gpu: test session is closed" {
		t.Fatalf("CheckOpen = %v, want the closed message", err)
	}
	if err := gate.CheckReady(); err == nil || err.Error() != "gpu: test session is closed" {
		t.Fatalf("CheckReady = %v, want the closed message ahead of the failure", err)
	}
}

// TestSessionGateZeroValue pins that a gate a test built as a struct literal
// still reports usable messages instead of panicking or reporting empty text.
func TestSessionGateZeroValue(t *testing.T) {
	var gate SessionGate
	if err := gate.CheckReady(); err != nil {
		t.Fatalf("zero gate CheckReady = %v, want nil", err)
	}
	failure := gate.Fail(nil, nil)
	if failure == nil || failure.Error() != defaultFallbackMessage {
		t.Fatalf("zero gate Fail = %v, want %q", failure, defaultFallbackMessage)
	}
	if err := gate.Err(); err == nil || !strings.Contains(err.Error(), defaultStickyMessage) {
		t.Fatalf("zero gate Err = %v, want the default recovery message", err)
	}
	gate.Close()
	if err := gate.CheckOpen(); err == nil || err.Error() != defaultClosedMessage {
		t.Fatalf("zero gate CheckOpen = %v, want %q", err, defaultClosedMessage)
	}
}
