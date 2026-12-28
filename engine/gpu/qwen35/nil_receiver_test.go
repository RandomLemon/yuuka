//go:build hip && linux

package qwen35

import "testing"

// TestQwen35NilReceiverIsAnError pins the same nil-receiver surface qwen4exp
// gained: every public entry point that touches session state reports an error
// instead of panicking.
func TestQwen35NilReceiverIsAnError(t *testing.T) {
	var s *Session

	if s.Position() != 0 {
		t.Fatal("a nil session reported a position")
	}
	if s.GraphActive() {
		t.Fatal("a nil session reported an active graph")
	}
	if active, tried, reason, lastErr := s.GraphDiagnostics(); active || tried || reason != "" || lastErr != nil {
		t.Fatalf("a nil session reported graph diagnostics: %v %v %q %v", active, tried, reason, lastErr)
	}

	calls := map[string]func() error{
		"Decode":        func() error { _, err := s.Decode(1); return err },
		"Prefill":       func() error { _, err := s.Prefill([]int32{1}, true); return err },
		"PrefillLogits": func() error { _, err := s.PrefillLogits([]int32{1}); return err },
		"ProfileStep":   func() error { _, err := s.ProfileStep(1); return err },
		"ForwardTrace":  func() error { _, _, err := s.ForwardTrace([]int32{1}); return err },
		"Snapshot":      func() error { _, err := s.Snapshot(); return err },
		"Restore":       func() error { return s.Restore(nil) },
		"SetPosition":   func() error { return s.SetPosition(0) },
		"Reset":         func() error { return s.Reset() },
	}
	for name, call := range calls {
		if err := call(); err == nil {
			t.Errorf("%s on a nil session returned no error", name)
		}
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close on a nil session = %v, want nil", err)
	}
}
