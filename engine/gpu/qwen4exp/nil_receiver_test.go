//go:build hip && linux

package qwen4exp

import (
	"context"
	"testing"
)

// TestQwen4NilReceiverIsAnError pins that a nil session reports an error
// instead of panicking on every public entry point that touches session state,
// which is the surface qwen35 already had. A panic here would take down the
// serving process on a nil session instead of failing the request.
func TestQwen4NilReceiverIsAnError(t *testing.T) {
	var s *Qwen4Session

	if s.Position() != 0 {
		t.Fatal("a nil session reported a position")
	}
	if s.GraphActive() {
		t.Fatal("a nil session reported an active graph")
	}
	if active, tried, reason, lastErr := s.GraphDiagnostics(); active || tried || reason != "" || lastErr != nil {
		t.Fatalf("a nil session reported graph diagnostics: %v %v %q %v", active, tried, reason, lastErr)
	}
	if s.MTPAvailable() {
		t.Fatal("a nil session reported an MTP draft block")
	}

	calls := map[string]func() error{
		"Decode":         func() error { _, err := s.Decode(1); return err },
		"Prefill":        func() error { _, err := s.Prefill([]int32{1}, true); return err },
		"PrefillLogits":  func() error { _, err := s.PrefillLogits([]int32{1}); return err },
		"ProfileStep":    func() error { _, err := s.ProfileStep(1); return err },
		"ProfileChunk":   func() error { _, err := s.ProfileChunk([]int32{1}, true); return err },
		"ForwardTrace":   func() error { _, _, err := s.ForwardTrace([]int32{1}); return err },
		"Snapshot":       func() error { _, err := s.Snapshot(); return err },
		"Restore":        func() error { return s.Restore(nil) },
		"RestoreAt":      func() error { return s.RestoreAt(nil, 0) },
		"Reset":          func() error { return s.Reset() },
		"MTPStep":        func() error { _, _, err := s.MTPStep(1, 0, nil, false); return err },
		"HNextn":         func() error { _, err := s.HNextn(); return err },
		"QSASelection":   func() error { _, err := s.QSASelection(0, 1, 1); return err },
		"SnapshotMTP":    func() error { _, err := s.SnapshotMTP(); return err },
		"PrefillMTP":     func() error { _, err := s.PrefillMTP([]int32{1, 2}, 0); return err },
		"PrefillMTPStep": func() error { _, err := s.PrefillMTPStep([]int32{1}, true); return err },
		"MTPDecodeCycle": func() error { _, _, _, _, err := s.MTPDecodeCycle(context.Background(), 1, 1); return err },
		"MTPDraft":       func() error { _, err := s.MTPDraft(1); return err },
		"MTPDecode":      func() error { _, _, _, err := s.MTPDecode([]int32{1}, 1, 1); return err },
		"MTPDecodeTimed": func() error { _, _, _, _, _, err := s.MTPDecodeTimed([]int32{1}, 1, 1); return err },
		"MTPDecodeEmit": func() error {
			_, _, _, _, err := s.MTPDecodeEmit(context.Background(), []int32{1}, 1, 1, nil)
			return err
		},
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
