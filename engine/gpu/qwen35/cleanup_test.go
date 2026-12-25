//go:build hip && linux

package qwen35

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
)

// TestModelCloseRejectsOpenSessions verifies that the qwen35 model enforces
// the same lifetime contract as the qwen4exp model: a close with a live
// session fails instead of releasing shared buffers underneath it, and the
// model closes normally once the session is gone.
func TestModelCloseRejectsOpenSessions(t *testing.T) {
	const capacity = 64
	_, model, _, _ := tinyPrefillFixture(t, capacity)
	m, err := Open(model, core.Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{})
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	closed := false
	t.Cleanup(func() {
		if !closed {
			_ = m.Close()
		}
	})
	table := memory.NewTable(m.Allocator())
	if err := table.Cover(capacity); err != nil {
		t.Fatal(err)
	}
	defer table.Release()
	s, err := m.NewSession(table, 0, nil, core.SessionOptions{Capacity: capacity})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Close(); err == nil || !strings.Contains(err.Error(), "open sessions") {
		t.Fatalf("Close with an open session = %v, want an open-session error", err)
	}
	if m.closed {
		t.Fatal("a rejected close marked the model closed")
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("Close after the session closed: %v", err)
	}
	closed = true
}

// TestModelCloseJoinsCleanupErrors breaks the stream before closing the model
// so the final synchronization fails, and checks that the failure is reported
// through errors.Join instead of being swallowed.
func TestModelCloseJoinsCleanupErrors(t *testing.T) {
	const capacity = 64
	_, model, _, _ := tinyPrefillFixture(t, capacity)
	m, err := Open(model, core.Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{})
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	if err := m.stream.Close(); err != nil {
		t.Fatal(err)
	}
	err = m.Close()
	if err == nil || !strings.Contains(err.Error(), "stream is closed") {
		t.Fatalf("Close = %v, want the joined stream failure", err)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("second Close = %v, want nil after the first one completed", err)
	}
}
