//go:build hip && linux

package qwen35

import (
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/memory"
)

// openValidationModel opens the tiny qwen35 fixture with a 16-block pool of
// 8-token blocks. It probes the device first and fails on any later error.
func openValidationModel(t *testing.T) *Model {
	t.Helper()
	qwen35RequireHIP(t)
	_, model, _, _ := tinyPrefillFixture(t, 64)
	m, err := Open(model, core.Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{})
	qwen35OK(t, err)
	t.Cleanup(func() { _ = m.Close() })
	return m
}

// TestSessionRejectsForeignAllocatorTable pins that a session only binds a
// block table from its own model allocator. A table from another allocator
// indexes a different pool, so its page ids would address unrelated KV memory.
func TestSessionRejectsForeignAllocatorTable(t *testing.T) {
	m := openValidationModel(t)

	other, err := memory.NewAllocator(16, 8)
	qwen35OK(t, err)
	table := memory.NewTable(other)
	qwen35OK(t, table.Cover(64))
	t.Cleanup(func() { table.Release() })

	if _, err := m.NewSession(table, 0, nil, core.SessionOptions{}); err == nil ||
		!strings.Contains(err.Error(), "model allocator") {
		t.Fatalf("foreign-allocator table: err = %v, want an allocator rejection", err)
	}
}

// TestSessionRejectsRepeatedPage pins that a block table may not map two
// positions to the same physical page. memory.Table.Share accepts a repeated
// id, so the session is the layer that has to reject it; otherwise two logical
// positions would write the same KV block.
func TestSessionRejectsRepeatedPage(t *testing.T) {
	m := openValidationModel(t)

	id, err := m.Allocator().Acquire()
	qwen35OK(t, err)
	qwen35OK(t, m.Allocator().Retain(id))
	table := memory.NewTable(m.Allocator())
	qwen35OK(t, table.Share([]int{id, id}))
	t.Cleanup(func() { table.Release() })

	if _, err := m.NewSession(table, 0, nil, core.SessionOptions{}); err == nil ||
		!strings.Contains(err.Error(), "repeated page") {
		t.Fatalf("repeated page: err = %v, want a repeated-page rejection", err)
	}
}

// TestSessionRejectsPositionWithoutState pins that a session cannot resume at
// a non-zero position without the recurrent-state snapshot that position
// depends on. Resuming with zeroed convolution and delta-net state would
// silently produce wrong logits.
func TestSessionRejectsPositionWithoutState(t *testing.T) {
	m := openValidationModel(t)

	table := memory.NewTable(m.Allocator())
	qwen35OK(t, table.Cover(64))
	t.Cleanup(func() { table.Release() })

	if _, err := m.NewSession(table, 3, nil, core.SessionOptions{}); err == nil ||
		!strings.Contains(err.Error(), "requires a state snapshot") {
		t.Fatalf("position without state: err = %v, want a snapshot requirement", err)
	}
}

// TestSessionAcceptsFreshTable is the control for the three rejections: a
// table from the model allocator with distinct pages at position zero still
// opens.
func TestSessionAcceptsFreshTable(t *testing.T) {
	m := openValidationModel(t)

	table := memory.NewTable(m.Allocator())
	qwen35OK(t, table.Cover(64))
	t.Cleanup(func() { table.Release() })

	s, err := m.NewSession(table, 0, nil, core.SessionOptions{})
	qwen35OK(t, err)
	t.Cleanup(func() { _ = s.Close() })
	if got := s.Position(); got != 0 {
		t.Fatalf("fresh session position = %d, want 0", got)
	}
}
