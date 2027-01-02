//go:build hip && linux

package qwen35

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
)

func TestGraphFallbackOnDynamicFailure(t *testing.T) {
	const capacity = 64
	_, model, _, ids := tinyPrefillFixture(t, capacity)
	qwen35RequireHIP(t)
	m, err := Open(model, core.Options{
		Blocks:        16,
		BlockSize:     8,
		PrefillChunk:  16,
		EnableGraph:   true,
		GraphMinSteps: 1,
	}, Qwen35Options{})
	qwen35OK(t, err)
	defer m.Close()

	newSession := func(graph bool) (*Session, *memory.Table, []float32) {
		t.Helper()
		table := memory.NewTable(m.Allocator())
		if err := table.Cover(capacity); err != nil {
			t.Fatal(err)
		}
		session, err := m.NewSession(table, 0, nil, core.SessionOptions{
			Capacity:      capacity,
			EnableGraph:   graph,
			GraphMinSteps: 1,
		})
		if err != nil {
			table.Release()
			t.Fatal(err)
		}
		logits, err := session.Prefill(ids, true)
		if err != nil {
			session.Close()
			table.Release()
			t.Fatal(err)
		}
		return session, table, append([]float32(nil), logits...)
	}

	graphed, table, graphPrefill := newSession(true)
	defer func() {
		_ = graphed.Close()
		table.Release()
	}()
	reference, refTable, refPrefill := newSession(false)
	defer func() {
		_ = reference.Close()
		refTable.Release()
	}()

	first := int32(gputest.Top1(graphPrefill))
	if int32(gputest.Top1(refPrefill)) != first {
		t.Fatalf("prefill tokens differ")
	}

	graphedLogits, err := graphed.Decode(first)
	if err != nil {
		t.Fatal(err)
	}
	if !graphed.GraphActive() {
		t.Fatal("decode graph was not captured")
	}
	refLogits, err := reference.Decode(first)
	if err != nil {
		t.Fatal(err)
	}
	if diff := gputest.MaxDiff(graphedLogits, refLogits); diff > tolerances.Qwen35LogitMaxAbs {
		t.Fatalf("graph replay logits differ by %g", diff)
	}
	second := int32(gputest.Top1(graphedLogits))

	// Invalidate the dynamic parameter buffer. Replay must be abandoned and the
	// stream fallback must still match a plain session.
	if err := graphed.dyn.Close(); err != nil {
		t.Fatal(err)
	}
	fallbackLogits, err := graphed.Decode(second)
	if err != nil {
		t.Fatalf("fallback decode: %v", err)
	}
	if graphed.GraphActive() {
		t.Fatal("graph remained active after a failed replay")
	}
	refStepLogits, err := reference.Decode(second)
	if err != nil {
		t.Fatal(err)
	}
	if diff := gputest.MaxDiff(fallbackLogits, refStepLogits); diff > tolerances.Qwen35LogitMaxAbs {
		t.Fatalf("fallback logits differ by %g", diff)
	}
	if gputest.Top1(fallbackLogits) != gputest.Top1(refStepLogits) {
		t.Fatal("fallback produced a different token")
	}
}

func TestSessionBuffersAreNotRetainedByModel(t *testing.T) {
	const capacity = 48
	_, model, _, ids := tinyPrefillFixture(t, capacity)
	qwen35RequireHIP(t)
	m, err := Open(model, core.Options{
		Blocks:        8,
		BlockSize:     8,
		PrefillChunk:  16,
		EnableGraph:   false,
		GraphMinSteps: 1,
	}, Qwen35Options{})
	qwen35OK(t, err)
	defer m.Close()
	before := m.Allocations()
	for cycle := range 3 {
		table := memory.NewTable(m.Allocator())
		if err := table.Cover(capacity); err != nil {
			t.Fatal(err)
		}
		session, err := m.NewSession(table, 0, nil, core.SessionOptions{Capacity: capacity})
		if err != nil {
			table.Release()
			t.Fatal(err)
		}
		logits, err := session.Prefill(ids, true)
		if err != nil {
			session.Close()
			table.Release()
			t.Fatal(err)
		}
		if _, err := session.Decode(int32(gputest.Top1(logits))); err != nil {
			session.Close()
			table.Release()
			t.Fatal(err)
		}
		if err := session.Close(); err != nil {
			t.Fatal(err)
		}
		table.Release()
		if after := m.Allocations(); after != before {
			t.Fatalf("cycle %d grew model allocation list from %d to %d", cycle, before, after)
		}
	}
}
