//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestMMQDirectRequiresAlignedSpans pins that the planner requests the direct
// int8 layout only for 16-byte aligned weight and activation spans. The plan
// field is what the native validator accepts and what the launcher executes,
// so an unaligned span must resolve to the generic tile in the plan instead of
// being downgraded behind the planner's back.
func TestMMQDirectRequiresAlignedSpans(t *testing.T) {
	dev := openTestDevice(t)
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	bufs := make([]*Buffer, 4)
	for i := range bufs {
		bufs[i], err = dev.Alloc(32 << 20)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = bufs[i].Close() })
	}

	// Q4_K 2560 -> 6144 at 128 rows is a measured direct cell.
	const nIn, nOut, rows = 2560, 6144, 128
	directField := func() int64 {
		t.Helper()
		ops := p.Ops()
		return ops[len(ops)-1].N[opinfo.OpGemmLayoutOrScratch]
	}

	decision, err := route.ResolveMMQDirectDecision(tensor.Q4_K, nIn, nOut, rows, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.AddGemmMmqDecisionAt(bufs[0], 0, bufs[1], 0, bufs[3], 0, bufs[2], 0,
		nIn, nOut, rows, tensor.Q4_K, decision); err != nil {
		t.Fatalf("aligned direct cell rejected: %v", err)
	}
	if got := directField(); got != 1 {
		t.Fatalf("aligned spans resolved direct = %d, want 1", got)
	}

	if err := p.AddGemmMmqDecisionAt(bufs[0], 0, bufs[1], 8, bufs[3], 0, bufs[2], 0,
		nIn, nOut, rows, tensor.Q4_K, decision); err != nil {
		t.Fatalf("unaligned activation span rejected: %v", err)
	}
	if got := directField(); got != 0 {
		t.Fatalf("unaligned activation span resolved direct = %d, want 0", got)
	}

	if err := p.AddGemmMmqDecisionAt(bufs[0], 4, bufs[1], 0, bufs[3], 0, bufs[2], 0,
		nIn, nOut, rows, tensor.Q4_K, decision); err != nil {
		t.Fatalf("unaligned weight span rejected: %v", err)
	}
	if got := directField(); got != 0 {
		t.Fatalf("unaligned weight span resolved direct = %d, want 0", got)
	}

	if err := p.AddGemmMmqDecisionAt(bufs[0], 16, bufs[1], 32, bufs[3], 0, bufs[2], 0,
		nIn, nOut, rows, tensor.Q4_K, decision); err != nil {
		t.Fatalf("16-byte aligned spans rejected: %v", err)
	}
	if got := directField(); got != 1 {
		t.Fatalf("16-byte aligned spans resolved direct = %d, want 1", got)
	}
}
