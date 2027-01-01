//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
)

// TestGDNRowSplitPlan pins the ABI 47 RECURRENT_CHUNK route selector: the
// default variant marshals to route 0, GDNRowSplit to route 1, and unknown or
// mutually exclusive combinations are rejected before plan insertion.
func TestGDNRowSplitPlan(t *testing.T) {
	dev := openTestDevice(t)
	const rows, groups, heads, state = int64(4), int64(1), int64(1), int64(128)
	const inner = heads * state
	const convDim = 2*groups*state + inner
	buf := func(elements int64) *Buffer {
		return testBuffer(t, dev, int(elements*4))
	}
	args := RecurrentChunkArgs{
		ConvState: buf(convDim * 3), State: buf(heads * state * state),
		QKV: buf(rows * convDim), Z: buf(rows * inner),
		Alpha: buf(rows * heads), Beta: buf(rows * heads),
		ConvWeights: buf(convDim * 4), DT: buf(heads), A: buf(heads),
		Norm: buf(state), Conv: buf(rows * convDim), Out: buf(rows * inner),
		Rows: rows, Groups: groups, Heads: heads, StateSize: state,
		ConvDim: convDim, Inner: inner, Kernel: 4, Eps: 1e-6,
		QScale: 1,
	}
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	mustHIP(t, plan.AddRecurrentChunkWithGate(args, GateSigmoid))
	args.Variant = GDNRowSplit
	mustHIP(t, plan.AddRecurrentChunkWithGate(args, GateSigmoid))
	ops := plan.Ops()
	if len(ops) != 2 || ops[0].Code != opinfo.OpRecurrentChunk || ops[0].Route != 0 ||
		ops[1].Code != opinfo.OpRecurrentChunk || ops[1].Route != opinfo.RouteGDNRowSplit {
		t.Fatalf("unexpected recurrent chunk ops: %+v", ops)
	}
	reject := func(name string, fn func() error) {
		t.Helper()
		if err := fn(); err == nil {
			t.Fatalf("AddRecurrentChunkWithGate accepted %s", name)
		}
	}
	reject("unknown variant", func() error {
		bad := args
		bad.Variant = GDNVariant(7)
		return plan.AddRecurrentChunkWithGate(bad, GateSigmoid)
	})
	reject("row-split prepared buffer", func() error {
		bad := args
		bad.Prepared = testBuffer(t, dev, int(rows*(convDim-inner+2*heads)*4))
		return plan.AddRecurrentChunkWithGate(bad, GateSigmoid)
	})
	reject("row-split chunk scratch", func() error {
		bad := args
		bad.Scratch = testBuffer(t, dev, 2*32*32*int(heads)*4)
		return plan.AddRecurrentChunkWithGate(bad, GateSigmoid)
	})
	reject("row-split narrow state", func() error {
		bad := args
		bad.StateSize = 64
		bad.Inner = heads * 64
		bad.ConvDim = 2*groups*64 + bad.Inner
		return plan.AddRecurrentChunkWithGate(bad, GateSigmoid)
	})
}
