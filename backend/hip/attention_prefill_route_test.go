//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestAttentionPrefillPagedRoutePlanAccepted(t *testing.T) {
	dev := openTestDevice(t)
	bufs := make([]*Buffer, 5)
	for i := range bufs {
		buf, err := dev.Alloc(32 << 20)
		if err != nil {
			t.Fatal(err)
		}
		bufs[i] = buf
		t.Cleanup(func() { _ = buf.Close() })
	}

	const rows, capacity, blockSize = 64, 256, 16
	for _, tc := range []struct {
		name                    string
		heads, kvHeads, headDim int64
		dtype                   tensor.DType
		eligible                bool
	}{
		{"ratio 4 width 64 F32", 16, 4, 64, tensor.F32, true},
		{"ratio 4 width 128 F16", 16, 4, 128, tensor.F16, true},
		{"ratio 4 width 256 Q8_0", 16, 4, 256, tensor.Q8_0, true},
		{"ratio 8 width 256 F16", 32, 4, 256, tensor.F16, true},
		{"ratio 12 width 256 F32", 48, 4, 256, tensor.F32, false},
		{"width 96 F16", 16, 4, 96, tensor.F16, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			eligible := route.AttentionPrefillWMMAEligible(tc.heads, tc.kvHeads, tc.headDim,
				blockSize, tc.dtype, false)
			if eligible != tc.eligible {
				t.Fatalf("planner eligibility = %t, want %t", eligible, tc.eligible)
			}
			minRows, minPrefix, q8MinPosition := route.AttentionPrefillWMMAThresholds(tc.dtype, rows)
			p, err := dev.NewPlan()
			if err != nil {
				t.Fatal(err)
			}
			defer p.Close()
			if err := p.AddAttentionPrefillPagedResolvedAt(bufs[0], 0, bufs[1], bufs[2],
				bufs[3], 0, bufs[4], nil, int(tc.kvHeads), int(tc.heads), int(tc.headDim),
				int(tc.kvHeads*tc.headDim), rows, capacity, blockSize, 0.125, tc.dtype, 0, false,
				AttentionPrefillPagedRoute{
					Tiled: !eligible, WmmaMinRows: float32(minRows),
					RouteMinPrefix: float32(minPrefix), WmmaQ8MinPosition: float32(q8MinPosition),
				}); err != nil {
				t.Fatalf("plan rejected: %v", err)
			}
			op := p.Ops()[len(p.Ops())-1]
			tiled := op.Flags&PrefillFlagAttentionTiled != 0
			if tiled == tc.eligible {
				t.Fatalf("tiled flag = %t for eligible = %t", tiled, tc.eligible)
			}
		})
	}
}

// TestAttentionPrefillBLASRoute pins the planner-owned prefix threshold and the
// route a BLAS plan declares: rocBLAS when the chunk reaches the threshold and
// the tiled route otherwise, so the dispatch never selects a route the plan did
// not ask for.
func TestAttentionPrefillBLASRoute(t *testing.T) {
	for _, tc := range []struct {
		name                         string
		position, rows, displacement int64
		want                         bool
	}{
		{"short prefix", 0, 64, 0, false},
		{"threshold not reached", 1024, 512, 0, false},
		{"threshold reached", 1024, 1024, 0, true},
		{"displacement reaches it", 0, 64, 1984, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := route.AttentionPrefillBLASPreferred(route.AttentionPrefillBLASMinPrefix,
				tc.position, tc.rows, tc.displacement)
			if got != tc.want {
				t.Fatalf("blas preferred = %t, want %t", got, tc.want)
			}
		})
	}

	dev := openTestDevice(t)
	bufs := make([]*Buffer, 6)
	for i := range bufs {
		buf, err := dev.Alloc(32 << 20)
		if err != nil {
			t.Fatal(err)
		}
		bufs[i] = buf
		t.Cleanup(func() { _ = buf.Close() })
	}
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.AddAttentionPrefillPagedBlasOffsetFormatAt(bufs[0], 0, bufs[1], bufs[2],
		bufs[3], 0, bufs[4], bufs[5], 4, 16, 64, 256, 64, 256, 16, 0.125, 0,
		float32(route.AttentionPrefillBLASMinPrefix)); err != nil {
		t.Fatalf("blas plan rejected: %v", err)
	}
	op := p.Ops()[len(p.Ops())-1]
	if op.Flags&PrefillFlagAttentionTiled == 0 {
		t.Fatal("blas plan does not declare the tiled fallback route")
	}
}

// TestAttentionPrefillSplitFlag pins the ABI split flags the builder writes
// for each validated split count.
func TestAttentionPrefillSplitFlag(t *testing.T) {
	for splits, want := range map[int]uint32{0: 0, 1: 0x08, 2: 0x10, 4: 0x18} {
		got, err := attentionPrefillSplitFlag(splits)
		if err != nil || got != want {
			t.Errorf("attentionPrefillSplitFlag(%d)=0x%x,%v want 0x%x,nil", splits, got, err, want)
		}
	}
	if _, err := attentionPrefillSplitFlag(3); err == nil {
		t.Fatal("attentionPrefillSplitFlag accepted split count 3")
	}
}
