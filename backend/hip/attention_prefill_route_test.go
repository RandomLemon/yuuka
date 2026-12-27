//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestAttentionPrefillWMMAEligibleGeometry pins the geometry gate the planner
// uses to resolve the paged prefill attention route. The native validator
// enforces the same gate, so the table below is also asserted natively by
// tests/hip/attention_wmma_eligibility_test.cpp.
func TestAttentionPrefillWMMAEligibleGeometry(t *testing.T) {
	for _, tc := range []struct {
		name                               string
		heads, kvHeads, headDim, blockSize int64
		dtype                              tensor.DType
		allowRatio12                       bool
		want                               bool
	}{
		{"ratio 4 width 64 F32", 16, 4, 64, 16, tensor.F32, false, true},
		{"ratio 4 width 128 F16", 16, 4, 128, 16, tensor.F16, false, true},
		{"ratio 4 width 256 Q8_0", 16, 4, 256, 16, tensor.Q8_0, false, true},
		{"ratio 8 width 256 F16", 32, 4, 256, 16, tensor.F16, false, true},
		{"ratio 8 width 256 F32", 32, 4, 256, 16, tensor.F32, false, false},
		{"ratio 12 width 256 without opt-in", 48, 4, 256, 16, tensor.F32, false, false},
		{"ratio 12 width 256 with opt-in", 48, 4, 256, 16, tensor.F32, true, true},
		{"width 96", 16, 4, 96, 16, tensor.F16, false, false},
		{"width 512", 16, 4, 512, 16, tensor.F16, false, false},
		{"BF16 pool", 16, 4, 64, 16, tensor.BF16, false, false},
		{"zero block size", 16, 4, 64, 0, tensor.F32, false, false},
		{"indivisible heads", 16, 5, 64, 16, tensor.F32, false, false},
		{"zero kv heads", 16, 0, 64, 16, tensor.F32, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := AttentionPrefillWMMAEligible(tc.heads, tc.kvHeads, tc.headDim,
				tc.blockSize, tc.dtype, tc.allowRatio12)
			if got != tc.want {
				t.Fatalf("eligible = %t, want %t", got, tc.want)
			}
		})
	}
}

// TestAttentionPrefillWMMAThresholds pins the measured thresholds the planner
// writes into the plan, including the row-count special case the dispatch
// would otherwise have to evaluate.
func TestAttentionPrefillWMMAThresholds(t *testing.T) {
	for _, tc := range []struct {
		dtype                             tensor.DType
		rows                              int64
		minRows, minPrefix, q8MinPosition int64
	}{
		{tensor.F16, 64, 64, 256, 512},
		{tensor.F32, 1024, 64, 256, 512},
		{tensor.Q8_0, 512, 64, 256, 512},
		{tensor.Q8_0, 1024, 64, 256, 2048},
		{tensor.Q8_0, 2048, 64, 256, 512},
	} {
		minRows, minPrefix, q8MinPosition := AttentionPrefillWMMAThresholds(tc.dtype, tc.rows)
		if minRows != tc.minRows || minPrefix != tc.minPrefix || q8MinPosition != tc.q8MinPosition {
			t.Fatalf("%s rows=%d thresholds = (%d, %d, %d), want (%d, %d, %d)",
				tc.dtype, tc.rows, minRows, minPrefix, q8MinPosition,
				tc.minRows, tc.minPrefix, tc.q8MinPosition)
		}
	}
}

// TestAttentionPrefillPagedRoutePlanAccepted pins that the plan the builder
// produces is accepted by the native validator for every geometry in the
// matrix: an eligible geometry leaves the tiled flag clear, so the native
// geometry gate must agree with the Go one, and an ineligible geometry sets the
// flag. A Go gate more permissive than the native one fails here.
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
			p, err := dev.NewPlan()
			if err != nil {
				t.Fatal(err)
			}
			defer p.Close()
			if err := p.AddAttentionPrefillPagedFormatAt(bufs[0], 0, bufs[1], bufs[2],
				bufs[3], 0, bufs[4], int(tc.kvHeads), int(tc.heads), int(tc.headDim),
				int(tc.kvHeads*tc.headDim), rows, capacity, blockSize, 0.125, tc.dtype); err != nil {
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
			got := AttentionPrefillBLASPreferred(AttentionPrefillBLASMinPrefix,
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
		bufs[3], 0, bufs[4], bufs[5], 4, 16, 64, 256, 64, 256, 16, 0.125, 0); err != nil {
		t.Fatalf("blas plan rejected: %v", err)
	}
	op := p.Ops()[len(p.Ops())-1]
	if op.Flags&PrefillFlagAttentionTiled == 0 {
		t.Fatal("blas plan does not declare the tiled fallback route")
	}
}
