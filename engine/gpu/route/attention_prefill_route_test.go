//go:build hip && linux

package route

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
