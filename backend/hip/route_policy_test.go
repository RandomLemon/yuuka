//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestRouteCandidateCoverage pins the acceptance rule that every supported
// (dtype, operator class) pair exposes at least one route candidate and that a
// table-matched fast route always retains its portable fallback.
func TestRouteCandidateCoverage(t *testing.T) {
	shape := RouteShape{Rows: 128, K: 2048, N: 512}
	classes := []struct {
		class RouteOpClass
		ok    func(QuantTraits) bool
	}{
		{OpClassDensePrefill, func(t QuantTraits) bool { return t.HIPDense }},
		{OpClassDecodeMatvec, func(t QuantTraits) bool { return t.HIPDense }},
		{OpClassLMHead, func(t QuantTraits) bool { return t.HIPDense }},
		{OpClassMoEExperts, func(t QuantTraits) bool { return t.HIPMoE }},
		{OpClassMoEShared, func(t QuantTraits) bool { return t.HIPDense }},
	}
	for _, traits := range AllQuantTraits() {
		for _, tc := range classes {
			candidates := RouteCandidates(tc.class, "gfx1151", traits.DType, shape, 256, 8)
			if tc.ok(traits) {
				if len(candidates) == 0 {
					t.Errorf("%s/%s: no candidate route", traits.DType, tc.class)
				}
				if candidates[0].Class != tc.class {
					t.Errorf("%s/%s: first candidate class %s", traits.DType, tc.class, candidates[0].Class)
				}
				foundPortable := false
				for _, candidate := range candidates {
					if candidate.Portable {
						foundPortable = true
					}
				}
				if !foundPortable {
					t.Errorf("%s/%s: candidates %+v have no portable fallback", traits.DType, tc.class, candidates)
				}
			} else if len(candidates) != 0 {
				t.Errorf("%s/%s: unsupported pair returned %d candidates", traits.DType, tc.class, len(candidates))
			}
		}
	}
	// A measured F16 dense cell selects the fast route first and keeps the
	// portable fallback second.
	candidates := RouteCandidates(OpClassDensePrefill, "gfx1151", tensor.Q4_K, RouteShape{Rows: 512, K: 2048, N: 8192}, 0, 0)
	if len(candidates) < 2 || candidates[0].Path != PrefillF16 ||
		candidates[0].Numerical != NumericalFast || candidates[1].Portable != true {
		t.Fatalf("Q4_K measured cell candidates = %+v", candidates)
	}
	// The measured table covers the qwen4exp 16384-row measurement ceiling.
	if !DenseF16ShapeEligible("gfx1151", tensor.Q4_K, 4096, 2048, 8192) ||
		!DenseF16ShapeEligible("gfx1151", tensor.Q4_K, 16384, 2048, 8192) {
		t.Fatal("Q4_K large-row cells rejected by the measured table")
	}
	if DenseF16ShapeEligible("gfx1151", tensor.Q4_K, 16385, 2048, 8192) {
		t.Fatal("Q4_K cell above the measurement ceiling accepted")
	}
	// An unmeasured device takes only the portable route.
	other := RouteCandidates(OpClassDensePrefill, "other", tensor.Q4_K, RouteShape{Rows: 512, K: 2048, N: 8192}, 0, 0)
	if len(other) != 1 || other[0].Path != PrefillF16 && other[0].Path != PrefillWMMA && other[0].Path != PrefillMMQ {
		t.Fatalf("unmeasured device candidate = %+v", other)
	}
	if !other[0].Portable {
		t.Fatal("unmeasured device candidate is not marked portable")
	}
}

// TestDecodeStreamingCoversMixedDenseDtypes verifies that every dense HIP
// dtype selects the streaming decode route for the mixed checkpoint's
// 4096->2048 projection shape, and that the narrow beta/alpha shape stays on
// the per-row route unless the paired fast-route fusion is selected.
func TestDecodeStreamingCoversMixedDenseDtypes(t *testing.T) {
	for _, traits := range AllQuantTraits() {
		if !traits.HIPDense {
			continue
		}
		if got := SelectDecodeGemvPath(traits.DType, 4096, 2048, false); got != DecodeGemvStreaming {
			t.Errorf("%s 4096->2048 decode path = %s, want streaming", traits.DType, got)
		}
		if got := SelectDecodeGemvPath(traits.DType, 2048, 32, false); got != DecodeGemvPerRow {
			t.Errorf("%s narrow beta/alpha path = %s, want per-row", traits.DType, got)
		}
	}
}

// TestMoEF16AutoPolicy pins the measured row-dependent promotion of the IQ
// codebooks into the F16 expert route. Q4_K/Q5_K/Q6_K/Q8_0 keep the original
// row floor; IQ1_M has no quantized alternative and is promoted immediately;
// the remaining IQ codebooks promote only from the 512-row cell where the GSQ
// sweep beat the int8 WMMA route for every pair.
func TestMoEF16AutoPolicy(t *testing.T) {
	cases := []struct {
		gate, down tensor.DType
		rows       int64
		want       bool
	}{
		{tensor.Q4_K, tensor.Q5_K, 128, true},
		{tensor.Q8_0, tensor.Q8_0, 128, true},
		{tensor.Q4_K, tensor.Q5_K, 127, false},
		{tensor.IQ1M, tensor.IQ2XXS, 128, true},
		{tensor.IQ2XXS, tensor.IQ3S, 128, false},
		{tensor.IQ2XXS, tensor.IQ3S, 512, true},
		{tensor.IQ3S, tensor.IQ3S, 511, false},
		{tensor.IQ4NL, tensor.IQ4NL, 512, true},
		{tensor.IQ4XS, tensor.IQ3S, 512, true},
		{tensor.IQ1M, tensor.Q4_K, 128, true},
	}
	for _, tc := range cases {
		got := MoEF16AutoEligible(tc.gate, tc.down, tc.rows)
		if got != tc.want {
			t.Errorf("%s/%s rows=%d = %t, want %t", tc.gate, tc.down, tc.rows, got, tc.want)
		}
	}
}

// TestDenseF16ShapeTable pins the shape table cells independently of the
// planner wrapper.
func TestDenseF16ShapeTable(t *testing.T) {
	cases := []struct {
		dtype         tensor.DType
		rows, in, out int64
		want          bool
	}{
		{tensor.BF16, 128, 2048, 512, true},
		{tensor.BF16, 512, 2048, 8192, true},
		{tensor.BF16, 128, 2048, 128, false},
		{tensor.Q4_K, 128, 2048, 512, true},
		{tensor.Q4_K, 2048, 4096, 2048, true},
		{tensor.Q4_K, 4096, 2048, 8192, true},
		{tensor.Q4_K, 16384, 2048, 8192, true},
		{tensor.Q4_K, 16385, 2048, 8192, false},
		{tensor.Q5_K, 128, 512, 2048, true},
		{tensor.Q6_K, 512, 2048, 4096, true},
		{tensor.IQ4XS, 512, 2048, 8192, true},
		{tensor.IQ4XS, 512, 2048, 6144, false},
		{tensor.Q8_0, 128, 256, 8192, true},
		{tensor.Q8_0, 128, 4096, 2048, false},
		{tensor.Q8_0, 256, 4096, 2048, true},
		{tensor.Q4_K, 512, 256, 8192, false},
	}
	for _, tc := range cases {
		got := DenseF16ShapeEligible("gfx1151", tc.dtype, tc.rows, tc.in, tc.out)
		if got != tc.want {
			t.Errorf("%s %d %d->%d = %t, want %t", tc.dtype, tc.rows, tc.in, tc.out, got, tc.want)
		}
	}
}
