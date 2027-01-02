//go:build hip && linux

package route

import (
	"slices"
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

// TestMMQDirectPolicyTableAndOverrides pins the measured direct int8 MMQ
// policy moved out of the former native mmq_policy.cpp table.
func TestMMQDirectPolicyTableAndOverrides(t *testing.T) {
	tileCases := []struct {
		nIn, nOut int64
		override  uint32
		want      uint32
	}{
		{8192, 256, 0, 32},
		{8192, 512, 0, 64},
		{4096, 256, 0, 64},
		{8192, 512, 32, 32},
		{8192, 256, 64, 64},
	}
	for _, tc := range tileCases {
		got, err := SelectMMQDirectTileJ(tc.nIn, tc.nOut, tc.override)
		if err != nil || got != tc.want {
			t.Errorf("SelectMMQDirectTileJ(%d,%d,%d)=%d,%v want %d,nil",
				tc.nIn, tc.nOut, tc.override, got, err, tc.want)
		}
	}
	if _, err := SelectMMQDirectTileJ(2560, 256, 16); err == nil {
		t.Fatal("SelectMMQDirectTileJ accepted override 16")
	}

	swizzleCases := []struct {
		dtype    tensor.DType
		nIn      int64
		nOut     int64
		rows     int64
		override uint32
		want     bool
	}{
		{tensor.Q4_K, 2048, 8192, 512, 0, true},
		{tensor.Q5_K, 2048, 8192, 4096, 0, true},
		{tensor.Q4_K, 2048, 8192, 4097, 0, false},
		{tensor.Q4_K, 2048, 8192 - 128, 512, 0, false},
		{tensor.Q4_K, 2048, 9000, 512, 0, false},
		{tensor.Q6_K, 2048, 8192, 512, 0, false},
		{tensor.Q6_K, 2560, 10240, 512, 0, true},
		{tensor.Q6_K, 2560, 12288, 512, 0, true},
		{tensor.Q6_K, 2560, 8192, 512, 0, false},
		{tensor.Q4_K, 2048, 4096, 512, 1, true},
		{tensor.Q6_K, 2560, 10240, 512, 2, false},
	}
	for _, tc := range swizzleCases {
		got, err := SelectMMQDirectSwizzle(tc.dtype, tc.nIn, tc.nOut, tc.rows, tc.override)
		if err != nil || got != tc.want {
			t.Errorf("SelectMMQDirectSwizzle(%s,%d,%d,%d,%d)=%v,%v want %v,nil",
				tc.dtype, tc.nIn, tc.nOut, tc.rows, tc.override, got, err, tc.want)
		}
	}
	if _, err := SelectMMQDirectSwizzle(tensor.Q4_K, 2048, 8192, 512, 3); err == nil {
		t.Fatal("SelectMMQDirectSwizzle accepted override 3")
	}

	shapeCases := []struct {
		dtype           tensor.DType
		nIn, nOut, rows int64
		want            bool
	}{
		{tensor.Q4_K, 2560, 6144, 64, true},
		{tensor.Q4_K, 2560, 6144, 1024, true},
		{tensor.Q4_K, 2560, 6144, 63, false},
		{tensor.Q4_K, 2560, 6144, 1025, false},
		{tensor.Q5_K, 2048, 8192, 512, true},
		{tensor.Q5_K, 2048, 8192, 511, false},
		{tensor.IQ4NL, 640, 2560, 64, true},
		{tensor.IQ4XS, 2560, 12288, 128, true},
		{tensor.Q8_0, 128, 128, 64, true},
		{tensor.Q8_0, 128, 128, 63, false},
		{tensor.Q8_0, 64, 128, 64, false},
		{tensor.Q8_0, 128, 64, 64, false},
	}
	for _, tc := range shapeCases {
		if got := MMQDirectShape(tc.dtype, tc.nIn, tc.nOut, tc.rows); got != tc.want {
			t.Errorf("MMQDirectShape(%s,%d,%d,%d)=%v want %v",
				tc.dtype, tc.nIn, tc.nOut, tc.rows, got, tc.want)
		}
	}

	decision, err := ResolveMMQDirectDecision(tensor.Q5_K, 2048, 8192, 512, 0, 0)
	if err != nil || !decision.Direct || decision.TileJ != 64 || !decision.Swizzle {
		t.Fatalf("ResolveMMQDirectDecision measured cell = %+v, %v", decision, err)
	}
	decision, err = ResolveMMQDirectDecision(tensor.Q8_0, 8192, 256, 128, 0, 0)
	if err != nil || !decision.Direct || decision.TileJ != 32 || decision.Swizzle {
		t.Fatalf("ResolveMMQDirectDecision Q8_0 cell = %+v, %v", decision, err)
	}
}

// TestAttentionPrefillSplitPolicy pins the measured split thresholds moved out
// of the native bridge dispatch.
func TestAttentionPrefillSplitPolicy(t *testing.T) {
	cases := []struct {
		rows       int64
		dtype      tensor.DType
		first      int64
		hasScratch bool
		want       int
	}{
		{512, tensor.F32, 6143, true, 0},
		{512, tensor.F32, 6144, true, 4},
		{512, tensor.F32, 14336, true, 4},
		{512, tensor.F32, 14337, true, 0},
		{64, tensor.F16, 7679, true, 0},
		{64, tensor.F16, 7680, true, 4},
		{513, tensor.F16, 7680, true, 4},
		{1024, tensor.F16, 6144, true, 4},
		{2048, tensor.F16, 14336, true, 4},
		{1024, tensor.F32, 6144, true, 0},
		{512, tensor.Q8_0, 8191, true, 0},
		{512, tensor.Q8_0, 8192, true, 4},
		{512, tensor.F16, 6144, false, 0},
		{511, tensor.F16, 14336, true, 0},
		{64, tensor.F32, 7680, true, 0},
		{64, tensor.Q8_0, 8192, true, 0},
		{17, tensor.F16, 6144, true, 0},
	}
	for _, tc := range cases {
		got := AttentionPrefillSplitCount(tc.rows, tc.dtype, tc.first, tc.hasScratch)
		if got != tc.want {
			t.Errorf("AttentionPrefillSplitCount(rows=%d,dtype=%s,first=%d,scratch=%v)=%d want %d",
				tc.rows, tc.dtype, tc.first, tc.hasScratch, got, tc.want)
		}
	}
}

// TestAttentionPrefillSplitRowSetsEnumeration enumerates the split-attention
// row sets and workspace scratch requirement from the single predicate.
func TestAttentionPrefillSplitRowSetsEnumeration(t *testing.T) {
	const capacity = int64(1 << 20)
	expected := func(dtype tensor.DType, first int64) []int64 {
		switch dtype {
		case tensor.F32:
			return []int64{512}
		case tensor.F16:
			if first >= 7680 {
				return []int64{64, 512, 513, 1024, 2048}
			}
			return []int64{512, 1024, 2048}
		case tensor.Q8_0:
			if first >= 8192 {
				return []int64{512}
			}
			return nil
		}
		return nil
	}
	for _, dtype := range []tensor.DType{tensor.F32, tensor.F16, tensor.Q8_0} {
		for _, first := range []int64{7000, 7680, 8192, 14336} {
			var got []int64
			for rows := int64(0); rows <= 2048; rows++ {
				if ResolveAttentionPrefillSplit(rows, dtype, first, capacity).Select {
					got = append(got, rows)
				}
			}
			want := expected(dtype, first)
			if !slices.Equal(got, want) {
				t.Errorf("selected rows dtype=%v first=%d = %v, want %v", dtype, first, got, want)
			}
		}
	}

	// Scratch requirement for workspaces of increasing maximum rows.
	for _, tt := range []struct {
		dtype    tensor.DType
		capacity int64
		minRows  int64
	}{
		{tensor.F32, capacity, 512},
		{tensor.F16, capacity, 64},
		{tensor.Q8_0, capacity, 512},
		{tensor.F32, 7000, 512},
		{tensor.F16, 7000, 512},
		{tensor.Q8_0, 7000, -1},
	} {
		for rows := int64(0); rows <= 2048; rows++ {
			got := ResolveAttentionPrefillSplit(rows, tt.dtype, 0, tt.capacity).NeedsScratch
			want := tt.minRows >= 0 && rows >= tt.minRows
			if got != want {
				t.Fatalf("NeedsScratch(dtype=%v capacity=%d rows=%d) = %v, want %v",
					tt.dtype, tt.capacity, rows, got, want)
			}
		}
	}
}

// TestSelectMoEMMQDirectAllFingerprint pins the measured IQ2_XXS checkpoint
// fingerprint of the MMQ MoE gate/up direct-all schedule.
func TestSelectMoEMMQDirectAllFingerprint(t *testing.T) {
	if !SelectMoEMMQDirectAll(tensor.IQ2XXS, 32, 512, 2048, 512) {
		t.Fatal("SelectMoEMMQDirectAll should match measured IQ2_XXS cell")
	}
	if SelectMoEMMQDirectAll(tensor.IQ2XXS, 64, 512, 2048, 512) ||
		SelectMoEMMQDirectAll(tensor.IQ2XS, 32, 512, 2048, 512) ||
		SelectMoEMMQDirectAll(tensor.IQ2XXS, 32, 513, 2048, 512) ||
		SelectMoEMMQDirectAll(tensor.IQ2XXS, 32, 512, 2560, 512) {
		t.Fatal("SelectMoEMMQDirectAll matched outside measured cell")
	}
}

// TestMeasuredCheckpointFingerprintCells pins the checkpoint-specific cells
// kept in the measured route tables: the compact 512-expert/top-10 assignment
// tile branch and the Q6_K 2560->10240/12288 swizzle branch. Moving either to a
// per-model capability declaration must update these assertions deliberately.
func TestMeasuredCheckpointFingerprintCells(t *testing.T) {
	for _, tc := range []struct {
		rows, experts, used int64
		want                int64
	}{
		{1023, 512, 10, 16},
		{1024, 512, 10, 32},
		{2047, 512, 10, 32},
		{2048, 512, 10, 64},
		{4096, 512, 10, 64},
		// Same row classes with a different checkpoint keep the generic table.
		{1024, 256, 8, 32},
		{2048, 256, 8, 32},
		{4096, 256, 8, 64},
	} {
		if got := moeAssignmentTile(tc.rows, tc.experts, tc.used); got != tc.want {
			t.Errorf("moeAssignmentTile(rows=%d experts=%d used=%d) = %d, want %d",
				tc.rows, tc.experts, tc.used, got, tc.want)
		}
	}
	for _, tc := range []struct {
		dtype    tensor.DType
		nIn      int64
		nOut     int64
		rows     int64
		override uint32
		want     bool
	}{
		{tensor.Q6_K, 2560, 10240, 128, 0, true},
		{tensor.Q6_K, 2560, 12288, 128, 0, true},
		{tensor.Q6_K, 2560, 10240, 512, 0, true},
		{tensor.Q6_K, 2560, 8192, 128, 0, false},
		{tensor.Q6_K, 2048, 10240, 512, 0, false},
		{tensor.Q4_K, 2560, 10240, 512, 0, true},
		{tensor.Q4_K, 2560, 10240, 512, 2, false},
	} {
		got, err := SelectMMQDirectSwizzle(tc.dtype, tc.nIn, tc.nOut, tc.rows, tc.override)
		if err != nil {
			t.Fatalf("SelectMMQDirectSwizzle(%s,%d,%d,%d,%d): %v",
				tc.dtype, tc.nIn, tc.nOut, tc.rows, tc.override, err)
		}
		if got != tc.want {
			t.Errorf("SelectMMQDirectSwizzle(%s,%d,%d,%d,%d) = %t, want %t",
				tc.dtype, tc.nIn, tc.nOut, tc.rows, tc.override, got, tc.want)
		}
	}
}
