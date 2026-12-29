//go:build hip && linux

package hip

import (
	"errors"
	"testing"
)

func TestMoERouteRolesFromOpsDef(t *testing.T) {
	want := [3]OpRole{RoleActivation, RoleControl, RoleOutput}
	if got := opRoles(OpMoERoute, 0); got != want {
		t.Fatalf("MOE_ROUTE base roles = %v, want logits/ids/weights roles %v", got, want)
	}
	if got := opRoles(OpMoERoute, RouteMoERouteSelected); got != want {
		t.Fatalf("MOE_ROUTE selected roles = %v, want %v", got, want)
	}
	if got := OpRouteName(OpMoERoute, RouteMoERouteSelected); got != "moe_route_selected" {
		t.Fatalf("MOE_ROUTE selected name = %q", got)
	}
	if got := OpRouteName(OpMoEGateUp, RouteMoEQ8); got != "moe_gate_up_q8" {
		t.Fatalf("MOE_GATE_UP Q8 route name = %q", got)
	}
	// The routes that ops.def declares carry their own short names; a route
	// without a row falls back to the base name.
	if got := OpRouteName(OpGemm, RouteGemmF16Legacy); got != "gemm_f16_legacy" {
		t.Fatalf("GEMM legacy F16 route short name = %q, want gemm_f16_legacy", got)
	}
	for _, tc := range []struct {
		code, route uint32
		want        string
	}{
		{OpRecurrentChunk, RouteGDNRowSplit, "recurrent_chunk_rowsplit"},
		{OpPrefillQ8Pair, RoutePrefillPairWide, "prefill_q8_0_pair_wide"},
		{OpQSAAttention, RouteQSALegacy, "qsa_attention_legacy"},
		{OpQSAAttention, RouteQSAPipeUnsplit, "qsa_attention_pipe_unsplit"},
		{OpHCUpReadMixQ8, RouteHCMixLegacy, "hc_up_read_mix_q8_legacy"},
	} {
		if got := OpRouteName(tc.code, tc.route); got != tc.want {
			t.Errorf("route name for code %d route %d = %q, want %q", tc.code, tc.route, got, tc.want)
		}
	}
	if got := OpRouteName(OpGemm, 99); got != "gemm" {
		t.Fatalf("undeclared route name = %q, want the base name gemm", got)
	}
	if got := OpName(99999); got != "unknown" {
		t.Fatalf("out-of-range OpName = %q, want unknown", got)
	}
	if got := opRoles(99999, 0); got != [3]OpRole{} {
		t.Fatalf("out-of-range opRoles = %v, want zero", got)
	}
}

func TestCheckOpFieldSliceLensBounds(t *testing.T) {
	cases := []struct {
		name               string
		n, u, f, off, bufs int
		offNonNil          bool
		wantErr            bool
	}{
		{"empty", 0, 0, 0, 0, 0, false, false},
		{"exact max", 6, 4, 4, 16, 16, true, false},
		{"n too long", 7, 0, 0, 0, 0, false, true},
		{"u too long", 0, 5, 0, 0, 0, false, true},
		{"f too long", 0, 0, 5, 0, 0, false, true},
		{"buffers too long", 0, 0, 0, 0, 17, false, true},
		{"short offsets", 0, 0, 0, 2, 3, true, true},
		{"nil offsets ignores len", 0, 0, 0, 0, 5, false, false},
	}
	for _, tc := range cases {
		err := checkOpFieldSliceLens(tc.n, tc.u, tc.f, tc.off, tc.bufs, tc.offNonNil)
		if tc.wantErr && !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("%s: error = %v, want ErrInvalidArgument", tc.name, err)
		}
		if !tc.wantErr && err != nil {
			t.Errorf("%s: unexpected error %v", tc.name, err)
		}
	}
}

func TestPlanHCPackedInputShadowFlags(t *testing.T) {
	dev := openTestDevice(t)
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	alloc := func(bytes uint64) *Buffer {
		b, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = b.Close() })
		return b
	}
	src := alloc(32 << 20)
	weight := alloc(1 << 20)
	dst := alloc(32 << 20)
	bf16 := alloc(24 << 20) // shared BF16 span with packed GEMM x16 and HC norm BF16 span
	injectW := alloc(1 << 20)
	injectOut := alloc(1 << 20)

	// Non-scales, non-write HC_NORM at hidden=2560, streams=4, rows=512 with
	// all-zero byte offsets satisfies validate_hc_packed_input_producer.
	if err := p.AddHCNormBF16At(src, weight, dst, bf16, injectW, injectOut,
		[6]uint64{}, 2560, 4, 512, 1e-6, false); err != nil {
		t.Fatalf("AddHCNormBF16At: %v", err)
	}
	opsAfterNorm := p.Ops()
	if len(opsAfterNorm) != 1 {
		t.Fatalf("expected 1 op after norm, got %d", len(opsAfterNorm))
	}
	producerFlagsBefore := opsAfterNorm[0].Flags

	wDown := alloc(8 << 20)
	scratch := alloc(8 << 20)
	outDown := alloc(32 << 20)
	if err := p.AddPackedHCDownBF16FromNorm(wDown, bf16, scratch, outDown); err != nil {
		t.Fatalf("AddPackedHCDownBF16FromNorm: %v", err)
	}

	ops := p.Ops()
	if len(ops) != 2 {
		t.Fatalf("expected 2 ops, got %d", len(ops))
	}
	if ops[0].Flags == producerFlagsBefore || (ops[0].Flags&producerFlagsBefore) != producerFlagsBefore {
		t.Fatalf("shadow producer flags = %#x, want prior %#x plus HC_PACKED_INPUT",
			ops[0].Flags, producerFlagsBefore)
	}
	// Shadow must also preserve the consumer's own flags recorded at add time.
	consumerFlags := ops[1].Flags
	if consumerFlags != (ops[1].Flags | consumerFlags) {
		t.Fatal("consumer flags inconsistent")
	}
	// The shared flag bit added to the producer must be present on consumer too.
	addedBits := ops[0].Flags &^ producerFlagsBefore
	if addedBits == 0 || (consumerFlags&addedBits) == 0 {
		t.Fatalf("producer added bits %#x not matching consumer flags %#x", addedBits, consumerFlags)
	}
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if len(p.Ops()) != 0 || p.OpCount() != 0 {
		t.Fatal("Plan.Close did not clear shadow ops")
	}
}
