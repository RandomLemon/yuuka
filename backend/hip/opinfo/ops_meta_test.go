//go:build hip && linux

package opinfo

import "testing"

func TestMoERouteRolesFromOpsDef(t *testing.T) {
	want := [3]OpRole{RoleActivation, RoleControl, RoleOutput}
	if got := OpRoles(OpMoERoute, 0); got != want {
		t.Fatalf("MOE_ROUTE base roles = %v, want logits/ids/weights roles %v", got, want)
	}
	if got := OpRoles(OpMoERoute, RouteMoERouteSelected); got != want {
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
	if got := OpRoles(99999, 0); got != [3]OpRole{} {
		t.Fatalf("out-of-range OpRoles = %v, want zero", got)
	}
}
