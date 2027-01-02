//go:build hip && linux

package qwen4exp

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
)

// TestQwen4PrefillQSAVariant pins the P5.3/P5.5 QSA route selector: the
// production fast route uses the software-pipelined packed tiles with the
// pre-budget dense split, DisablePrefillQSADenseSplit keeps the P5.3
// whole-window choice, and DisablePrefillQSAPipeline keeps the pre-P5.3 route.
func TestQwen4PrefillQSAVariant(t *testing.T) {
	if got := qwen4QSAVariant(false, false); got != hip.QSADefault {
		t.Fatalf("default QSA variant = %v, want default", got)
	}
	if got := qwen4QSAVariant(false, true); got != hip.QSAPipeUnsplit {
		t.Fatalf("unsplit QSA variant = %v, want pipe unsplit", got)
	}
	if got := qwen4QSAVariant(true, false); got != hip.QSALegacy {
		t.Fatalf("legacy QSA variant = %v, want legacy", got)
	}
	if got := qwen4QSAVariant(true, true); got != hip.QSALegacy {
		t.Fatalf("legacy+unsplit QSA variant = %v, want legacy", got)
	}
}

// TestQwen4PrefillQSADenseSplitPlan checks that the planner wires the P5.5
// unsplit A/B option to the ABI 48 QSA route and leaves the default on route 0.
func TestQwen4PrefillQSADenseSplitPlan(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	routes := func(disable bool) []uint32 {
		r, err := NewQwen4RuntimeWithOptions(model, 256,
			core.Options{PrefillChunk: qwen4FastPrefillMinRows},
			Qwen4ExpOptions{
				PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{RowLimit: qwen4FastPrefillMinRows}, Attention: AttentionTuning{DisableDenseSplit: disable}},
			})
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		_, err = r.Forward(qwen4Tokens(qwen4FastPrefillMinRows))
		qwen4OK(t, err)
		plan := r.Session.plans.Production().Get(prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: qwen4FastPrefillMinRows})
		if plan == nil {
			t.Fatal("missing cached prefill plan")
		}
		var out []uint32
		for _, op := range plan.Ops() {
			if op.Code == opinfo.OpQSAAttention {
				out = append(out, op.Route)
			}
		}
		return out
	}
	gotDefault := routes(false)
	gotUnsplit := routes(true)
	if len(gotDefault) == 0 || len(gotUnsplit) != len(gotDefault) {
		t.Fatalf("QSA attention routes: default=%v unsplit=%v", gotDefault, gotUnsplit)
	}
	for i := range gotDefault {
		if gotDefault[i] != 0 || gotUnsplit[i] != opinfo.RouteQSAPipeUnsplit {
			t.Fatalf("QSA route %d: default=%d unsplit=%d", i, gotDefault[i], gotUnsplit[i])
		}
	}
}
