//go:build hip && linux

package qwen4exp

import (
	"fmt"
	"sort"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// knownSchemaGaps pins the slots that a builder writes today while the
// generated schema does not declare them. Each entry must be deleted together
// with the fix that removes the drift, and a new entry means a new drift.
//
// hc_scale_silu (code 55) declares only n[0] in ops.def, but the shared addHC
// helper writes the full (hidden, streams, rows) triple for every
// hyper-connection opcode, so n[1] and n[2] carry a constant 1 that the
// dispatcher never reads. See docs/plans/architecture-hardening.md finding C10.
var knownSchemaGaps = map[string]bool{
	"code=55 route=0 n[1]": true,
	"code=55 route=0 n[2]": true,
}

// TestQwen4PlanFieldsStayInsideGeneratedSchema characterizes the plan fields
// the qwen4exp builders write against the parameter schema generated from
// ops.def: every non-zero n[] and u[] slot a planned operation carries must be
// declared by the schema of its (code, route) pair. A builder that writes an
// undeclared slot, or a route whose schema row is missing so the base schema is
// used instead, fails here.
//
// This is a baseline for the planner-ownership and schema-authority work: it
// records which (code, route) pairs the production decode, chunked prefill,
// and all-logits prefill plans exercise today. It does not check f[] slots,
// because the Go plan shadow does not expose them, and it does not cover the
// MTP or diagnostic plans, which this fixture does not build.
func TestQwen4PlanFieldsStayInsideGeneratedSchema(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)

	rt, err := NewQwen4Runtime(model, 64)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, rt.Close()) })

	// Build the plans the runtime caches: the chunked prefill and decode plans
	// from Forward and Step, and the all-logits prefill plan used by
	// speculative decoding.
	tokens := qwen4Tokens(21)
	_, err = rt.Forward(tokens)
	qwen4OK(t, err)
	_, err = rt.Step(tokens[len(tokens)-1])
	qwen4OK(t, err)
	_, err = rt.PrefillLogits(qwen4Tokens(8))
	qwen4OK(t, err)

	s := rt.session
	plans := map[string]*hip.Plan{
		"decode": s.plan,
		"trace":  s.tracePlan,
	}
	s.plans.Production().Range(func(key prefillPlanKey, plan *hip.Plan) {
		plans[fmt.Sprintf("prefill-%+v", key)] = plan
	})

	covered := map[string]int{}
	inspected := 0
	observedGaps := map[string]bool{}
	for label, plan := range plans {
		if plan == nil {
			continue
		}
		for i, op := range plan.Ops() {
			inspected++
			schema, ok := hip.OpParamSchemaFor(op.Code, op.Route)
			if !ok {
				t.Errorf("%s op %d (%s): no generated schema for code %d route %d",
					label, i, op.Name(), op.Code, op.Route)
				continue
			}
			report := func(slot string, index, declared, value int) {
				key := fmt.Sprintf("code=%d route=%d %s[%d]", op.Code, op.Route, slot, index)
				if knownSchemaGaps[key] {
					observedGaps[key] = true
					t.Logf("%s op %d (%s): known gap %s=%d is outside the %d declared %s slots",
						label, i, op.Name(), slot+"["+fmt.Sprint(index)+"]", value, declared, slot)
					return
				}
				t.Errorf("%s op %d (%s): %s[%d]=%d is outside the %d declared %s slots",
					label, i, op.Name(), slot, index, value, declared, slot)
			}
			for slot, value := range op.N {
				if value != 0 && slot >= schema.NCount {
					report("n", slot, schema.NCount, int(value))
				}
			}
			for slot, value := range op.U {
				if value != 0 && slot >= schema.UCount {
					report("u", slot, schema.UCount, int(value))
				}
			}
			covered[fmt.Sprintf("%s (code=%d route=%d)", op.Name(), op.Code, op.Route)]++
		}
	}
	if inspected == 0 {
		t.Fatal("no planned operations were inspected")
	}
	for key := range knownSchemaGaps {
		if !observedGaps[key] {
			t.Errorf("known schema gap %s no longer reproduces; delete it from knownSchemaGaps", key)
		}
	}

	names := make([]string, 0, len(covered))
	for name := range covered {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		t.Logf("covered %s x%d", name, covered[name])
	}
	t.Logf("inspected %d operations across %d (code, route) pairs", inspected, len(covered))
}
