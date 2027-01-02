//go:build hip && linux

package qwen35

import (
	"fmt"
	"path/filepath"
	"sort"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/gguf"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

// TestPlanFieldsStayInsideGeneratedSchema characterizes the plan fields the
// qwen35 builders write against the parameter schema generated from ops.def:
// every non-zero n[] and u[] slot a planned operation carries must be declared
// by the schema of its (code, route) pair. A builder that writes an undeclared
// slot, or a route whose schema row is missing so the base schema is used
// instead, fails here.
//
// This is a baseline for the planner-ownership and schema-authority work: it
// records which (code, route) pairs the production decode, last-logit prefill,
// and all-logits prefill plans exercise today. It does not check f[] slots,
// because the Go plan shadow does not expose them.
func TestPlanFieldsStayInsideGeneratedSchema(t *testing.T) {
	qwen35RequireHIP(t)
	path := filepath.Join(t.TempDir(), "tiny-modelqwen35.gguf")
	qwen35OK(t, fixture.WriteTinyQwen35(path))
	reader, err := gguf.Open(path)
	qwen35OK(t, err)
	t.Cleanup(func() { _ = reader.Close() })
	model, err := modelqwen35.Load(reader)
	qwen35OK(t, err)

	rt, err := New(model, 64)
	qwen35OK(t, err)
	t.Cleanup(func() { _ = rt.Close() })

	// Build the plans the runtime caches: the last-logit prefill and decode
	// plans from Forward and Step, and the all-logits prefill plan used by
	// speculative decoding.
	_, err = rt.Forward([]int32{1, 2, 3, 4, 5, 6, 7, 8})
	qwen35OK(t, err)
	_, err = rt.Step(9)
	qwen35OK(t, err)
	_, err = rt.PrefillLogits([]int32{1, 2, 3, 4})
	qwen35OK(t, err)

	s := rt.Session
	plans := map[string]*hip.Plan{
		"decode": s.plan,
		"trace":  s.tracePlan,
	}
	// Every cached prefill plan, including the all-logits plan the speculative
	// path built, is keyed by output mode and row count.
	s.plans.Range(func(key prefillPlanKey, plan *hip.Plan) {
		plans[fmt.Sprintf("prefill-%+v", key)] = plan
	})

	covered := map[string]int{}
	inspected := 0
	for label, plan := range plans {
		if plan == nil {
			continue
		}
		for i, op := range plan.Ops() {
			inspected++
			schema, ok := opinfo.OpParamSchemaFor(op.Code, op.Route)
			if !ok {
				t.Errorf("%s op %d (%s): no generated schema for code %d route %d",
					label, i, op.Name(), op.Code, op.Route)
				continue
			}
			for slot, value := range op.N {
				if value != 0 && slot >= schema.NCount {
					t.Errorf("%s op %d (%s): n[%d]=%d is outside the %d declared n slots",
						label, i, op.Name(), slot, value, schema.NCount)
				}
			}
			for slot, value := range op.U {
				if value != 0 && slot >= schema.UCount {
					t.Errorf("%s op %d (%s): u[%d]=%d is outside the %d declared u slots",
						label, i, op.Name(), slot, value, schema.UCount)
				}
			}
			covered[fmt.Sprintf("%s (code=%d route=%d)", op.Name(), op.Code, op.Route)]++
		}
	}
	if inspected == 0 {
		t.Fatal("no planned operations were inspected")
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
