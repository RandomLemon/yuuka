//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
)

// countPlanKeys counts entries in a prefill plan cache matching mode and slot
// (slot < 0 matches any slot).
func countPlanKeys(plans *core.PlanCache[prefillPlanKey], mode prefillOutput, slot int) int {
	n := 0
	plans.Range(func(k prefillPlanKey, _ *hip.Plan) {
		if k.Mode == mode && (slot < 0 || k.Slot == slot) {
			n++
		}
	})
	return n
}

// planEntries returns a snapshot of a prefill plan cache for tests that iterate
// it with range.
func planEntries(plans *core.PlanCache[prefillPlanKey]) map[prefillPlanKey]*hip.Plan {
	out := make(map[prefillPlanKey]*hip.Plan, plans.Len())
	plans.Range(func(key prefillPlanKey, plan *hip.Plan) { out[key] = plan })
	return out
}
