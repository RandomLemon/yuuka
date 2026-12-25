//go:build hip && linux

package qwen4exp

import "github.com/yuuka-ai/yuuka/backend/hip"

// countPlanKeys counts entries in the unified prefill plan cache matching mode
// and slot (slot < 0 matches any slot).
func countPlanKeys(plans map[prefillPlanKey]*hip.Plan, mode prefillOutput, slot int) int {
	n := 0
	for k := range plans {
		if k.Mode == mode && (slot < 0 || k.Slot == slot) {
			n++
		}
	}
	return n
}
