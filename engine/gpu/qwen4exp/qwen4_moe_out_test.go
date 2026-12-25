//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"testing"
)

// TestQwen4PrefillMoEOutF16Option pins the P6 fast-route default: the F16
// routed-expert down rows are selected whenever the reduce is fused, and
// DisablePrefillMoEOutF16 or a split reduce keeps FP32 rows.
func TestQwen4PrefillMoEOutF16Option(t *testing.T) {
	fast := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true})}
	if !fast.qwen4PrefillMoEOutF16(true) {
		t.Fatal("fused fast-route reduce did not select F16 expert rows")
	}
	if fast.qwen4PrefillMoEOutF16(false) {
		t.Fatal("split reduce selected F16 expert rows")
	}
	optedOut := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
		PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{MoE: MoETuning{DisableMoEOutF16: true}},
	})}
	if optedOut.qwen4PrefillMoEOutF16(true) {
		t.Fatal("opted-out fused reduce selected F16 expert rows")
	}
}
