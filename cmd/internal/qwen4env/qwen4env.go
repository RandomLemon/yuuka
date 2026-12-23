// Package qwen4env parses measurement-only qwen4exp environment overrides
// shared by the CLI and OpenAI-compatible server. It has no HIP dependency.
package qwen4env

import (
	"fmt"
	"os"
	"strconv"
)

// Overrides holds the environment-controlled qwen4exp prefill overrides.
// The zero value leaves every production default unchanged.
type Overrides struct {
	// PrefillRowLimit overrides the maximum prefill submission row count; zero
	// leaves the model's default prefill row cap in effect.
	PrefillRowLimit int
	// DisableSharedExpertOverlap disables the P5.6 side-stream shared-expert overlap.
	DisableSharedExpertOverlap bool
	// DisablePrefillPairWide keeps beta/alpha pair route 0 instead of the wide pair route.
	DisablePrefillPairWide bool
	// DisablePrefillMoEOutF16 keeps FP32 routed-expert down rows for fused reduce.
	DisablePrefillMoEOutF16 bool
	// DisablePrefillTailFast disables the lower-row fast final tail route.
	DisablePrefillTailFast bool
}

// FromEnv reads the qwen4exp override environment variables. It returns an
// error when YUUKA_QWEN4_PREFILL_ROW_LIMIT is set to a non-positive integer or
// a value that does not parse as an int; opt-out flags are true only when their
// value is exactly "1".
func FromEnv() (Overrides, error) {
	var out Overrides
	if text := os.Getenv("YUUKA_QWEN4_PREFILL_ROW_LIMIT"); text != "" {
		rows, err := strconv.Atoi(text)
		if err != nil || rows <= 0 {
			return Overrides{}, fmt.Errorf("YUUKA_QWEN4_PREFILL_ROW_LIMIT=%q is not a positive row count", text)
		}
		out.PrefillRowLimit = rows
	}
	out.DisableSharedExpertOverlap = os.Getenv("YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP") == "1"
	out.DisablePrefillPairWide = os.Getenv("YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE") == "1"
	out.DisablePrefillMoEOutF16 = os.Getenv("YUUKA_QWEN4_NO_MOE_OUT_F16") == "1"
	out.DisablePrefillTailFast = os.Getenv("YUUKA_QWEN4_NO_PREFILL_TAIL_FAST") == "1"
	return out, nil
}
