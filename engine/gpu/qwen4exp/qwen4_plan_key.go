//go:build hip && linux

package qwen4exp

import "github.com/yuuka-ai/yuuka/backend/hip"

type prefillOutput uint8

const (
	prefillLastLogit prefillOutput = iota
	prefillAllLogits
	prefillLastLogitFullFFN // Full-row reference for correctness comparisons.
	prefillTailLogit        // Lower-row fast final tail (qwen4exp 16..127 rows).
)

// prefillPlanKey is the immutable identity of a cached qwen4exp prefill plan.
// Every input that selects a distinct plan topology or bound staging buffer is
// part of the key:
//   - Mode: prompt-last-logit vs all-logits vs tail vs full-FFN target output mode
//   - Slot: staging slot (slot 0 and slot 1 read different token/PLE buffers)
//   - Rows: exact row count the plan's buffers and kernel launch shapes use
//   - MTP: true for the MTP draft-block prefill graph built by buildMTPPrefillPlan
//
// Model-level route flags and prefill workspace geometry are guarded by
// model.prefillGen: SetPackedHCDown/SetMoEVerifySelected/SetPrefillChunk bump
// prefillGen and every session closes all cached plans on its next submission.
type prefillPlanKey struct {
	Mode prefillOutput
	Slot int
	Rows int
	MTP  bool
}

// diagPlanKey keys diagnostic/measurement plans in session.diagPlans, isolated
// from the production prefillPlans map so diagnostic dump/count switches never
// pollute production plans or alias production cache entries. All fields of
// qwen4MoEDiag that change plan topology are represented here.
type diagPlanKey struct {
	key        prefillPlanKey
	dumpLayer  int
	dumpActive bool
	countsBuf  *hip.Buffer
}

// qwen4PlanBuildContext is passed explicitly from plan builders through every
// helper that selects routes by output mode or diagnostic dump/count switches.
// It replaces the former mutable Qwen4Model.planMode temporary field so cached
// plans never depend on which environment or temporary model field happened to
// be set during an earlier build.
type qwen4PlanBuildContext struct {
	Mode prefillOutput
	Slot int
	Rows int
	Diag *qwen4MoEDiag
}
