// Package tolerances is the single table of numerical tolerances enforced by
// differential tests. Each constant names the stage it bounds and carries the
// rationale required by AGENTS.md section 10.3.
package tolerances

const (
	// Qwen35LogitMaxAbs bounds the maximum absolute logit difference between a
	// Qwen3.5/Qwen3.5-MoE GPU route and the CPU reference. It covers legitimate
	// FP32 reassociation in quantized prefill/decode paths; greedy token
	// equality is asserted separately.
	Qwen35LogitMaxAbs = 2e-3
	// Qwen35TinyLogitMaxAbs bounds logits on the deterministic tiny fixture,
	// where only small F32/BF16 route differences occur.
	Qwen35TinyLogitMaxAbs = 1e-3
	// Qwen35LayerMaxAbs bounds the per-layer hidden-state comparison for the
	// speculative-verification fixture.
	Qwen35LayerMaxAbs = 5e-3
	// Qwen35KVFormatLogitMaxAbs bounds logits after re-quantizing the KV cache
	// to the F16 format.
	Qwen35KVFormatLogitMaxAbs = 1e-3

	// Qwen4LogitMaxAbs bounds FP32-KV Qwen4exp logits against the CPU reference.
	Qwen4LogitMaxAbs = 1e-3
	// Qwen4LogitRMS bounds the RMS logit error of the same comparison.
	Qwen4LogitRMS = 1e-4
	// Qwen4LayerMaxAbs bounds per-layer residual differences for Qwen4exp.
	Qwen4LayerMaxAbs = 3e-4
	// Qwen4KVF16LogitMaxAbs bounds Qwen4exp logits when the KV pool stores F16.
	Qwen4KVF16LogitMaxAbs = 5e-3

	// KernelRelativeMaxAbs is the relative absolute tolerance for HIP kernel
	// differential checks against reference arithmetic.
	KernelRelativeMaxAbs = 2e-3
)
