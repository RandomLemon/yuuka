//go:build hip && linux

package qwen4exp

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
)

// Qwen4ExpOptions configures production behavior and optional tuning overrides
// for the qwen4exp path. Passing a Qwen35Options value to OpenQwen4 is a
// compile error.
type Qwen4ExpOptions struct {
	// PackedHCDown requires packed BF16 HC down weights at model open and
	// reports an error if the qwen4exp prefill route cannot be selected.
	PackedHCDown bool

	// ReencodePrefillQ8 re-encodes packed quantized prefill matrices to Q8_0 at
	// model open, so future codebook dtypes without a direct prefill kernel can
	// take the Q8_0 WMMA/MMQ routes while decode keeps reading the original
	// packed weights. The re-encoded copy is resident in device memory and is
	// charged to admission; when the option is false no copy is created.
	ReencodePrefillQ8 bool

	// DisablePackedHCDown keeps the original BF16 HC down weights for prefill.
	// By default, eligible qwen4exp models select the packed route when the
	// additional weights fit in the UMA budget.
	DisablePackedHCDown bool

	// PrefillFastNumerics selects the qwen4exp fast prefill route: the tier-2
	// quantized multi-row routes (MMQ, FP16-staged WMMA, BF16 rocBLAS, fused
	// shared expert, int8 routed experts) for plans of at least
	// qwen4FastPrefillMinRows rows, and the 512-row submission that makes those
	// routes pay off. Those routes are faster but are not bitwise equal to the
	// 16-row arithmetic; they are accepted only by the diverse-criteria gate.
	// It is the production default for the qwen4exp model; a plan below the row
	// threshold keeps the tier-1 route either way, except that a final tail of
	// 16..127 rows after a fast chunk may take the measured lower-row fast
	// routes unless Tuning.Prefill.DisableTailFast is set.
	PrefillFastNumerics bool

	// MTPAdaptiveDepth lets the qwen4exp MTP path choose the draft length from
	// observed acceptance instead of always using the full caller ceiling. It
	// applies to both the built-in loop and the serving cycle API: the
	// caller's maxDraft/limit is an upper bound and the session-owned controller
	// grows toward it after fully accepted chains and backs off to the accepted
	// count on a rejection. Predictable text uses a deeper chain while a
	// context that rejects the extra draft falls back. The controller is reset
	// at prompt boundaries, reset, and restore.
	MTPAdaptiveDepth bool

	// Tuning groups measurement, A/B comparison, and diagnostic route overrides.
	// Production configuration leaves it zero and uses the measured defaults.
	Tuning Qwen4TuningOptions
}

// Qwen4TuningOptions groups qwen4exp measurement and A/B route overrides by
// subsystem. These fields exist for differential tests and benchmark sweeps;
// none of them is required for production operation.
type Qwen4TuningOptions struct {
	Prefill   PrefillTuning
	MoE       MoETuning
	HC        HCTuning
	Attention AttentionTuning
	MTP       MTPTuning
}

// PrefillTuning holds qwen4exp prefill row-limit, dense, recurrent, and
// launcher-policy overrides used for A/B measurement.
type PrefillTuning struct {
	// RowLimit overrides the qwen4exp prefill row cap for one model. It is a
	// measurement-only override: production sessions leave it zero and take the
	// row cap constant.
	RowLimit int

	// DisableTailFast keeps the tier-1 routes for a final qwen4exp prefill tail
	// of 16..127 rows that follows a fast chunk. The fast tail uses the
	// lower-row quantized dense/MoE and recurrent routes, which are faster than
	// the 16-row-blocked tier-1 arithmetic but are not bitwise equal to it.
	DisableTailFast bool

	// DisableDenseMultiRow keeps the qwen4exp dense projections on the
	// row-blocked streaming and batched GEMV routes at every chunk size.
	DisableDenseMultiRow bool

	// DisableVerifyStreaming keeps the tier-1 batched GEMV for the dense
	// projections of an all-logits verification row block (rows 2..maxSpecDraft)
	// instead of the packed-span multi-row streaming matvec. The streaming route
	// is the measured default on the production route.
	DisableVerifyStreaming bool

	// DisableDenseF16 keeps the int8 MMQ and rocBLAS routes for the qwen4exp
	// dense projections on plans where the wide F16 WMMA route would otherwise
	// be selected.
	DisableDenseF16 bool

	// DenseTile overrides the wide F16 dense channel tile: 0 selects the
	// measured default (256 channels when the output width is 256-aligned, 128
	// otherwise), 128 keeps the reference tile, and 256 requires a 256-aligned
	// output width.
	DenseTile int

	// DenseThreads overrides the wave layout of the 256-channel wide F16 dense
	// tile: 0 selects the measured default (512 threads), 512 keeps it, and 256
	// selects the 256-thread transpose form.
	DenseThreads int

	// DisableDensePrefetch restores the pre-P5.1 wide F16 dense kernel
	// (one-stage blocking loads, no register prefetch, weight-fastest launch
	// order) for A/B measurement. Both forms are bit-identical.
	DisableDensePrefetch bool

	// DisableGDNRowSplit keeps the prepared split-register recurrent prefill
	// route on the fast qwen4exp route instead of the fused per-value-head
	// row-split kernel. Both routes are bit-identical.
	DisableGDNRowSplit bool

	// DisableSSMConv keeps the standalone four-tap convolution before the gated
	// delta-net recurrence instead of fusing it into the wide F16 input
	// projection's epilogue.
	DisableSSMConv bool

	// DisablePairWide keeps the 16-channel-per-matrix paired narrow projection
	// kernel instead of the 64-output wide paired kernel. Both routes are
	// bit-identical.
	DisablePairWide bool

	// DisableW8A8 keeps the P2.4 row-major Q8_1 activation path and the legacy
	// direct Q8_0 MMQ tiles instead of the P3 W8A8 blocked kernel and fused HC
	// F16 output. The default fast gfx1151 route is bit-identical.
	DisableW8A8 bool

	// DisableDenseLargeRaster keeps the four-block raster group on large
	// (>24 MiB) F16 activations instead of all-channel raster (launch order
	// only, bit-identical).
	DisableDenseLargeRaster bool

	// DisableGDNRowPair disables the K4 row-pair depthwise convolution path.
	DisableGDNRowPair bool

	// MMQDirectTileJ overrides the direct Q8_0 GEMM token tile: 0 selects the
	// measured policy table, or 32/64 selects an explicit tile.
	MMQDirectTileJ int

	// MMQDirectSwizzle overrides the direct MMQ channel-group swizzle:
	// 0 selects the measured policy table, 1 forces on, and 2 forces off.
	MMQDirectSwizzle int
}

// Validate checks the prefill tuning domains.
func (p PrefillTuning) Validate() error {
	switch p.DenseTile {
	case 0, 128, 256:
	default:
		return fmt.Errorf("gpu: PrefillDenseTile must be 0, 128, or 256, got %d", p.DenseTile)
	}
	switch p.DenseThreads {
	case 0, 256, 512:
	default:
		return fmt.Errorf("gpu: PrefillDenseThreads must be 0, 256, or 512, got %d", p.DenseThreads)
	}
	if p.RowLimit < 0 {
		return fmt.Errorf("gpu: PrefillRowLimit must not be negative, got %d", p.RowLimit)
	}
	if p.MMQDirectTileJ != 0 && p.MMQDirectTileJ != 32 && p.MMQDirectTileJ != 64 {
		return fmt.Errorf("gpu: MMQDirectTileJ must be 0, 32, or 64, got %d", p.MMQDirectTileJ)
	}
	if p.MMQDirectSwizzle < 0 || p.MMQDirectSwizzle > 2 {
		return fmt.Errorf("gpu: MMQDirectSwizzle must be 0, 1, or 2, got %d", p.MMQDirectSwizzle)
	}
	return nil
}

// MoETuning holds qwen4exp routed-expert, router, and shared-expert route
// overrides used for A/B and differential measurement.
type MoETuning struct {
	// ForceF32Grouped keeps the qwen4exp routed experts on the FP32 grouped
	// route at every row count.
	ForceF32Grouped bool

	// ExpertRoute forces the qwen4exp routed-expert prefill route. Auto keeps
	// the measured dispatch; MMQ, Q8, F32, and F16 select one explicit route,
	// and an unsupported dtype or shape fails plan construction.
	ExpertRoute route.MoEPrefillRoute

	// VerifySelected routes the qwen4exp speculative-verify experts through the
	// selected-expert kernels with rows greater than one instead of the grouped
	// work-tile route.
	VerifySelected bool

	// DisableVerifySelected keeps the grouped work-tile route for the
	// speculative-verify experts on plans where the selected-expert route would
	// otherwise be selected.
	DisableVerifySelected bool

	// DisablePrefillF16 keeps the int8 WMMA route for the qwen4exp routed
	// experts on plans where the F16 WMMA route would otherwise be selected.
	DisablePrefillF16 bool

	// F16ReferenceRoute keeps the LDS weight-block F16 expert kernels on plans
	// where the register-resident route would otherwise run.
	F16ReferenceRoute bool

	// DisableF16Wide keeps the 256-thread narrow tiled F16 expert kernels on
	// plans where the 512-thread wide-output tile would otherwise run.
	DisableF16Wide bool

	// DisableTiles builds the routed-expert prefill with the legacy schedule:
	// the one-thread-per-expert ordered scatter and the unpadded flat work
	// schedule.
	DisableTiles bool

	// DisableRouterTile keeps the legacy 64x64 FP32 router tile at every row
	// count on plans where the wide 104x256 tile would otherwise be selected.
	DisableRouterTile bool

	// DisableSharedExpertFusion keeps the split shared-expert gate/up
	// projection, SwiGLU, and Q8_1/F16 staging passes instead of writing the
	// down projection's tiled Q8 or F16 activation directly.
	DisableSharedExpertFusion bool

	// DisableSharedExpertOverlap keeps the Q8_0 shared-expert gate/up and down
	// projections on the main prefill stream instead of overlapping them with
	// the routed experts of the same layer on the model side stream.
	DisableSharedExpertOverlap bool

	// DisableMoEOutF16 keeps the routed-expert down rows in FP32 instead of
	// writing them as F16 for the fused reduce.
	DisableMoEOutF16 bool

	// RouterOrder selects the F32 router grid order: 0 measured (row-major up to
	// 512 rows), 1 row-major, 2 column-major.
	RouterOrder int

	// DirectAllSchedule selects the non-fused MMQ MOE_GATE_UP schedule:
	// 0 measured policy table, 1 direct-all, 2 flat schedule.
	DirectAllSchedule int
}

// Validate checks the MoE tuning conflict and domain rules.
func (m MoETuning) Validate(opts core.Options) error {
	if m.ExpertRoute != route.MoEPrefillRouteAuto && (opts.ForceMoEQ8 || m.ForceF32Grouped) {
		return fmt.Errorf("gpu: PrefillExpertRoute %s cannot be combined with ForceMoEQ8 or ForceMoEF32Grouped",
			m.ExpertRoute)
	}
	if m.VerifySelected && m.DisableVerifySelected {
		return fmt.Errorf("gpu: MoEVerifySelected and DisableMoEVerifySelected cannot both be true")
	}
	if m.RouterOrder < 0 || m.RouterOrder > 2 {
		return fmt.Errorf("gpu: F32RouterOrder must be 0, 1, or 2, got %d", m.RouterOrder)
	}
	if m.DirectAllSchedule < 0 || m.DirectAllSchedule > 2 {
		return fmt.Errorf("gpu: MoEMMQDirectAllSchedule must be 0, 1, or 2, got %d", m.DirectAllSchedule)
	}
	return nil
}

// HCTuning holds hyper-connection route and kernel-policy overrides.
type HCTuning struct {
	// NormBF16 skips the FP32 hyper-connection norm write when the fused
	// injection consumes the exact registers, and makes the up/mix read the
	// BF16 norm. Production sessions keep the FP32 norm.
	NormBF16 bool

	// DisableMixRetile restores the pre-P5.2 lane-shuffle hyper-connection
	// up/read-mix epilogue and the standalone HC_SCALE_SILU input pass.
	DisableMixRetile bool

	// DisableQ8 keeps the split hyper-connection up projection and read-mix on
	// plans where the fused Q8_0 up/read-mix kernel would otherwise be selected.
	DisableQ8 bool

	// DisableCombineNorm keeps the split HC_WRITE_COMBINE and HC_NORM_QUANT_Q8
	// passes for the residual update instead of the fused pass.
	DisableCombineNorm bool

	// DisableReduceCombine keeps the routed-expert reduce, hyper-connection
	// residual update, and next mixer's norm/quantization/injection as three
	// separate passes instead of the fused pass.
	DisableReduceCombine bool

	// CombineNormReRead selects HCReReadRow instead of HCStageRowLDS for the
	// fused HC write/combine/norm Q8 kernel.
	CombineNormReRead bool

	// ReduceRestage selects HCReReadRow for the fused reduce/combine pass.
	ReduceRestage bool

	// ReduceBlock caps the fused reduce/combine row block size; zero uses the
	// default tile.
	ReduceBlock int

	// MixTileRows caps the hyper-connection mix row block; zero uses the
	// default tile. It is a measurement-only override of the cache-residency
	// bound that the default tile encodes, and it exists because that bound has
	// no recorded A/B measurement.
	MixTileRows int

	// DisableRecon disables HC norm reconstruction. The default false keeps
	// reconstruction enabled.
	DisableRecon bool
}

// Validate checks hyper-connection tuning domains.
func (h HCTuning) Validate() error {
	if h.MixTileRows < 0 {
		return fmt.Errorf("gpu: HCMixTileRows must not be negative, got %d", h.MixTileRows)
	}
	if h.ReduceBlock < 0 {
		return fmt.Errorf("gpu: ReduceCombineBlock must not be negative, got %d", h.ReduceBlock)
	}
	return nil
}

// AttentionTuning holds sparse-attention and attention-projection overrides.
type AttentionTuning struct {
	// TraceQSASelection records each sparse layer's selected KV blocks for the
	// union measurement. Production sessions leave it false.
	TraceQSASelection bool

	// DisablePipeline keeps the pre-P5.3 dense WMMA route and four-query sparse
	// tile instead of the software-pipelined packed QSA tiles.
	DisablePipeline bool

	// DisableDenseSplit runs a chunk that crosses the QSA selection budget
	// through one dense or sparse choice instead of splitting it.
	DisableDenseSplit bool

	// DisablePacked keeps the single-row sparse QSA tile on the 8:1 group where
	// the four-query packed tile would otherwise run.
	DisablePacked bool

	// DisableFusion keeps the split RMSNorm-heads, RoPE, and paged KV store
	// passes for QSA attention projections instead of fusing them into the wide
	// F16 projection epilogue.
	DisableFusion bool
}

// Validate checks attention tuning domains.
func (a AttentionTuning) Validate() error { return nil }

// MTPTuning holds MTP diagnostic overrides.
type MTPTuning struct {
	// Profile prints per-phase MTP profile attribution to stderr.
	Profile bool
}

// Validate checks MTP tuning domains.
func (m MTPTuning) Validate() error { return nil }

// Validate checks Qwen4ExpOptions mutual-exclusion rules and enum-like numeric
// domains against the base core.Options, returning a descriptive error on invalid
// combinations. OpenQwen4 calls this after merging production runtime env
// overrides so contradictions fail at model Open.
func (q Qwen4ExpOptions) Validate(opts core.Options) error {
	if q.PackedHCDown && q.DisablePackedHCDown {
		return fmt.Errorf("gpu: packed HC down cannot be both required and disabled")
	}
	if err := q.Tuning.Prefill.Validate(); err != nil {
		return err
	}
	if err := q.Tuning.MoE.Validate(opts); err != nil {
		return err
	}
	if err := q.Tuning.HC.Validate(); err != nil {
		return err
	}
	if err := q.Tuning.Attention.Validate(); err != nil {
		return err
	}
	return q.Tuning.MTP.Validate()
}
