//go:build hip && linux

package route

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/tensor"
)

// denseF16Rule is one measured cell of the wide F16 dense route table, keyed
// by device, dtype, shape, and row bucket.
type denseF16Rule struct {
	device  string
	dtype   tensor.DType
	inExact int64
	outMin  int64
	outMax  int64
	minRows int64
	maxRows int64
}

// denseF16Rules is the measured wide F16 dense shape table. An empty inExact
// is a wildcard K; outMax zero is unbounded. Rows outside the cell fall back to
// the portable prefill selector. The mixed-quant cells cover the qwen4exp planner's
// largest measurement submission (16384 rows); the prefill row cap is enforced by
// the planner, so the table admits every row count the planner can submit.
var denseF16Rules = [...]denseF16Rule{
	// BF16 indexer query and PLE key/value projections.
	{device: "gfx1151", dtype: tensor.BF16, outMin: 512, minRows: 128},
	// Mixed-quantization qwen4exp attention and recurrent projections.
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 2048, outMin: 512, outMax: 512, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 2048, outMin: 512, outMax: 512, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 2048, outMin: 512, outMax: 512, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 512, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 512, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 512, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.IQ4XS, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.IQ4XS, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.IQ4XS, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	// Q8_0 hyper-connection up, output, and query projections.
	{device: "gfx1151", dtype: tensor.Q8_0, inExact: 256, outMin: 4096, minRows: 128},
	{device: "gfx1151", dtype: tensor.Q8_0, inExact: 4096, outMin: 2048, minRows: 256},
	{device: "gfx1151", dtype: tensor.Q8_0, inExact: 2048, outMin: 4096, minRows: 128},
}

// MoEF16AutoDType reports whether the measured default dispatch selects the
// F16 expert route for a dtype at any row count. Capability (MoEF16DType) is
// wider than the production policy so an A/B forced route can exercise a
// candidate dtype before its measurement promotes it.
func MoEF16AutoDType(dtype tensor.DType) bool {
	switch dtype {
	case tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.Q8_0:
		return true
	default:
		return false
	}
}

// MoEF16AutoEligible applies the measured default policy for a routed-expert
// layer: the K-quant/Q8_0 pair takes F16 from the fast row floor; an IQ pair
// with no quantized alternative (IQ1_M) takes it from the same floor because
// the FP32 grouped fallback measures 2-7x slower; the remaining IQ codebooks
// take it from 512 rows, where the GSQ shape sweep beat int8 WMMA on every
// measured pair (gate/up and down 1.4-3.6 ms vs 2.6-12.5 ms).
func MoEF16AutoEligible(gate, down tensor.DType, rows int64) bool {
	if rows < MoEF16MinRows || !MoEF16DType(gate) || !MoEF16DType(down) {
		return false
	}
	if MoEF16AutoDType(gate) && MoEF16AutoDType(down) {
		return true
	}
	quantized := func(dtype tensor.DType) bool {
		traits := DTypeTraits(dtype)
		return traits.MoEInt8Digits || traits.MoEDP4A
	}
	if !quantized(gate) || !quantized(down) {
		return true
	}
	return rows >= 512
}

// DenseF16ShapeEligible reports whether the measured wide F16 dense table
// selects the route for a device, dtype, row bucket, and shape bucket. The
// portable selector remains the fallback for every cell outside the table.
func DenseF16ShapeEligible(device string, dtype tensor.DType, rows, nIn, nOut int64) bool {
	traits := DTypeTraits(dtype)
	if !traits.F16Dense || rows < traits.F16DenseMinRows ||
		nIn%traits.F16DenseKAlign != 0 || nOut%traits.F16DenseNAlign != 0 || nOut <= 256 {
		return false
	}
	for _, rule := range denseF16Rules {
		if rule.device != device || rule.dtype != dtype {
			continue
		}
		if rule.inExact != 0 && rule.inExact != nIn {
			continue
		}
		if nOut < rule.outMin || (rule.outMax != 0 && nOut > rule.outMax) {
			continue
		}
		if rows < rule.minRows || (rule.maxRows != 0 && rows > rule.maxRows) {
			continue
		}
		return true
	}
	return false
}

// SelectMoEMMQDirectAll reports whether the MMQ MoE gate/up prefill uses the
// direct contiguous-assignment schedule (All bucket) for one shape and tile.
// This is the measured shape table formerly hard-coded inside moe_mmq.hip as
// an IQ2_XXS 512-row, 2048->512, tile 32 coordinate check. It is pure and
// returns the production default when MoEMMQDirectAllSchedule is auto (0).
func SelectMoEMMQDirectAll(dtype tensor.DType, tileJ, rows, hidden, ffn int64) bool {
	return dtype == tensor.IQ2XXS && tileJ == 32 && rows == 512 &&
		hidden == 2048 && ffn == 512
}

// MMQDirectDecision is the fully resolved direct-route decision for one int8
// MMQ GEMM. The Go planner writes the concrete values into the plan op
// (n[3]=Direct, u[2]=TileJ, u[3]=Swizzle); the native bridge executes them
// without consulting a measured-shape table.
type MMQDirectDecision struct {
	Direct  bool
	TileJ   uint32
	Swizzle bool
}

const (
	mmqStepK       int64  = 128
	mmqDirectTileI int64  = 128
	mmqDirectTileJ uint32 = 64
)

// mmqDirectCell is one measured (dtype, shape, rows) cell of the direct MMQ
// route. Zero maxRows is unbounded. The table was measured on gfx1151 (Radeon
// 8060S) with ROCm 10.1.0 / HIP 7.16.26385; see docs/benchmarks.md and
// docs/kernels.md section 5.2.
type mmqDirectCell struct {
	dtype   tensor.DType
	nIn     int64
	nOut    int64
	minRows int64
	maxRows int64
}

// MMQDirectAlign is the address alignment the direct int8 tile requires for
// its weight and activation spans: it reads them with 16-byte vector loads.
// Device allocations are 16-byte aligned, so a byte offset that is not a
// multiple of 16 rules the route out.
const MMQDirectAlign = 16

var mmqDirectCells = [...]mmqDirectCell{
	// Qwen4 attention and GDN projections at 64..1024 rows. All three K-quant
	// types fill the channel tiles.
	{dtype: tensor.Q4_K, nIn: 2560, nOut: 6144, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q4_K, nIn: 2560, nOut: 10240, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q4_K, nIn: 2560, nOut: 12288, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q4_K, nIn: 6144, nOut: 2560, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q5_K, nIn: 2560, nOut: 6144, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q5_K, nIn: 2560, nOut: 10240, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q5_K, nIn: 2560, nOut: 12288, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q5_K, nIn: 6144, nOut: 2560, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q6_K, nIn: 2560, nOut: 6144, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q6_K, nIn: 2560, nOut: 10240, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q6_K, nIn: 2560, nOut: 12288, minRows: 64, maxRows: 1024},
	{dtype: tensor.Q6_K, nIn: 6144, nOut: 2560, minRows: 64, maxRows: 1024},
	// Q4_K measured Qwen4 projections.
	{dtype: tensor.Q4_K, nIn: 2560, nOut: 1024, minRows: 64},
	{dtype: tensor.Q4_K, nIn: 2560, nOut: 4096, minRows: 64},
	{dtype: tensor.Q4_K, nIn: 2560, nOut: 8192, minRows: 64},
	{dtype: tensor.Q4_K, nIn: 2560, nOut: 9216, minRows: 64},
	{dtype: tensor.Q4_K, nIn: 4096, nOut: 2560, minRows: 64},
	{dtype: tensor.Q4_K, nIn: 9216, nOut: 2560, minRows: 64},
	// Q6_K measured Qwen4 projections.
	{dtype: tensor.Q6_K, nIn: 9216, nOut: 2560, minRows: 64},
	{dtype: tensor.Q6_K, nIn: 2560, nOut: 1024, minRows: 64},
	// Q5_K prompt GEMMs at the release chunk size.
	{dtype: tensor.Q5_K, nIn: 2048, nOut: 8192, minRows: 512, maxRows: 512},
	{dtype: tensor.Q5_K, nIn: 2048, nOut: 4096, minRows: 512, maxRows: 512},
	{dtype: tensor.Q5_K, nIn: 2048, nOut: 512, minRows: 512, maxRows: 512},
	{dtype: tensor.Q5_K, nIn: 4096, nOut: 2048, minRows: 512, maxRows: 512},
	{dtype: tensor.Q5_K, nIn: 2560, nOut: 8192, minRows: 64},
	{dtype: tensor.Q5_K, nIn: 4096, nOut: 2560, minRows: 64},
	// Dense Qwen4 FFN projections.
	{dtype: tensor.IQ4NL, nIn: 640, nOut: 2560, minRows: 64},
	{dtype: tensor.IQ4XS, nIn: 2560, nOut: 640, minRows: 64},
	{dtype: tensor.IQ4XS, nIn: 2560, nOut: 6144, minRows: 64},
	{dtype: tensor.IQ4XS, nIn: 2560, nOut: 10240, minRows: 64},
	{dtype: tensor.IQ4XS, nIn: 2560, nOut: 12288, minRows: 64},
}

// MMQDirectShape reports whether the measured direct int8 tile serves a
// prefill GEMM shape. It replaces the former native mmq_measured_direct_shape
// table; every shape outside the measured cells keeps the generic tile.
func MMQDirectShape(dtype tensor.DType, nIn, nOut, rows int64) bool {
	if rows < 64 {
		return false
	}
	// Q8_0 exists only in the direct layout. It serves every shape that fills
	// a channel tile and a 128-value K step. Rows below the tile height stay
	// on the WMMA route, where the activation tile is amortized better.
	if dtype == tensor.Q8_0 {
		return nIn%mmqStepK == 0 && nOut%mmqDirectTileI == 0
	}
	for _, cell := range mmqDirectCells {
		if cell.dtype != dtype || cell.nIn != nIn || cell.nOut != nOut {
			continue
		}
		if rows < cell.minRows || (cell.maxRows != 0 && rows > cell.maxRows) {
			continue
		}
		return true
	}
	return false
}

// SelectMMQDirectTileJ resolves the direct Q8_0 GEMM token tile. override 0
// selects the measured policy (32 tokens for the 8192->256 hyper-connection
// down projection, 64 otherwise); 32 or 64 is an explicit override. The
// returned value is a concrete plan field, never an auto sentinel.
func SelectMMQDirectTileJ(nIn, nOut int64, override uint32) (uint32, error) {
	switch override {
	case 0:
		if nIn >= 8192 && nOut <= 256 {
			return 32, nil
		}
		return mmqDirectTileJ, nil
	case 32, 64:
		return override, nil
	default:
		return 0, fmt.Errorf("hip: MMQ direct tile override %d must be 0, 32, or 64", override)
	}
}

// SelectMMQDirectSwizzle resolves the direct MMQ channel-group swizzle for the
// measured shape classes: Q4_K/Q5_K direct cells with nOut >= 8192, nOut
// divisible by 1024, and rows <= 4096, and the measured Q6_K cells (nIn ==
// 2560 with nOut 10240 or 12288). swizzleOverride 0 selects the measured
// policy, 1 forces swizzle on, and 2 forces it off. The returned bool is the
// concrete plan field.
func SelectMMQDirectSwizzle(dtype tensor.DType, nIn, nOut, rows int64, swizzleOverride uint32) (bool, error) {
	switch swizzleOverride {
	case 0:
		if dtype == tensor.Q4_K || dtype == tensor.Q5_K {
			return nOut >= 8192 && nOut%1024 == 0 && rows <= 4096, nil
		}
		if dtype == tensor.Q6_K {
			return nIn == 2560 && (nOut == 10240 || nOut == 12288), nil
		}
		return false, nil
	case 1:
		return true, nil
	case 2:
		return false, nil
	default:
		return false, fmt.Errorf("hip: MMQ swizzle override %d must be 0, 1, or 2", swizzleOverride)
	}
}

// ResolveMMQDirectDecision computes every explicit direct-route plan field for
// one int8 MMQ GEMM. The Go builders call it before yuuka_plan_add; C++
// dispatch receives the resulting direct/tile/swizzle values without looking
// up any measured table.
func ResolveMMQDirectDecision(dtype tensor.DType, nIn, nOut, rows int64, tileOverride, swizzleOverride uint32) (MMQDirectDecision, error) {
	tileJ, err := SelectMMQDirectTileJ(nIn, nOut, tileOverride)
	if err != nil {
		return MMQDirectDecision{}, err
	}
	swizzle, err := SelectMMQDirectSwizzle(dtype, nIn, nOut, rows, swizzleOverride)
	if err != nil {
		return MMQDirectDecision{}, err
	}
	return MMQDirectDecision{
		Direct:  MMQDirectShape(dtype, nIn, nOut, rows),
		TileJ:   tileJ,
		Swizzle: swizzle,
	}, nil
}

// AttentionPrefillSplitDecision is the single measured split-attention
// predicate shared by workspace allocation and plan emission. NeedsScratch
// reports whether a workspace whose maximum submission rows is rows must
// reserve split partial scratch at capacity; Select reports whether the exact
// (rows, first, capacity) plan selects the split route. Both answers come from
// the same row sets and position gates so the allocator and emitter cannot
// disagree.
type AttentionPrefillSplitDecision struct {
	NeedsScratch bool
	Select       bool
}

const (
	attentionPrefillSplitMinPosition     = int64(6144)
	attentionPrefillSplitQ8MinPosition   = int64(8192)
	attentionPrefillSplitTailMinPosition = int64(7680)
	attentionPrefillSplitMaxPosition     = int64(14336)
)

// ResolveAttentionPrefillSplit evaluates the measured split-attention cell.
// The row set is {512} plus {1024, 2048} for F16 KV, plus the F16 tail set
// {64, 513} which selects only at first >= 7680. Every non-tail cell requires
// first in [6144, 14336] (Q8_0 KV: [8192, 14336]).
func ResolveAttentionPrefillSplit(rows int64, dtype tensor.DType, first, capacity int64) AttentionPrefillSplitDecision {
	f16 := dtype == tensor.F16
	minPosition := attentionPrefillSplitMinPosition
	if dtype == tensor.Q8_0 {
		minPosition = attentionPrefillSplitQ8MinPosition
	}

	// Select is the exact plan decision at the execution position.
	selected := false
	if rows > 0 && first >= minPosition && first <= attentionPrefillSplitMaxPosition &&
		capacity >= first+rows {
		switch {
		case rows == 512:
			selected = true
		case f16 && (rows == 1024 || rows == 2048):
			selected = true
		case f16 && (rows == 64 || rows == 513) && first >= attentionPrefillSplitTailMinPosition:
			selected = true
		}
	}

	// NeedsScratch considers every row set a workspace bounded by rows can
	// submit at this capacity, so a smaller final chunk or tail can never select
	// split without the scratch having been reserved.
	needsScratch := false
	possible := func(candidate int64, minFirst int64) {
		if candidate <= rows && capacity >= minFirst+candidate {
			needsScratch = true
		}
	}
	possible(512, minPosition)
	if f16 {
		possible(1024, attentionPrefillSplitMinPosition)
		possible(2048, attentionPrefillSplitMinPosition)
		possible(64, attentionPrefillSplitTailMinPosition)
		possible(513, attentionPrefillSplitTailMinPosition)
	}
	return AttentionPrefillSplitDecision{NeedsScratch: needsScratch, Select: selected}
}

// AttentionPrefillSplitCount is the legacy split-count view retained for
// callers that only need the selected split count; it delegates to
// ResolveAttentionPrefillSplit so there is one policy owner.
func AttentionPrefillSplitCount(rows int64, dtype tensor.DType, first int64, hasScratch bool) int {
	if !hasScratch {
		return 0
	}
	if ResolveAttentionPrefillSplit(rows, dtype, first, 1<<62).Select {
		return 4
	}
	return 0
}

// The FP16 MMA paged prefill attention kernel tiles a 16-row query block
// against 16-key KV tiles, with four waves per workgroup and one wave per query
// head of the group that shares a KV head. The geometry gates below mirror
// kernels/hip/prefill/attention_wmma.hip. They are a capability, not a measured
// policy: the native validator enforces the same gates, so a plan that requests
// the route for a geometry the kernel does not cover is rejected instead of
// falling back silently.
const (
	attentionWMMAHeads          = 4
	attentionWMMAQTile          = 16
	attentionWMMAKTile          = 16
	attentionWMMAMaxSharedBytes = 64 * 1024
)

// AttentionPrefillWMMAGroups reports the workgroup layout the FP16 MMA paged
// prefill attention kernel uses for a geometry, or 0 when it covers none.
func AttentionPrefillWMMAGroups(heads, kvHeads, headDim int64, dtype tensor.DType, allowRatio12 bool) int {
	if kvHeads <= 0 || heads%kvHeads != 0 {
		return 0
	}
	ratio := heads / kvHeads
	if ratio == attentionWMMAHeads {
		return 1
	}
	if headDim == 256 && ratio == 2*attentionWMMAHeads && dtype == tensor.F16 {
		return 2
	}
	if headDim == 256 && ratio == 3*attentionWMMAHeads && allowRatio12 {
		return 3
	}
	return 0
}

// AttentionPrefillWMMASharedBytes reports the dynamic shared memory the kernel
// stages for one workgroup at a head width.
func AttentionPrefillWMMASharedBytes(headDim int64) int64 {
	return (attentionWMMAHeads*attentionWMMAQTile*headDim+2*attentionWMMAKTile*headDim)*2 +
		attentionWMMAHeads*attentionWMMAQTile*attentionWMMAKTile*2
}

// AttentionPrefillWMMAEligible reports whether the FP16 MMA paged prefill
// attention kernel covers a geometry and KV format.
func AttentionPrefillWMMAEligible(heads, kvHeads, headDim, blockSize int64, dtype tensor.DType, allowRatio12 bool) bool {
	if blockSize <= 0 {
		return false
	}
	if dtype != tensor.F32 && dtype != tensor.F16 && dtype != tensor.Q8_0 {
		return false
	}
	if headDim != 64 && headDim != 128 && headDim != 256 {
		return false
	}
	return AttentionPrefillWMMAGroups(heads, kvHeads, headDim, dtype, allowRatio12) != 0 &&
		AttentionPrefillWMMASharedBytes(headDim) <= attentionWMMAMaxSharedBytes
}

// AttentionPrefillWMMAThresholds returns the measured position thresholds the
// paged prefill attention dispatch compares against the execution position. The
// planner writes them into the plan, so the dispatch evaluates explicit fields
// instead of a measured table. rows is the chunk's row count including its
// displacement, which is what the kernel's row argument carries.
func AttentionPrefillWMMAThresholds(dtype tensor.DType, rows int64) (minRows, minPrefix, q8MinPosition int64) {
	// A short chunk leaves too few 16-row query tiles to fill the device, so
	// the tiled kernel wins below these crossovers; the measurements are
	// recorded in docs/kernels.md.
	const (
		measuredMinRows       = 64
		measuredMinPrefix     = 256
		measuredQ8MinPosition = 512
		measuredQ8Rows1024Pos = 2048
	)
	minRows, minPrefix, q8MinPosition = measuredMinRows, measuredMinPrefix, measuredQ8MinPosition
	if dtype == tensor.Q8_0 && rows == 1024 {
		// Two tiled chunks are needed for the measured 1024-row Q8_0 route.
		q8MinPosition = measuredQ8Rows1024Pos
	}
	return minRows, minPrefix, q8MinPosition
}

// AttentionPrefillWMMAPreferred reports whether the WMMA route runs for a chunk
// of rows that starts at position. It is the single Go source for the decision
// the planner needs when it chooses between the WMMA route and a different
// attention route for the same chunk.
func AttentionPrefillWMMAPreferred(dtype tensor.DType, rows, position int64) bool {
	minRows, minPrefix, q8MinPosition := AttentionPrefillWMMAThresholds(dtype, rows)
	if dtype == tensor.Q8_0 {
		return position >= q8MinPosition
	}
	return rows >= minRows || position+rows >= minPrefix
}

// AttentionPrefillBLASMinPrefix is the prefix length from which the rocBLAS
// paged prefill attention route is selected. The native dispatch used this
// value as a constant; the planner owns it now, and changing it requires a
// measurement recorded in docs/kernels.md.
const AttentionPrefillBLASMinPrefix = 2048

// AttentionPrefillBLASPreferred reports whether a chunk of rows query rows at
// displacement reaches the prefix length the rocBLAS route requires when it
// starts at position. The dispatch evaluates the same comparison against the
// plan's threshold field, so a planner that knows the position can avoid
// requesting a route the dispatch will not take.
func AttentionPrefillBLASPreferred(minPrefix, position, rows, displacement int64) bool {
	return position+displacement+rows >= minPrefix
}
