//go:build hip && linux

package hip

import "github.com/yuuka-ai/yuuka/tensor"

// traitOf returns the shared quantization descriptor of dtype. An unknown
// dtype yields the zero descriptor, so every capability predicate is false.
func traitOf(dtype tensor.DType) tensor.QuantTraits {
	traits, _ := tensor.DTypeTraits(dtype)
	return traits
}

// DTypeTraits returns the exported quantization descriptor used by the model
// planners. An unknown dtype yields the zero descriptor.
func DTypeTraits(dtype tensor.DType) tensor.QuantTraits { return traitOf(dtype) }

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
		traits := traitOf(dtype)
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
	traits := traitOf(dtype)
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
