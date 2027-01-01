//go:build hip && linux

package route

import (
	"cmp"
	"slices"

	"github.com/yuuka-ai/yuuka/tensor"
)

// DecodeKind names the packed-block decode family of a quantization. Routes
// use it to select a decoder without hard-coding dtype switches in planners or
// the HIP bridge.
type DecodeKind uint8

const (
	// DecodeUnsupported is a dtype without an execution kernel.
	DecodeUnsupported DecodeKind = iota
	// DecodeDense is an unpacked 16- or 32-bit element layout.
	DecodeDense
	// DecodeQ4 is a 32-value symmetric 4-bit block.
	DecodeQ4
	// DecodeQ5 is a 32-value 5-bit block with a minimum.
	DecodeQ5
	// DecodeQ8 is a 32-value symmetric 8-bit block.
	DecodeQ8
	// DecodeKQuant is a 256-value super-block with six-bit sub-scales.
	DecodeKQuant
	// DecodeQ2 is the 64-value two-bit block used only by MoE experts.
	DecodeQ2
	// DecodeIQ4 is an IQ4 lookup-table codebook (IQ4_NL or IQ4_XS).
	DecodeIQ4
	// DecodeIQCodebook is an IQ2/IQ3/IQ1 codebook block.
	DecodeIQCodebook
)

// QuantTraits is the HIP quantization route descriptor consumed by the Go
// planners and route policy and generated from the single native
// quant_traits.def table. CPU decoding support is separate (quant.Supported).
type QuantTraits struct {
	DType tensor.DType
	// Block is the GGML packed storage block of one row.
	Block tensor.Block
	// Decode is the block decode family.
	Decode DecodeKind
	// Codebook names the lookup-table codebook when Decode is an IQ family.
	Codebook string
	// HIPDense reports a HIP dense matvec/GEMM kernel.
	HIPDense bool
	// HIPMoE reports a HIP grouped or selected expert kernel.
	HIPMoE bool
	// Int8Matvec reports the int8 decode matvec form.
	Int8Matvec bool
	// Int8Digits reports the dense int8 MMQ digit form.
	Int8Digits bool
	// MoEInt8Digits reports the grouped int8 WMMA expert digit form.
	MoEInt8Digits bool
	// MoEDP4A reports the grouped Q8_1 dp4a expert form.
	MoEDP4A bool
	// F16Dense reports the wide F16 dense WMMA decode form.
	F16Dense bool
	// F16Expert reports the grouped F16 WMMA expert decode form.
	F16Expert bool

	// DenseKAlign is the generic dense matvec/GEMM input alignment.
	DenseKAlign int64
	// StreamKAlign is the LM-head and streaming decode input alignment.
	StreamKAlign int64
	// MMQKAlign is the dense int8 MMQ input alignment; zero when unsupported.
	MMQKAlign int64
	// MMQNAlign is the dense int8 MMQ output alignment.
	MMQNAlign int64
	// F16DenseKAlign is the wide F16 dense input alignment.
	F16DenseKAlign int64
	// F16DenseNAlign is the wide F16 dense output alignment.
	F16DenseNAlign int64
	// F16DenseMinRows is the wide F16 dense row floor.
	F16DenseMinRows int64
	// F16DenseMaxRows is the wide F16 dense row ceiling; zero means unbounded.
	F16DenseMaxRows int64
	// LMHeadMinOutputs is the measured streaming LM-head output floor.
	LMHeadMinOutputs int64

	// MoEKAlign is the generic grouped/selected expert input alignment.
	MoEKAlign int64
	// MoEMMQKAlign is the int8 WMMA expert input alignment.
	MoEMMQKAlign int64
	// MoEMMQNAlign is the int8 WMMA expert output alignment.
	MoEMMQNAlign int64
	// MoEF16KAlign is the F16 WMMA expert input alignment.
	MoEF16KAlign int64
	// MoEF16NAlign is the F16 WMMA expert output alignment.
	MoEF16NAlign int64
	// MoEF16MinRows is the F16 WMMA expert row floor.
	MoEF16MinRows int64
	// MoEDP4AKAlign is the Q8_1 dp4a expert input alignment.
	MoEDP4AKAlign int64
	// MoEDP4ANAlign is the Q8_1 dp4a expert output alignment.
	MoEDP4ANAlign int64
}

// DTypeTraits returns the HIP route descriptor for dtype, or the zero value
// (Block.Bytes == 0) when dtype is not in the HIP descriptor table.
func DTypeTraits(dtype tensor.DType) QuantTraits {
	return quantTraitsByDType[dtype]
}

// AllQuantTraits returns every known HIP descriptor in ascending DType order.
func AllQuantTraits() []QuantTraits {
	all := make([]QuantTraits, 0, len(quantTraitsByDType))
	for _, traits := range quantTraitsByDType {
		all = append(all, traits)
	}
	slices.SortFunc(all, func(a, b QuantTraits) int { return cmp.Compare(a.DType, b.DType) })
	return all
}
