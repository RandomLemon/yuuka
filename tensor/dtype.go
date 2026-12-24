// Package tensor defines tensor dtypes, GGML block layouts, and reference
// numeric kernels used by the CPU backend.
package tensor

import (
	"errors"
	"fmt"
)

// DType is the on-disk GGML tensor type. Values match the GGUF ggml_type enum.
type DType uint32

const (
	F32    DType = 0
	F16    DType = 1
	Q4_0   DType = 2
	Q4_1   DType = 3
	Q5_0   DType = 6
	Q5_1   DType = 7
	Q8_0   DType = 8
	Q8_1   DType = 9
	Q2_K   DType = 10
	Q3_K   DType = 11
	Q4_K   DType = 12
	Q5_K   DType = 13
	Q6_K   DType = 14
	Q8_K   DType = 15
	IQ2XXS DType = 16
	IQ2XS  DType = 17
	IQ3XXS DType = 18
	IQ1S   DType = 19
	IQ4NL  DType = 20
	IQ3S   DType = 21
	IQ2S   DType = 22
	IQ4XS  DType = 23
	IQ1M   DType = 29
	BF16   DType = 30
	Q2_0   DType = 42
)

// ErrUnsupportedDType is returned when a dtype has no reader or kernel in the
// current build. Callers must surface it as a capability failure.
var ErrUnsupportedDType = errors.New("unsupported tensor dtype")

// String returns the GGML dtype name.
func (d DType) String() string {
	switch d {
	case F32:
		return "F32"
	case F16:
		return "F16"
	case BF16:
		return "BF16"
	case Q2_0:
		return "Q2_0"
	case Q4_0:
		return "Q4_0"
	case Q4_1:
		return "Q4_1"
	case Q5_0:
		return "Q5_0"
	case Q5_1:
		return "Q5_1"
	case Q8_0:
		return "Q8_0"
	case Q8_1:
		return "Q8_1"
	case Q2_K:
		return "Q2_K"
	case Q3_K:
		return "Q3_K"
	case Q4_K:
		return "Q4_K"
	case Q5_K:
		return "Q5_K"
	case Q6_K:
		return "Q6_K"
	case Q8_K:
		return "Q8_K"
	case IQ2XXS:
		return "IQ2_XXS"
	case IQ2XS:
		return "IQ2_XS"
	case IQ3XXS:
		return "IQ3_XXS"
	case IQ1S:
		return "IQ1_S"
	case IQ4NL:
		return "IQ4_NL"
	case IQ3S:
		return "IQ3_S"
	case IQ2S:
		return "IQ2_S"
	case IQ4XS:
		return "IQ4_XS"
	case IQ1M:
		return "IQ1_M"
	default:
		return fmt.Sprintf("DType(%d)", uint32(d))
	}
}

// Block describes the fixed element and byte size of one GGML storage block.
type Block struct {
	Elements int64
	Bytes    int64
}

// BlockLayout returns the known GGML storage block for a dtype. A known layout
// does not imply a decoding kernel; execution support is backend-specific.
func (d DType) BlockLayout() (Block, error) {
	if traits, ok := DTypeTraits(d); ok {
		return traits.Block, nil
	}
	return Block{}, fmt.Errorf("%w: %s", ErrUnsupportedDType, d)
}

// RowBytes returns the packed byte size of a row with columns elements.
func (d DType) RowBytes(columns int64) (uint64, error) {
	block, err := d.BlockLayout()
	if err != nil {
		return 0, err
	}
	if columns <= 0 {
		return 0, fmt.Errorf("invalid column count %d", columns)
	}
	if block.Elements > 1 && columns%block.Elements != 0 {
		return 0, fmt.Errorf("%s row width %d is not a multiple of %d",
			d, columns, block.Elements)
	}
	blocks := columns / block.Elements
	if blocks > (1<<63-1)/block.Bytes {
		return 0, fmt.Errorf("%s row byte size overflows", d)
	}
	return uint64(blocks) * uint64(block.Bytes), nil
}

// HIPSupported reports whether the HIP backend has kernels for the dtype.
func (d DType) HIPSupported() bool {
	traits, ok := DTypeTraits(d)
	return ok && traits.HIPDense
}

// HIPMoESupported reports whether the HIP grouped and selected expert kernels
// decode this dtype. The additional expert formats stay outside dense HIP ops.
func (d DType) HIPMoESupported() bool {
	traits, ok := DTypeTraits(d)
	return ok && traits.HIPMoE
}
