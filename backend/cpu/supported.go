package cpu

import "github.com/yuuka-ai/yuuka/tensor"

// Supported reports whether this build has a CPU reference decoding kernel
// for the given dtype. It replaces the former tensor.DType.Supported query.
func Supported(dtype tensor.DType) bool {
	switch dtype {
	case tensor.F32,
		tensor.F16,
		tensor.Q4_0,
		tensor.Q5_0,
		tensor.Q8_0,
		tensor.Q4_K,
		tensor.Q5_K,
		tensor.Q6_K,
		tensor.IQ2XXS,
		tensor.IQ2XS,
		tensor.IQ3XXS,
		tensor.IQ4NL,
		tensor.IQ3S,
		tensor.IQ2S,
		tensor.IQ4XS,
		tensor.IQ1M,
		tensor.BF16,
		tensor.Q2_0:
		return true
	default:
		return false
	}
}
