//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestIQDTypeCapabilities(t *testing.T) {
	for _, dtype := range []tensor.DType{tensor.IQ2XXS, tensor.IQ2XS, tensor.IQ2S, tensor.IQ3S, tensor.IQ1M} {
		if !cpu.Supported(dtype) {
			t.Fatalf("%s has no CPU decoder", dtype)
		}
		if dtype.HIPSupported() {
			t.Fatalf("%s incorrectly reports a HIP kernel", dtype)
		}
		if !dtype.HIPMoESupported() {
			t.Fatalf("%s has no HIP MoE kernel", dtype)
		}
		if _, err := dtype.BlockLayout(); err != nil {
			t.Fatalf("%s block layout: %v", dtype, err)
		}
	}
	for _, dtype := range []tensor.DType{tensor.F32, tensor.F16, tensor.Q4_0, tensor.Q5_0, tensor.Q8_0, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K} {
		if !dtype.HIPSupported() {
			t.Fatalf("%s lost HIP support", dtype)
		}
		if !dtype.HIPMoESupported() {
			t.Fatalf("%s lost HIP MoE support", dtype)
		}
	}
	for _, dtype := range []tensor.DType{tensor.Q2_K, tensor.Q3_K, tensor.Q8_K, tensor.IQ1S} {
		if dtype.HIPMoESupported() {
			t.Fatalf("%s incorrectly reports a HIP MoE kernel", dtype)
		}
	}
}

func TestFlashNextDTypeCapabilities(t *testing.T) {
	for _, dtype := range []tensor.DType{tensor.BF16, tensor.Q2_0, tensor.IQ4NL, tensor.IQ4XS, tensor.IQ3XXS} {
		wantDense := dtype != tensor.Q2_0 && dtype != tensor.IQ3XXS
		if !cpu.Supported(dtype) || !cpu.Supported(dtype) || dtype.HIPSupported() != wantDense || !dtype.HIPMoESupported() {
			t.Errorf("%s has incorrect CPU, HIP dense, or HIP expert capabilities", dtype)
		}
	}
	for _, dtype := range []tensor.DType{tensor.IQ2XXS, tensor.IQ2XS, tensor.IQ2S, tensor.IQ3S, tensor.IQ1M} {
		if !cpu.Supported(dtype) || !cpu.Supported(dtype) || dtype.HIPSupported() || !dtype.HIPMoESupported() {
			t.Errorf("%s has incorrect CPU, HIP dense, or HIP expert capabilities", dtype)
		}
	}
	if cpu.Supported(tensor.Q2_K) {
		t.Error("known layout without a decoder must not support lookup")
	}
}
