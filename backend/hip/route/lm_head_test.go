//go:build hip && linux

package route

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestSelectLMHeadPath(t *testing.T) {
	cases := []struct {
		name      string
		dtype     tensor.DType
		rows      int64
		nIn, nOut int64
		want      bool
	}{
		{"single row", tensor.Q6_K, 1, 2560, 248320, true},
		{"speculative block", tensor.Q6_K, 16, 2560, 248320, true},
		{"above row cap", tensor.Q6_K, 17, 2560, 248320, false},
		{"zero rows", tensor.Q6_K, 0, 2560, 248320, false},
		{"narrow output", tensor.Q6_K, 1, 2048, 511, false},
		{"k-quant 512 output", tensor.Q6_K, 1, 2048, 512, true},
		{"q4k 511", tensor.Q4_K, 1, 2048, 511, false},
		{"q5k 512", tensor.Q5_K, 1, 2048, 512, true},
		{"q6k 512", tensor.Q6_K, 1, 2048, 512, true},
		{"q8_0 512", tensor.Q8_0, 1, 2048, 512, false},
		{"f16 512", tensor.F16, 1, 2048, 512, false},
		{"q4k 1024", tensor.Q4_K, 1, 2048, 1024, true},
		{"smallest selected width", tensor.Q6_K, 1, 2560, 1024, true},
		{"width not a K step", tensor.Q6_K, 1, 2560 + 128, 248320, false},
		{"q8_0", tensor.Q8_0, 1, 2560, 151936, true},
		{"f16", tensor.F16, 1, 4096, 151936, true},
		{"unsupported dtype", tensor.Q2_K, 1, 2560, 248320, false},
	}
	for _, c := range cases {
		got := SelectLMHeadPath(c.dtype, c.rows, c.nIn, c.nOut)
		if got != c.want {
			t.Errorf("%s: got %v want %v", c.name, got, c.want)
		}
	}
}

// TestSelectDecodeGemvPath pins the decode matvec route around the per-dtype
// floor: the streaming kernel serves non-F32 projections from 256 outputs and
// F32 projections from 512 outputs. The 256-output F32 router keeps the per-row
// block, while the 256-output Q8_0 hyper-connection down projection takes the
// streaming route. The 32/128-output recurrent and indexer projections stay
// below the floor.
func TestSelectDecodeGemvPath(t *testing.T) {
	cases := []struct {
		dtype      tensor.DType
		nIn, nOut  int64
		int8Matvec bool
		want       DecodeGemvPath
	}{
		{tensor.Q5_K, 2048, 512, false, DecodeGemvStreaming},
		{tensor.Q6_K, 2048, 512, false, DecodeGemvStreaming},
		{tensor.Q4_K, 2048, 511, false, DecodeGemvStreaming},
		{tensor.Q8_0, 2048, 512, false, DecodeGemvStreaming},
		{tensor.F16, 2048, 512, false, DecodeGemvStreaming},
		{tensor.Q8_0, 2048, 511, false, DecodeGemvStreaming},
		{tensor.Q8_0, 2048, 256, false, DecodeGemvStreaming},
		{tensor.F16, 2048, 256, false, DecodeGemvStreaming},
		{tensor.Q8_0, 2048, 255, false, DecodeGemvPerRow},
		{tensor.F32, 2048, 256, false, DecodeGemvPerRow},
		{tensor.F32, 2048, 32, false, DecodeGemvPerRow},
		{tensor.F32, 2048, 512, false, DecodeGemvStreaming},
	}
	for _, c := range cases {
		got := SelectDecodeGemvPath(c.dtype, c.nIn, c.nOut, c.int8Matvec)
		if got != c.want {
			t.Errorf("%v nIn=%d nOut=%d: got %v want %v", c.dtype, c.nIn, c.nOut,
				got, c.want)
		}
	}
	// The qwen4exp exact prefill route pins a 512-output floor for every dtype
	// so its final decode step stays bitwise reproducible.
	exactCases := []struct {
		dtype     tensor.DType
		nIn, nOut int64
		want      DecodeGemvPath
	}{
		{tensor.Q8_0, 2048, 256, DecodeGemvPerRow},
		{tensor.F16, 2048, 256, DecodeGemvPerRow},
		{tensor.Q4_K, 2048, 511, DecodeGemvPerRow},
		{tensor.Q8_0, 2048, 512, DecodeGemvStreaming},
		{tensor.F32, 2048, 512, DecodeGemvStreaming},
	}
	for _, c := range exactCases {
		got := SelectDecodeGemvPathWithFloor(c.dtype, c.nIn, c.nOut, false, 512)
		if got != c.want {
			t.Errorf("exact %v nIn=%d nOut=%d: got %v want %v", c.dtype, c.nIn, c.nOut,
				got, c.want)
		}
	}
}
