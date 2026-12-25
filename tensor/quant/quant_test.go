package quant

import (
	"errors"
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestSupportedDtypes(t *testing.T) {
	for _, dtype := range []tensor.DType{
		tensor.F32, tensor.F16, tensor.BF16, tensor.Q2_0, tensor.Q4_0,
		tensor.Q5_0, tensor.Q8_0, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K,
		tensor.IQ2XXS, tensor.IQ2XS, tensor.IQ2S, tensor.IQ3XXS, tensor.IQ3S,
		tensor.IQ4NL, tensor.IQ4XS, tensor.IQ1M,
	} {
		if !Supported(dtype) {
			t.Errorf("Supported(%s) = false, want true", dtype)
		}
	}
	for _, dtype := range []tensor.DType{tensor.Q2_K, tensor.Q3_K, tensor.Q8_1, tensor.Q8_K, tensor.IQ1S} {
		if Supported(dtype) {
			t.Errorf("Supported(%s) = true, want false", dtype)
		}
	}
}

func TestDequantizeBlockValidation(t *testing.T) {
	block, err := tensor.Q4_0.BlockLayout()
	if err != nil {
		t.Fatal(err)
	}
	src := make([]byte, block.Bytes)
	dst := make([]float32, block.Elements)
	if err := DequantizeBlock(dst, tensor.Q4_0, src); err != nil {
		t.Fatalf("valid block: %v", err)
	}
	if err := DequantizeBlock(dst, tensor.Q4_0, src[:len(src)-1]); err == nil {
		t.Fatal("accepted truncated block")
	}
	if err := DequantizeBlock(dst[:len(dst)-1], tensor.Q4_0, src); err == nil {
		t.Fatal("accepted destination with the wrong width")
	}
	if err := DequantizeBlock(make([]float32, 256), tensor.Q2_K, make([]byte, 84)); !errors.Is(err, tensor.ErrUnsupportedDType) {
		t.Fatalf("Q2_K error = %v, want ErrUnsupportedDType", err)
	}
}

func TestQuantizeQ8_0RowRoundTrip(t *testing.T) {
	row := make([]float32, 64)
	for i := range row {
		row[i] = float32(i%9-4) / 4
	}
	row[0] = 2
	encoded := make([]byte, len(row)/32*34)
	if err := QuantizeQ8_0Row(encoded, row); err != nil {
		t.Fatal(err)
	}
	decoded := make([]float32, len(row))
	if err := DequantizeRow(decoded, tensor.Q8_0, encoded); err != nil {
		t.Fatal(err)
	}
	for i := range row {
		if diff := math.Abs(float64(decoded[i] - row[i])); diff > 2.0/127.0+1e-6 {
			t.Fatalf("element %d: quantized %.6g, want %.6g", i, decoded[i], row[i])
		}
	}
	if err := QuantizeQ8_0Row(make([]byte, 34), row[:31]); err == nil {
		t.Fatal("accepted a non-32-aligned width")
	}
	row[0] = float32(math.NaN())
	if err := QuantizeQ8_0Row(encoded, row); err == nil {
		t.Fatal("accepted a NaN input")
	}
}
