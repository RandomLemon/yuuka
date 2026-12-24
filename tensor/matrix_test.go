package tensor_test

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestMatrixValidateChecksLayoutAndBytesOnly(t *testing.T) {
	// Q2_K has a known GGML block layout (256 elements / 84 bytes) but no CPU
	// execution kernel. Validate checks block layout and byte length only;
	// CPU execution capability is queried via backend/cpu.Supported.
	rb, err := tensor.Q2_K.RowBytes(256)
	if err != nil {
		t.Fatal(err)
	}
	m := tensor.Matrix{DType: tensor.Q2_K, Rows: 2, Cols: 256, Data: make([]byte, 2*rb)}
	if err := m.Validate(); err != nil {
		t.Fatalf("block-valid Q2_K matrix failed Validate: %v", err)
	}
	m.Data = m.Data[:len(m.Data)-1]
	if err := m.Validate(); err == nil {
		t.Fatal("wrong byte length accepted by Validate")
	}
	if err := (tensor.Matrix{DType: tensor.F32, Rows: 0, Cols: 4}).Validate(); err == nil {
		t.Fatal("zero rows accepted by Validate")
	}
}
