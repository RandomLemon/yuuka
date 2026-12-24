package ref

import (
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func fixture4(t *testing.T) *qwen4exp.Model {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny4.gguf")
	if err := fixture.WriteTinyQwen4Exp4Layer(path); err != nil {
		t.Fatal(err)
	}
	r := openModel(t, path)
	for _, dtype := range []tensor.DType{tensor.F32, tensor.F16, tensor.BF16, tensor.Q2_0, tensor.Q4_K,
		tensor.Q5_K, tensor.Q6_K, tensor.Q8_0, tensor.IQ4NL, tensor.IQ4XS, tensor.IQ2S, tensor.IQ3XXS, tensor.IQ3S} {
		if r.DTypeSummary()[dtype] == 0 {
			t.Fatalf("fixture lacks %s", dtype)
		}
	}
	m, err := qwen4exp.Load(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Layers) != 4 || m.Layers[1].PLE == nil || m.Layers[3].QSA == nil || m.Config.HCCount != 4 {
		t.Fatal("incorrect four-layer topology")
	}
	return m
}

func openModel(t *testing.T, path string) *gguf.Reader {
	t.Helper()
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	return r
}
