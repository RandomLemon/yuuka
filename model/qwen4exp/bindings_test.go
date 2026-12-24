package qwen4exp

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func TestQwen4BindingsViewsVectorsAndPLE(t *testing.T) {
	path := filepath.Join(t.TempDir(), "fused.gguf")
	if err := fixture.WriteTinyQwen4ExpFusedMTP(path); err != nil {
		t.Fatal(err)
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	bs := m.Bindings()
	byName := map[string]int{}
	for i, b := range bs {
		byName[b.Name] = i
	}
	for _, view := range []string{"blk.0.attn_qkv.weight", "blk.0.ssm_beta.weight", "blk.0.hc_attn_down.weight", "blk.0.hc_attn_inject.weight"} {
		i, ok := byName[view]
		if !ok {
			t.Fatalf("missing logical view binding %q", view)
		}
		b := bs[i]
		// Packed bytes must be exactly the model matrix's packed slice.
		var mat tensor.Matrix
		switch view {
		case "blk.0.attn_qkv.weight":
			mat = m.Layers[0].Recurrent.QKV
		case "blk.0.ssm_beta.weight":
			mat = m.Layers[0].Recurrent.Beta
		}
		if mat.Data != nil && (!bytes.Equal(b.Packed, mat.Data) || b.DType != mat.DType) {
			t.Fatalf("view %q packed bytes do not match model matrix", view)
		}
	}
	if _, ok := byName["blk.0.attn_qkv_gate.weight"]; ok {
		t.Fatal("physical fused parent key leaked into logical weight bindings")
	}
	idx, ok := byName["blk.0.ssm_conv1d.weight"]
	if !ok {
		t.Fatal("missing raw vector binding for ssm_conv1d.weight")
	}
	vb := bs[idx]
	if len(vb.Packed) == 0 || vb.DType != tensor.F32 || len(vb.Floats) != len(m.Layers[0].Recurrent.Conv) {
		t.Fatalf("vector binding lost raw packed bytes or decoded floats: %+v", vb)
	}
	_, hasOut := byName["output.weight"]
	if m.OutputTied() != !hasOut {
		t.Fatalf("OutputTied=%v vs output binding presence=%v", m.OutputTied(), hasOut)
	}
	if advise := m.PLEAdviseRandom(); advise != nil {
		if err := advise(); err != nil {
			t.Fatalf("PLEAdviseRandom closure failed: %v", err)
		}
	}
}
