package qwen35

import (
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func TestQwen35BindingsCoverModelWeights(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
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
	if len(bs) != len(r.Tensors()) {
		t.Fatalf("bindings = %d, want all %d referenced GGUF tensors", len(bs), len(r.Tensors()))
	}
	seen := map[string]bool{}
	hasOutput := false
	for _, b := range bs {
		if seen[b.Name] {
			t.Fatalf("duplicate binding %q", b.Name)
		}
		seen[b.Name] = true
		if b.Name == "output.weight" {
			hasOutput = true
		}
		if len(b.Packed) == 0 {
			t.Fatalf("binding %q has empty packed bytes", b.Name)
		}
	}
	if m.OutputTied() == hasOutput {
		t.Fatalf("OutputTied=%v inconsistent with output.weight binding=%v", m.OutputTied(), hasOutput)
	}
}
