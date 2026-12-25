//go:build hip && linux

package qwen35

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/gguf"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func TestQwen35OpenUploadsOnlyBoundWeights(t *testing.T) {
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	dev.Close()

	path := filepath.Join(t.TempDir(), "tiny-extra.gguf")
	if err := fixture.WriteTinyQwen35WithExtra(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	model, err := modelqwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := reader.Tensor("extra_unreferenced.weight"); !ok {
		t.Fatal("fixture missing extra tensor")
	}
	m, err := Open(model, core.Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{})
	if err != nil {
		t.Fatalf("Open from model bindings failed: %v", err)
	}
	defer m.Close()
	if _, exists := m.weights["extra_unreferenced.weight"]; exists {
		t.Fatal("unreferenced GGUF tensor was uploaded to device weight map")
	}
	if len(m.weights) != len(model.Bindings()) {
		t.Fatalf("uploaded weight entries = %d, want %d bindings", len(m.weights), len(model.Bindings()))
	}
	for _, b := range model.Bindings() {
		w, ok := m.weights[b.Name]
		if !ok || w.dtype != b.DType {
			t.Fatalf("binding %q missing or dtype mismatch in uploaded weights", b.Name)
		}
	}

	if _, err := Open(&modelqwen35.Model{Config: model.Config}, core.Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{}); err == nil ||
		!strings.Contains(err.Error(), "no weight bindings") {
		t.Fatalf("model without bindings accepted by Open: %v", err)
	}
}

func TestQwen35LMHeadNameFromBindingMetadata(t *testing.T) {
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	dev.Close()

	openModel := func(t *testing.T, path string) (*modelqwen35.Model, *Model) {
		r, err := gguf.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = r.Close() })
		mod, err := modelqwen35.Load(r)
		if err != nil {
			t.Fatal(err)
		}
		gm, err := Open(mod, core.Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = gm.Close() })
		return mod, gm
	}
	tiedPath := filepath.Join(t.TempDir(), "tied.gguf")
	if err := fixture.WriteTinyQwen35(tiedPath); err != nil {
		t.Fatal(err)
	}
	tiedMod, tiedGPU := openModel(t, tiedPath)
	if !tiedMod.OutputTied() || tiedGPU.outputName != "token_embd.weight" || tiedGPU.lmHeadWeightName() != "token_embd.weight" {
		t.Fatalf("tied output metadata wrong: tied=%v name=%q", tiedMod.OutputTied(), tiedGPU.outputName)
	}

	untiedPath := filepath.Join(t.TempDir(), "untied.gguf")
	if err := fixture.WriteTinyQwen35Untied(untiedPath); err != nil {
		t.Fatal(err)
	}
	untiedMod, untiedGPU := openModel(t, untiedPath)
	if untiedMod.OutputTied() || untiedGPU.outputName != "output.weight" || untiedGPU.lmHeadWeightName() != "output.weight" {
		t.Fatalf("untied output metadata wrong: tied=%v name=%q", untiedMod.OutputTied(), untiedGPU.outputName)
	}
}
