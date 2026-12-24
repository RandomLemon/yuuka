//go:build hip && linux

package gpu

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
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
	model, err := qwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := reader.Tensor("extra_unreferenced.weight"); !ok {
		t.Fatal("fixture missing extra tensor")
	}
	m, err := Open(model, Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{})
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

	if _, err := Open(&qwen35.Model{Config: model.Config}, Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{}); err == nil ||
		!strings.Contains(err.Error(), "no weight bindings") {
		t.Fatalf("model without bindings accepted by Open: %v", err)
	}
}

func TestQwen4WeightsBindingCrossCheck(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4Fixture(t)
	_ = reader
	specs, err := qwen4Weights(model, 16)
	if err != nil {
		t.Fatalf("qwen4Weights from model bindings failed: %v", err)
	}
	if len(specs) != len(model.Bindings()) {
		t.Fatalf("specs=%d bindings=%d", len(specs), len(model.Bindings()))
	}
	for _, s := range specs {
		if s.name == "per_layer_token_embd.weight" {
			t.Fatal("host PLE table must not be in GPU upload specs")
		}
	}

	// Replace backing array with an identical-content copy: the byte view is no
	// longer the model's bound GGUF view and must be rejected.
	saved := model.Embedding.Data
	copied := append([]byte(nil), saved...)
	model.Embedding.Data = copied
	if _, err := qwen4Weights(model, 16); err == nil ||
		!strings.Contains(err.Error(), "does not match model weight binding") {
		t.Fatalf("foreign backing slice accepted by binding cross-check: %v", err)
	}
	model.Embedding.Data = saved

	if _, err := OpenQwen4(&qwen4exp.Model{Config: model.Config}, Options{Blocks: 16, BlockSize: 16}, Qwen4ExpOptions{}); err == nil ||
		!strings.Contains(err.Error(), "no weight bindings") {
		t.Fatalf("qwen4 model without bindings accepted by OpenQwen4: %v", err)
	}
}
