//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"strings"
	"testing"

	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
)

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

	if _, err := OpenQwen4(&modelqwen4exp.Model{Config: model.Config}, core.Options{Blocks: 16, BlockSize: 16}, Qwen4ExpOptions{}); err == nil ||
		!strings.Contains(err.Error(), "no weight bindings") {
		t.Fatalf("qwen4 model without bindings accepted by OpenQwen4: %v", err)
	}
}
