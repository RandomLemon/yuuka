package modelload

import (
	"github.com/yuuka-ai/yuuka/internal/prefill"
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func TestRecommendedPrefillChunkSharedRules(t *testing.T) {
	cfg := &qwen35.Config{
		Architecture: qwen35.Architecture, BlockCount: 32, HiddenSize: 2560, FFNSize: 9216,
		HeadCount: 16, KVHeadCount: 4, HeadDim: 256,
	}
	if got := RecommendedPrefillChunk("gfx1151", cfg, "Q4_K_M", qwen35.KVF16, 2048, 512); got != 1024 {
		t.Fatalf("matching gfx1151 Q4_K_M F16 geometry got %d, want 1024", got)
	}
	if got := RecommendedPrefillChunk("gfx1151:extra", cfg, "Q4_K_M", qwen35.KVF16, 1024, 512); got != 1024 {
		t.Fatalf("arch with colon suffix got %d, want 1024", got)
	}
	for _, tc := range []struct {
		arch, quant string
		format      qwen35.KVFormat
		prompt      int
	}{
		{"cpu", "Q4_K_M", qwen35.KVF16, 2048},
		{"gfx1151", "Q8_0", qwen35.KVF16, 2048},
		{"gfx1151", "Q4_K_M", qwen35.KVQ8_0, 2048},
		{"gfx1151", "Q4_K_M", qwen35.KVF16, 512},
		{"gfx1151", "Q4_K_M", qwen35.KVF16, 16384},
	} {
		if got := RecommendedPrefillChunk(tc.arch, cfg, tc.quant, tc.format, tc.prompt, 512); got != 512 {
			t.Fatalf("non-matching case (%s %s %v p=%d) got %d, want fallback 512", tc.arch, tc.quant, tc.format, tc.prompt, got)
		}
	}
	// Non-positive fallback uses prefill.DefaultChunk (512); nil cfg returns fallback.
	if got := RecommendedPrefillChunk("cpu", nil, "", qwen35.KVF16, 0, 0); got != prefill.DefaultChunk {
		t.Fatalf("nil cfg fallback = %d, want %d", got, prefill.DefaultChunk)
	}
}

// TestRecommendedPrefillChunkIgnoresGGUFArchitecture pins that the measured
// rule keys on the device architecture, not on the GGUF general.architecture
// value: passing a model architecture name must fall back instead of selecting
// the measured chunk.
func TestRecommendedPrefillChunkIgnoresGGUFArchitecture(t *testing.T) {
	cfg := &qwen35.Config{
		Architecture: qwen35.Architecture, BlockCount: 32, HiddenSize: 2560, FFNSize: 9216,
		HeadCount: 16, KVHeadCount: 4, HeadDim: 256,
	}
	for _, arch := range []string{"qwen35", qwen35.Architecture, qwen35.MoEArchitecture} {
		if got := RecommendedPrefillChunk(arch, cfg, "Q4_K_M", qwen35.KVF16, 2048, 512); got != 512 {
			t.Fatalf("GGUF architecture %q got %d, want fallback 512", arch, got)
		}
	}
	if got := RecommendedPrefillChunk("gfx1151", cfg, "Q4_K_M", qwen35.KVF16, 2048, 512); got != 1024 {
		t.Fatalf("device architecture got %d, want 1024", got)
	}
}

func TestQuantizationLabelFromFixture(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "tiny.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	label := QuantizationLabel(r)
	if label == "" {
		t.Fatal("empty quantization label")
	}
}
