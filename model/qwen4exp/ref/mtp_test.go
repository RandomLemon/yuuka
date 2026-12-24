package ref

import (
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"math"
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

// TestMTPForwardBuildsDraftKV drives the CPU MTP draft block through the same
// shape a speculative decoder uses: prefill the target, replay the MTP layer
// over the prefilled positions to build its draft KV, then draft the next
// token from the last target hidden state.
func TestMTPForwardBuildsDraftKV(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-qwen4exp-fused-mtp.gguf")
	if err := fixture.WriteTinyQwen4ExpFusedMTP(path); err != nil {
		t.Fatal(err)
	}
	m, err := qwen4exp.Load(openModel(t, path))
	if err != nil {
		t.Fatal(err)
	}
	if m.MTP == nil {
		t.Fatal("fixture did not bind the MTP draft block")
	}
	st, err := NewStateWithFormat(m.Config, 64, memory.DefaultKVFormat)
	if err != nil {
		t.Fatal(err)
	}
	// Prefill all but the last token so the target hidden state for the draft
	// input exists without committing the token itself.
	tokens := []int32{5, 9, 3, 7, 11}
	hNextn := make([][]float32, len(tokens))
	trace := Trace{Layer: func(pos, layer int, residual []float32) {
		if layer == len(m.Layers)-1 {
			hNextn[pos] = append([]float32(nil), residual...)
		}
	}}
	if _, err := ForwardTrace(m, tokens[:len(tokens)-1], st, trace); err != nil {
		t.Fatal(err)
	}
	zeros := make([]float32, m.Config.HCWidth())
	for k := 0; k < len(tokens)-1; k++ {
		prev := zeros
		if k > 0 {
			prev = hNextn[k-1]
		}
		if _, _, err := MTPForward(m, st, tokens[k], prev, false); err != nil {
			t.Fatalf("MTP replay position %d: %v", k, err)
		}
	}
	if st.mtpPos != len(tokens)-1 {
		t.Fatalf("MTP position after replay is %d, want %d", st.mtpPos, len(tokens)-1)
	}
	logits, nextn, err := MTPForward(m, st, tokens[len(tokens)-1], hNextn[len(tokens)-2], true)
	if err != nil {
		t.Fatal(err)
	}
	if len(logits) != int(m.Config.VocabSize) || len(nextn) != int(m.Config.HCWidth()) {
		t.Fatalf("MTP outputs are %d logits and %d hidden values", len(logits), len(nextn))
	}
	best, spread := 0, float32(0)
	for i, value := range logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("MTP logit %d is not finite: %v", i, value)
		}
		if value > logits[best] {
			best = i
		}
		spread = max(spread, value-logits[0])
	}
	if spread == 0 {
		t.Fatal("MTP logits are degenerate")
	}
	if st.mtpPos != len(tokens) {
		t.Fatalf("MTP position after draft is %d, want %d", st.mtpPos, len(tokens))
	}
	if best < 0 || best >= int(m.Config.VocabSize) {
		t.Fatalf("MTP argmax %d is outside the vocabulary", best)
	}
}
