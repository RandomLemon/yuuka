//go:build hip && linux

package gpu

import (
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4FusedMTPHeadMatchesCPU checks the device MTP draft step against the
// CPU oracle on the same inputs. The target hidden state is taken from the CPU
// target so the comparison isolates the draft block and its head.
func TestQwen4FusedMTPHeadMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4FusedMTPFixture(t)
	cpuState, err := qwen4exp.NewStateWithFormat(model.Config, 64, memory.KVF32)
	qwen4OK(t, err)
	tokens := []int32{5, 9, 3, 7, 11}
	hNextn := make([][]float32, len(tokens))
	trace := qwen4exp.Trace{Layer: func(pos, layer int, residual []float32) {
		if layer == len(model.Layers)-1 {
			hNextn[pos] = append([]float32(nil), residual...)
		}
	}}
	_, err = model.ForwardTrace(tokens[:len(tokens)-1], cpuState, trace)
	qwen4OK(t, err)

	rt, err := NewQwen4RuntimeWithKVType(reader, model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()

	zeros := make([]float32, model.Config.HCCount*model.Config.HiddenSize)
	for k := 0; k < len(tokens)-1; k++ {
		prev := zeros
		if k > 0 {
			prev = hNextn[k-1]
		}
		if _, _, err := model.MTPForward(cpuState, tokens[k], prev, false); err != nil {
			t.Fatalf("cpu MTP replay %d: %v", k, err)
		}
		if _, _, err := rt.session.MTPStep(tokens[k], k, prev, false); err != nil {
			t.Fatalf("gpu MTP replay %d: %v", k, err)
		}
	}
	cpuLogits, cpuNextn, err := model.MTPForward(cpuState, tokens[len(tokens)-1], hNextn[len(tokens)-2], true)
	qwen4OK(t, err)
	gpuLogits, gpuNextn, err := rt.session.MTPStep(tokens[len(tokens)-1], len(tokens)-1, hNextn[len(tokens)-2], true)
	qwen4OK(t, err)
	var magnitude float32
	for _, value := range cpuNextn {
		magnitude = max(magnitude, float32(math.Abs(float64(value))))
	}
	if magnitude == 0 {
		t.Fatal("CPU MTP hidden state is degenerate")
	}
	qwen4Compare(t, gpuNextn, cpuNextn, 1e-2)
	qwen4Compare(t, gpuLogits, cpuLogits, 1e-2)
}

// TestQwen4MTPTargetNextn checks that the target decode plan captures the same
// trunk residual the CPU oracle uses as the MTP input.
func TestQwen4MTPTargetNextn(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(reader, model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	tokens := []int32{5, 9, 3, 7}
	_, layers, err := rt.session.ForwardTrace(tokens)
	qwen4OK(t, err)
	h, err := rt.session.HNextn()
	qwen4OK(t, err)
	qwen4Bitwise(t, h, layers[len(layers)-1])
}

// TestQwen4MTPDraftMatchesCPU builds the prompt draft KV on the device and
// compares the proposed draft tokens to the CPU oracle.
func TestQwen4MTPDraftMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11}
	const maxDraft = 3

	// CPU oracle: prefill all but the last prompt token, replay the draft KV,
	// then draft autoregressively.
	cpuState, err := qwen4exp.NewStateWithFormat(model.Config, 64, memory.KVF32)
	qwen4OK(t, err)
	hNextn := make([][]float32, len(tokens))
	trace := qwen4exp.Trace{Layer: func(pos, layer int, residual []float32) {
		if layer == len(model.Layers)-1 {
			hNextn[pos] = append([]float32(nil), residual...)
		}
	}}
	_, err = model.ForwardTrace(tokens[:len(tokens)-1], cpuState, trace)
	qwen4OK(t, err)
	zeros := make([]float32, model.Config.HCCount*model.Config.HiddenSize)
	for k := 0; k < len(tokens)-1; k++ {
		prev := zeros
		if k > 0 {
			prev = hNextn[k-1]
		}
		if _, _, err := model.MTPForward(cpuState, tokens[k], prev, false); err != nil {
			t.Fatalf("cpu MTP replay %d: %v", k, err)
		}
	}
	want := make([]int32, 0, maxDraft)
	token := tokens[len(tokens)-1]
	h := append([]float32(nil), hNextn[len(tokens)-2]...)
	for range maxDraft {
		logits, nextn, err := model.MTPForward(cpuState, token, h, true)
		qwen4OK(t, err)
		tok := int32(qwen4Argmax(logits))
		want = append(want, tok)
		token = tok
		h = append(h[:0], nextn...)
	}

	// GPU path.
	rt, err := NewQwen4RuntimeWithKVType(reader, model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	if _, err := rt.session.PrefillMTP(tokens, maxDraft); err != nil {
		t.Fatal(err)
	}
	got, err := rt.session.MTPDraft(maxDraft)
	qwen4OK(t, err)
	if len(got) != len(want) {
		t.Fatalf("draft lengths %d and %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("draft %d: got %d, want %d", i, got[i], want[i])
		}
	}
}

// TestQwen4MTPDecodeMatchesGreedy runs the full MTP loop for several draft
// depths. Every depth must emit the same tokens as plain greedy: the verifier
// decides acceptance, so a draft error can only cost speed.
func TestQwen4MTPDecodeMatchesGreedy(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11}
	const n = 6

	ref, err := NewQwen4RuntimeWithKVType(reader, model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, ref.Close()) }()
	logits, err := ref.session.Prefill(tokens, true)
	qwen4OK(t, err)
	want := make([]int32, 0, n)
	for range n {
		tok := int32(qwen4Argmax(logits))
		want = append(want, tok)
		logits, err = ref.session.Decode(tok)
		qwen4OK(t, err)
	}

	rt, err := NewQwen4RuntimeWithKVType(reader, model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	for _, maxDraft := range []int{1, 2, 3} {
		got, drafted, accepted, err := rt.session.MTPDecode(tokens, n, maxDraft)
		qwen4OK(t, err)
		if len(got) != n {
			t.Fatalf("maxDraft %d: MTP emitted %d tokens, want %d", maxDraft, len(got), n)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("maxDraft %d token %d: MTP emitted %d, greedy %d",
					maxDraft, i, got[i], want[i])
			}
		}
		t.Logf("maxDraft %d: drafted=%d accepted=%d", maxDraft, drafted, accepted)
	}
}
