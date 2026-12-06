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
