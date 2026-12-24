package ref

import (
	"github.com/yuuka-ai/yuuka/backend/cpu"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"math"
	"slices"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
)

func TestQSABoundary(t *testing.T) {
	const ratio, budget, evicted, runnerUp = 4, 512, 19, 20
	c := &qwen4exp.Config{
		BlockCount: 1, ContextLength: 4096, HiddenSize: 5, VocabSize: 2,
		HeadCount: 1, KVHeadCount: 1, HeadDim: 2, RoPEDim: 2, RoPEFreqBase: 10000,
		RMSNormEps: 1e-6, CompressRatios: []int64{ratio},
		IndexerHeadCount: 1, IndexerHeadDim: 2, IndexerTopK: ratio * budget,
	}
	c.DeriveWidths()
	st, err := NewStateWithFormat(c, 2053, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	w := &qwen4exp.QSA{
		IndexerK:     f32Matrix(5, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0),
		IndexerQ:     f32Matrix(5, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0),
		IndexerQNorm: []float32{1, 1}, IndexerKNorm: []float32{1, 1},
		Q: f32Matrix(5, make([]float32, 20)...), K: f32Matrix(5, make([]float32, 10)...),
		V:     f32Matrix(5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0),
		O:     f32Matrix(2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
		QNorm: []float32{1, 1}, KNorm: []float32{1, 1},
	}
	head := f32Matrix(5, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0)
	// Inverse rotation makes all full blocks except the two inspected keys
	// align with the query after block-start RoPE.
	rotated := func(x, y float64, pos int) (float32, float32) {
		angle := -float64(pos)
		cos, sin := math.Cos(angle), math.Sin(angle)
		return float32(x*cos - y*sin), float32(x*sin + y*cos)
	}
	value := func(pos int) float32 { return float32(pos%31-15) / 16 }
	raw := func(block, offset int) (float32, float32) {
		x, y := 1.0, 0.0
		if block == evicted && offset == 0 {
			x = -8
		}
		if block == runnerUp {
			x, y = 0.25, math.Sqrt(0.9375)
		}
		return rotated(x, y, block*ratio)
	}
	marked := []int{2047, 2048, 2049, 2051, 2052, 2053}
	var traced []int
	for visible := 1; visible <= st.Capacity; visible++ {
		pos := visible - 1
		st.Pos = pos
		k0, k1 := raw(pos/ratio, pos%ratio)
		q0, q1 := rotated(1, 0, pos)
		copy(st.work.in, []float32{k0, k1, q0, q1, value(pos)})
		var trace Trace
		if slices.Contains(marked, visible) {
			trace.QSA = func(tracePos, layer int, selected, tail []int) {
				t.Helper()
				traced = append(traced, visible)
				if tracePos != pos || layer != 0 || len(selected) != min(visible/ratio, budget) || len(tail) != visible%ratio {
					t.Fatalf("visible %d: layer=%d pos=%d blocks=%d tail=%v", visible, layer, tracePos, len(selected), tail)
				}
				for i, block := range selected {
					want := i
					if visible >= 2052 && i >= evicted {
						want++
					}
					if block != want {
						t.Fatalf("visible %d block %d: got %d, want %d", visible, i, block, want)
					}
				}
				for i, p := range tail {
					if p != visible-visible%ratio+i {
						t.Fatalf("visible %d: incorrect tail %v", visible, tail)
					}
				}
			}
		}
		if err := st.qsaStep(0, w, trace); err != nil {
			t.Fatal(err)
		}
		if trace.QSA == nil {
			continue
		}
		if err := cpu.MatVec(head, st.work.logits, st.work.out); err != nil {
			t.Fatal(err)
		}
		// Q and K are zero, so attention is uniform over exactly the chosen
		// rows. Output head zero sees half their mean and head one negates it.
		var sum float64
		count := 0
		for p := range visible {
			if visible >= 2052 && p/ratio == evicted {
				continue
			}
			sum += float64(value(p))
			count++
		}
		want := float32(sum / (2 * float64(count)))
		closeFloats(t, st.work.logits, []float32{want, -want}, 1e-6)
		t.Logf("visible=%d blocks=%d tail=%v logits=%v", visible, len(st.work.qsa.selected),
			st.work.qsa.positions[len(st.work.qsa.selected)*ratio:], st.work.logits)
	}

	if !slices.Equal(traced, marked) {
		t.Fatalf("traced visible lengths %v, want %v", traced, marked)
	}

	// The negative high-magnitude raw key is canceled if RMSNorm runs
	// before averaging. Also check that moving RoPE to each token changes
	// the packed key because the four raw positions then rotate differently.
	correct := func(block int) []float32 {
		row, err := st.pool.indexRow(0, st.table, block)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float32, 2)
		if err := st.pool.indexFormat.DecodeRow(out, row); err != nil {
			t.Fatal(err)
		}
		return out
	}
	premature := func(block int, normalizeFirst bool) []float32 {
		out := make([]float32, 2)
		for offset := range ratio {
			x, y := raw(block, offset)
			key := []float32{x, y}
			if normalizeFirst {
				cpu.RMSNormInPlace(key, w.IndexerKNorm, float32(c.RMSNormEps))
			} else {
				cpu.ApplyRoPE(key, 1, 2, 2, 2, block*ratio+offset, c.RoPEFreqBase)
			}
			for i := range key {
				out[i] += key[i] / ratio
			}
		}
		if normalizeFirst {
			cpu.ApplyRoPE(out, 1, 2, 2, 2, block*ratio, c.RoPEFreqBase)
		} else {
			cpu.RMSNormInPlace(out, w.IndexerKNorm, float32(c.RMSNormEps))
		}
		return out
	}
	query := st.work.qsa.indexQ
	score := func(k []float32) float32 { return max(0, cpu.Dot(query, k)) }
	if !(score(correct(evicted)) < score(correct(runnerUp)) &&
		score(premature(evicted, true)) > score(premature(runnerUp, true))) {
		t.Fatal("moving key normalization before the mean should reverse the ranking")
	}
	earlyEvicted, earlyRunnerUp := score(premature(evicted, false)), score(premature(runnerUp, false))
	if earlyEvicted != 0 || earlyRunnerUp != 0 {
		t.Fatalf("early RoPE should promote block %d over %d on a tied score, got %g and %g",
			evicted, runnerUp, earlyEvicted, earlyRunnerUp)
	}

	clear(st.work.in)
	if err := st.selectQSA(0, w); err != nil {
		t.Fatal(err)
	}
	for i, block := range st.work.qsa.selected {
		if block != i {
			t.Fatalf("equal scores must select the lowest block IDs, got %d at %d", block, i)
		}
	}
}
