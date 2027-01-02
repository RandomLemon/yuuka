package ref

import (
	"bytes"
	"encoding/binary"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"math"
	"slices"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tensor"
)

func f32Matrix(cols int, values ...float32) tensor.Matrix {
	data := make([]byte, 4*len(values))
	_, _ = binary.Encode(data, binary.LittleEndian, values)
	return tensor.Matrix{Data: data, Rows: int64(len(values) / cols), Cols: int64(cols), DType: tensor.F32}
}

func closeFloats(t *testing.T, got, want []float32, limit float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length %d, want %d", len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i]) - float64(want[i])); !(d <= limit) {
			t.Fatalf("value %d: got %g, want %g (delta %g)", i, got[i], want[i], d)
		}
	}
}

func sameLogitBits(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("logit count %d, want %d", len(got), len(want))
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("logit %d: got %g, want %g bitwise", i, got[i], want[i])
		}
	}
}

func TestHyperConnectionMixAndWrite(t *testing.T) {
	c := &qwen4exp.Config{HiddenSize: 2, HCCount: 4, RMSNormEps: 1e-6}
	s := &scratch{
		residual:   []float32{1, -2, 3, 1, -8, 2, 4, 9},
		normalized: make([]float32, 8), gate: make([]float32, 8),
		lowRank: make([]float32, 1), inject: make([]float32, 4), in: make([]float32, 2), out: []float32{2, -3},
	}
	w := qwen4exp.HyperConnection{
		Norm: []float32{1, 2, 1.5, 0.5, 0.25, 1, 1, 0.75},
		Down: f32Matrix(8, 2, 0, 0, 0, -1, 0, 0, 0),
		Up:   f32Matrix(1, 1, 0, 1.5, -1, 0.5, 0, 2, -2),
		Inject: f32Matrix(8, 1, 0, 0, 0, 0, 0, 0, 0,
			0, 0, 2, 0, 0, 0, 0, 0,
			0, 0, 0, 0, -1, 0, 0, 0,
			0, 0, 0, 0, 0, 0, 3, 0),
	}
	norm := make([]float64, 8)
	for stream := range 4 {
		i := 2 * stream
		a, b := float64(s.residual[i]), float64(s.residual[i+1])
		d := math.Sqrt((a*a+b*b)/2 + c.RMSNormEps)
		norm[i], norm[i+1] = a*float64(w.Norm[i])/d, b*float64(w.Norm[i+1])/d
	}
	sigma := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	low := (2*norm[0] - norm[4]) / 4
	low *= sigma(low)
	want := make([]float32, 2)
	for i, slope := range []float64{1, 0, 1.5, -1, 0.5, 0, 2, -2} {
		want[i%2] += float32(norm[i]*sigma(slope*low)) / 4
	}
	if err := hcMix(s, c, w, true); err != nil {
		t.Fatal(err)
	}
	closeFloats(t, s.in, want, 1e-6)
	res := slices.Clone(s.residual)
	for stream, logit := range []float64{norm[0], 2 * norm[2], -norm[4], 3 * norm[6]} {
		for i := range s.out {
			res[2*stream+i] += float32(2*sigma(logit/4)) * s.out[i]
		}
	}
	save := slices.Clone(s.residual)
	noInject := w
	noInject.Inject = tensor.Matrix{}
	if err := hcMix(s, c, noInject, false); err != nil {
		t.Fatal(err)
	}
	closeFloats(t, s.in, want, 1e-6)
	closeFloats(t, s.residual, save, 0)
	hcCombine(s)
	closeFloats(t, s.residual, res, 1e-6)
}

func TestPLEHistoryAndConvolution(t *testing.T) {
	const eos int32 = 248044
	p := qwen4exp.PLEConfig{
		EOSTokenID: int64(eos), HeadsPerNGram: 1,
		LayerMultipliers: []uint64{23703573157769, 20109073645365, 8052911324071},
		HeadOffsets:      []uint64{0, 101}, HeadVocabSizes: []uint64{101, 97},
	}
	ids := make([]uint64, 2)
	for _, tc := range []struct {
		next, old, recent   int32
		wantRecent, wantOld int32
	}{
		{eos, 12, 34, 34, 12},
		{35, 12, eos, eos, eos},
		{35, 12, -1, eos, eos},
		{35, eos, 34, 34, eos},
	} {
		p.HashRows(ids, tc.next, []int32{tc.old, tc.recent})
		bigram := uint64(tc.next)*p.LayerMultipliers[0] ^ uint64(tc.wantRecent)*p.LayerMultipliers[1]
		trigram := bigram ^ uint64(tc.wantOld)*p.LayerMultipliers[2]
		if ids[0] != bigram%101 || ids[1] != 101+trigram%97 {
			t.Fatalf("token history %+v selected %v", tc, ids)
		}
	}
	for _, tc := range []struct{ dot, want float32 }{
		{4, 0.8807971}, {-4, 0.11920292}, {0, 0.5}, {0.00000001, 0.50025},
	} {
		closeFloats(t, []float32{pleGate(tc.dot)}, []float32{tc.want}, 1e-7)
	}
	history := []float32{1, 99, 98, 2, 97, 96, 3, 95, 94}
	res := []float32{3}
	pleConvolve(res, []float32{0.5}, []float32{4}, []float32{1, -1, 2, 0.5}, history, 4, 3)
	sum := float32(1 - 2 + 2*3 + 0.5*4)
	closeFloats(t, res, []float32{3.5 + sum/float32(1+math.Exp(-float64(sum)))}, 1e-6)
	closeFloats(t, history, []float32{99, 98, 2, 97, 96, 3, 95, 94, 4}, 0)
}

func TestSigmoidGDNHeadMapping(t *testing.T) {
	s := make([]float32, 4)
	out := make([]float32, 4)
	cpu.GDNPerTokenScan(s, make([]float32, 1), make([]float32, 1),
		[]float32{2, 3, 4, 5, 6, 7, 8, 9}, make([]float32, 4), []float32{1, 1, 1, 1},
		out, 1, 2, 4, 1, 8)
	closeFloats(t, out, []float32{48, 105, 64, 135}, 0)
	gated := slices.Clone(out)
	z := []float32{-1, 0, 1, 2}
	cpu.GDNNormGate(gated, z, []float32{1}, 1, 4, 1, 1e-6, cpu.GateSigmoid)
	cpu.GDNNormGate(out, z, []float32{1}, 1, 4, 1, 1e-6, cpu.GateSiLU)
	for i, logit := range z {
		want := float32(1 / (1 + math.Exp(-float64(logit))))
		if math.Abs(float64(gated[i]-want)) > 1e-6 || math.Abs(float64(out[i]-want*logit)) > 1e-6 {
			t.Fatalf("head %d: sigmoid %g, SiLU %g", i, gated[i], out[i])
		}
	}
}

func TestChunkedForwardAndPagedRestore(t *testing.T) {
	m := fixture4(t)
	cfg := m.Config
	tokens := []int32{4, 7, 17, 256, 3, 40, 41, 5, 15, 69, 70, 91, 256, 1, 2, 3, 5, 8, 13, 21}
	for _, format := range []memory.KVFormat{memory.KVF32, memory.KVF16, memory.KVQ8_0} {
		t.Run(format.String(), func(t *testing.T) {
			pool, err := NewKVPool(cfg, 8, 16, format)
			if err != nil {
				t.Fatal(err)
			}
			a, err := memory.NewAllocator(8, 16)
			if err != nil {
				t.Fatal(err)
			}
			newState := func() *State {
				table := memory.NewTable(a)
				t.Cleanup(func() {
					if err := table.Release(); err != nil {
						t.Errorf("table release: %v", err)
					}
				})
				if err := table.Cover(len(tokens)); err != nil {
					t.Fatal(err)
				}
				state, err := NewPagedState(cfg, pool, table, len(tokens))
				if err != nil {
					t.Fatal(err)
				}
				return state
			}
			ref, chunked, fork := newState(), newState(), newState()
			for pos, id := range tokens {
				want, err := Step(m, id, ref)
				if err != nil {
					t.Fatal(err)
				}
				if pos == 15 || pos == 17 {
					copied := (ref.Pos-1)/pool.BlockSize() + 1
					for i := range copied {
						src, _, _ := ref.Table().Map(i * pool.BlockSize())
						dst, _, _ := fork.Table().Map(i * pool.BlockSize())
						if err := pool.CopyBlock(dst, src); err != nil {
							t.Fatal(err)
						}
						l := pool.layers[3]
						size := pool.blockSize / l.ratio * pool.indexRowBytes
						if !bytes.Equal(page(l.index, src, size), page(l.index, dst, size)) {
							t.Fatal("compressed keys were not copied")
						}
					}
					snap := ref.Snapshot()
					if err := fork.RestoreAt(snap, ref.Pos); err != nil {
						t.Fatal(err)
					}
					if err := fork.RestoreAt(snap, ref.Pos-1); err == nil || fork.Pos != ref.Pos {
						t.Fatal("accepted a position inconsistent with the saved tail")
					}
					if !bytes.Equal(snap, fork.Snapshot()) {
						t.Fatal("snapshot round trip changed bytes")
					}
					after := fork.Snapshot()
					bad := slices.Clone(after)
					binary.LittleEndian.PutUint32(bad[8:], 0x3f800000)
					tail := fork.layers[3].indexer
					off := len(bad) - 4*(len(tail.raw)+1)
					binary.LittleEndian.PutUint32(bad[off:], 4)
					if err := fork.Restore(bad); err == nil || !bytes.Equal(after, fork.Snapshot()) {
						t.Fatal("invalid tail mutated state or was accepted")
					}
				} else if pos == 16 || pos == 18 {
					got, err := Step(m, id, fork)
					if err != nil {
						t.Fatal(err)
					}
					sameLogitBits(t, got, want)
				}
				if pos == len(tokens)-1 {
					for _, span := range [][2]int{{0, 2}, {2, 5}, {5, 10}, {10, 17}, {17, len(tokens)}} {
						got, err := Prefill(m, tokens[span[0]:span[1]], chunked, span[1] == len(tokens))
						if err != nil {
							t.Fatal(err)
						}
						if span[1] == len(tokens) {
							sameLogitBits(t, got, want)
						}
					}
					if !bytes.Equal(chunked.Snapshot(), ref.Snapshot()) {
						t.Fatal("chunked state differs")
					}
				}
			}
			id, _, _ := fork.Table().Map(0)
			pool.ClearBlock(id)
			l := pool.layers[3]
			mainK, mainV, err := pool.main.LayerStorage(3)
			if err != nil {
				t.Fatal(err)
			}
			for _, data := range [][]byte{page(mainK, id, pool.blockSize*pool.rowBytes),
				page(mainV, id, pool.blockSize*pool.rowBytes),
				page(l.index, id, pool.blockSize/l.ratio*pool.indexRowBytes)} {
				if !bytes.Equal(data, make([]byte, len(data))) {
					t.Fatal("page clear did not clear both tracks")
				}
			}
		})
	}
	st, err := NewState(cfg, 1)
	if err != nil || st.pool.BlockSize() != 4 {
		t.Fatalf("single-token page must fit compression ratio: %v", err)
	}
	if _, err := NewKVPool(cfg, 1, 3, memory.KVF16); err == nil {
		t.Fatal("accepted incompatible page size")
	}
}

func TestPLEPipeline(t *testing.T) {
	c := &qwen4exp.Config{HiddenSize: 2, HCCount: 4, RMSNormEps: 1e-6, PLE: qwen4exp.PLEConfig{
		Layers: []int64{1}, NGramSize: 3, HeadsPerNGram: 1, HeadCount: 2, HeadDim: 1,
		ConvKernel: 4, EOSTokenID: 248044, LayerMultipliers: []uint64{3, 5, 7},
		HeadOffsets: []uint64{0, 1}, HeadVocabSizes: []uint64{1, 1},
	}}
	c.DeriveWidths()
	m := &qwen4exp.Model{Config: c, PLETable: f32Matrix(1, 1, 3)}
	w := &qwen4exp.PLE{
		Key:       f32Matrix(2, 1, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, -1, -1, 0, 0, 1),
		Value:     f32Matrix(2, 1, 0, 0, 1),
		NormKey:   []float32{1, 2, 1, 0.5, 0.4, 1, 1.5, 1},
		NormQuery: []float32{2, 1, 0.5, 1, 1, 1, 1, 2},
		NormConv:  []float32{1, 1, 2, 4, 0.5, 1, 0.5, 3},
		Conv:      make([]float32, 32),
	}
	for i := range w.Conv {
		w.Conv[i] = float32(i%9-4) / 7
	}
	hist := &pleState{prev: []int32{9, 248044}, conv: make([]float32, 9*8)}
	for i := range hist.conv {
		hist.conv[i] = float32(i%11-5) / 3
	}
	s := &scratch{residual: []float32{1, 0, -1, 1, 1, 0, 0, -1}, ple: newPLEScratch(c)}
	want := slices.Clone(s.residual)
	key := []float64{1, 3, -1, -3, 1, -3, -1, 3}
	for i := 0; i < len(want); i += 2 {
		query0, query1 := float64(want[i]), float64(want[i+1])
		key0, key1 := key[i], key[i+1]
		qrms := math.Sqrt((query0*query0+query1*query1)/2 + c.RMSNormEps)
		krms := math.Sqrt((key0*key0+key1*key1)/2 + c.RMSNormEps)
		score := (key0*query0*float64(w.NormKey[i]*w.NormQuery[i]) +
			key1*query1*float64(w.NormKey[i+1]*w.NormQuery[i+1])) / (qrms * krms * math.Sqrt2)
		gateLogit := math.Copysign(math.Sqrt(math.Abs(score)), score)
		gate := 1 / (1 + math.Exp(-gateLogit))
		rms := math.Sqrt(5*gate*gate + c.RMSNormEps)
		for d, value := range []float64{1, 3} {
			ch := i + d
			gated := value * gate
			normalized := gated / rms * float64(w.NormConv[ch])
			sum := float64(w.Conv[ch*4+3]) * normalized
			for tap := range 3 {
				sum += float64(w.Conv[ch*4+tap]) * float64(hist.conv[tap*3*8+ch])
			}
			want[ch] += float32(gated + sum/(1+math.Exp(-sum)))
		}
	}
	if err := applyPLE(m, w, hist, s, 12); err != nil {
		t.Fatal(err)
	}
	closeFloats(t, s.residual, want, 1e-6)
	if !slices.Equal(hist.prev, []int32{248044, 12}) {
		t.Fatalf("updated PLE history: %v", hist.prev)
	}
}
