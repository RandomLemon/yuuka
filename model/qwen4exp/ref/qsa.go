package ref

import (
	"cmp"
	"fmt"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"math"
	"slices"
)

type scoredBlock struct {
	id    int
	score float32
}

type qsaScratch struct {
	q, k, v, attn, row, scores    []float32
	indexQ, raw, pooled, indexKey []float32
	ranking                       []scoredBlock
	selected, positions           []int
}

func newQSAScratch(c *qwen4exp.Config, capacity int) qsaScratch {
	maxCandidates, maxVisible := 0, 0
	for _, ratio := range c.AllRatios() {
		if ratio != 0 {
			maxCandidates = max(maxCandidates, capacity/int(ratio))
			fullBudget := min(int64(capacity), c.IndexerTopK)
			maxVisible = max(maxVisible, int(fullBudget+min(ratio-1, int64(capacity)-fullBudget)))
		}
	}
	if maxVisible == 0 {
		return qsaScratch{}
	}
	return qsaScratch{
		q: make([]float32, 2*c.QueryWidth()), k: make([]float32, c.KVWidth()),
		v: make([]float32, c.KVWidth()), attn: make([]float32, c.QueryWidth()),
		row: make([]float32, c.KVWidth()), scores: make([]float32, maxVisible),
		indexQ: make([]float32, c.IndexerWidth()), raw: make([]float32, c.IndexerHeadDim),
		pooled: make([]float32, c.IndexerHeadDim), indexKey: make([]float32, c.IndexerHeadDim),
		ranking:   make([]scoredBlock, maxCandidates),
		selected:  make([]int, 0, min(maxCandidates, int(c.IndexerTopK))),
		positions: make([]int, 0, maxVisible),
	}
}

func (s *State) updateIndexer(layer int, w *qwen4exp.QSA) error {
	c := s.config
	l := &s.layers[layer]
	idx := l.indexer
	ratio, dim := l.ratio, int(c.IndexerHeadDim)
	q := &s.work.qsa
	if idx.length != s.Pos%ratio {
		return fmt.Errorf("qwen4exp: indexer tail length %d disagrees with position %d", idx.length, s.Pos)
	}
	if err := cpu.MatVec(w.IndexerK, q.raw, s.work.in); err != nil {
		return err
	}
	if idx.length+1 < ratio {
		copy(idx.raw[idx.length*dim:], q.raw)
		idx.length++
		return nil
	}
	clear(q.pooled)
	for i := range idx.length {
		cpu.AddInPlace(q.pooled, idx.raw[i*dim:(i+1)*dim])
	}
	cpu.AddInPlace(q.pooled, q.raw)
	inv := 1 / float32(ratio)
	for i := range q.pooled {
		q.pooled[i] *= inv
	}
	cpu.RMSNormInPlace(q.pooled, w.IndexerKNorm, float32(c.RMSNormEps))
	block := s.Pos / ratio
	cpu.ApplyRoPE(q.pooled, 1, dim, dim, int(c.RoPEDim), block*ratio, c.RoPEFreqBase)
	packed, err := s.pool.indexRow(layer, s.table, block)
	if err != nil {
		return err
	}
	if err := s.pool.indexFormat.EncodeRow(packed, q.pooled); err != nil {
		return err
	}
	idx.length = 0
	return nil
}

func (s *State) selectQSA(layer int, w *qwen4exp.QSA) error {
	c, q := s.config, &s.work.qsa
	ratio := s.layers[layer].ratio
	visible := s.Pos + 1
	full := visible / ratio
	budget := int(c.IndexerTopK) / ratio
	dim := int(c.IndexerHeadDim)
	if err := cpu.MatVec(w.IndexerQ, q.indexQ, s.work.in); err != nil {
		return err
	}
	normHeads(q.indexQ, w.IndexerQNorm, int(c.IndexerHeadCount), dim, dim, float32(c.RMSNormEps))
	cpu.ApplyRoPE(q.indexQ, int(c.IndexerHeadCount), dim, dim, int(c.RoPEDim), s.Pos, c.RoPEFreqBase)
	q.selected = q.selected[:0]
	if full <= budget {
		for i := range full {
			q.selected = append(q.selected, i)
		}
	} else {
		for i := range full {
			packed, err := s.pool.indexRow(layer, s.table, i)
			if err != nil {
				return err
			}
			if err := s.pool.indexFormat.DecodeRow(q.indexKey, packed); err != nil {
				return err
			}
			var score float32
			for off := 0; off < len(q.indexQ); off += dim {
				score += max(0, cpu.Dot(q.indexQ[off:off+dim], q.indexKey))
			}
			q.ranking[i] = scoredBlock{id: i, score: score}
		}
		slices.SortFunc(q.ranking[:full], func(a, b scoredBlock) int {
			if order := cmp.Compare(b.score, a.score); order != 0 {
				return order
			}
			return cmp.Compare(a.id, b.id)
		})
		for _, entry := range q.ranking[:budget] {
			q.selected = append(q.selected, entry.id)
		}
		slices.Sort(q.selected)
	}
	q.positions = q.positions[:0]
	for _, block := range q.selected {
		for offset := range ratio {
			q.positions = append(q.positions, block*ratio+offset)
		}
	}
	for pos := full * ratio; pos < visible; pos++ {
		q.positions = append(q.positions, pos)
	}
	return nil
}

func normHeads(values, norm []float32, heads, stride, dim int, eps float32) {
	for h := range heads {
		start := h * stride
		cpu.RMSNormInPlace(values[start:start+dim], norm, eps)
	}
}

func (s *State) qsaStep(layer int, w *qwen4exp.QSA, trace Trace) error {
	if err := s.updateIndexer(layer, w); err != nil {
		return fmt.Errorf("update indexer: %w", err)
	}
	if err := s.selectQSA(layer, w); err != nil {
		return fmt.Errorf("select QSA blocks: %w", err)
	}
	c, q := s.config, &s.work.qsa
	if trace.QSA != nil {
		firstTail := len(q.selected) * s.layers[layer].ratio
		trace.QSA(s.Pos, layer, q.selected, q.positions[firstTail:])
	}
	if err := cpu.MatVec(w.Q, q.q, s.work.in); err != nil {
		return err
	}
	if err := cpu.MatVec(w.K, q.k, s.work.in); err != nil {
		return err
	}
	if err := cpu.MatVec(w.V, q.v, s.work.in); err != nil {
		return err
	}
	heads, kvHeads, dim := int(c.HeadCount), int(c.KVHeadCount), int(c.HeadDim)
	eps, rot := float32(c.RMSNormEps), int(c.RoPEDim)
	normHeads(q.q, w.QNorm, heads, 2*dim, dim, eps)
	normHeads(q.k, w.KNorm, kvHeads, dim, dim, eps)
	cpu.ApplyRoPE(q.q, heads, 2*dim, dim, rot, s.Pos, c.RoPEFreqBase)
	cpu.ApplyRoPE(q.k, kvHeads, dim, dim, rot, s.Pos, c.RoPEFreqBase)
	if err := s.pool.writeKV(layer, s.table, s.Pos, q.k, q.v); err != nil {
		return err
	}
	scale := float32(1 / math.Sqrt(float64(dim)))
	scores := q.scores[:len(q.positions)]
	for h := range heads {
		base := h / (heads / kvHeads) * dim
		query := q.q[h*2*dim : (h*2+1)*dim]
		for i, pos := range q.positions {
			if err := s.pool.readKV(layer, s.table, pos, q.row, true); err != nil {
				return err
			}
			scores[i] = cpu.Dot(query, q.row[base:base+dim]) * scale
		}
		cpu.SoftmaxInPlace(scores)
		out := q.attn[h*dim : (h+1)*dim]
		clear(out)
		for i, pos := range q.positions {
			if err := s.pool.readKV(layer, s.table, pos, q.row, false); err != nil {
				return err
			}
			for d := range out {
				out[d] += scores[i] * q.row[base+d]
			}
		}
		gate := q.q[(h*2+1)*dim : (h*2+2)*dim]
		for d := range out {
			out[d] *= cpu.Sigmoid(gate[d])
		}
	}
	return cpu.MatVec(w.O, s.work.out, q.attn)
}
