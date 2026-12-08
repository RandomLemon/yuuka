package qwen35

import (
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Forward processes tokens and returns the logits for the last token. The
// returned slice is owned by st and is valid until the next forward call.
func (m *Model) Forward(tokens []int32, st *State) ([]float32, error) {
	return m.ForwardTrace(tokens, st, nil)
}

// ForwardTrace is Forward with an optional per-layer hidden-state callback. The
// callback must copy x if it needs the values after the call returns.
func (m *Model) ForwardTrace(tokens []int32, st *State, trace func(layer int, x []float32)) ([]float32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("empty token sequence")
	}
	if st == nil {
		return nil, fmt.Errorf("nil state")
	}
	if st.Pos+len(tokens) > st.Capacity {
		return nil, fmt.Errorf("token sequence of %d exceeds remaining context %d",
			len(tokens), st.Capacity-st.Pos)
	}
	for i, token := range tokens {
		if token < 0 || int(token) >= m.Config.VocabSize {
			return nil, fmt.Errorf("token id %d is out of range", token)
		}
		if err := m.forwardOne(token, st, i == len(tokens)-1, trace); err != nil {
			return nil, err
		}
	}
	return st.scratch.logits, nil
}

// Step processes one token and returns its logits.
func (m *Model) Step(token int32, st *State) ([]float32, error) {
	return m.Forward([]int32{token}, st)
}

// Prefill processes tokens and optionally computes logits for the final token.
// Chunked prefill uses wantLogits=false for every chunk that does not complete
// the prompt, which skips the LM head.
func (m *Model) Prefill(tokens []int32, st *State, wantLogits bool) ([]float32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("empty token sequence")
	}
	if st == nil {
		return nil, fmt.Errorf("nil state")
	}
	if st.Pos+len(tokens) > st.Capacity {
		return nil, fmt.Errorf("token sequence of %d exceeds remaining context %d",
			len(tokens), st.Capacity-st.Pos)
	}
	for i, token := range tokens {
		if token < 0 || int(token) >= m.Config.VocabSize {
			return nil, fmt.Errorf("token id %d is out of range", token)
		}
		if err := m.forwardOne(token, st, wantLogits && i == len(tokens)-1, nil); err != nil {
			return nil, err
		}
	}
	if wantLogits {
		return st.scratch.logits, nil
	}
	return nil, nil
}

// PrefillLogits processes tokens and returns logits for every position. The
// returned slices are independent copies owned by the caller. It is used by
// speculative verification, which needs the target distribution after each
// candidate token.
func (m *Model) PrefillLogits(tokens []int32, st *State) ([][]float32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("empty token sequence")
	}
	if st == nil {
		return nil, fmt.Errorf("nil state")
	}
	if st.Pos+len(tokens) > st.Capacity {
		return nil, fmt.Errorf("token sequence of %d exceeds remaining context %d",
			len(tokens), st.Capacity-st.Pos)
	}
	out := make([][]float32, len(tokens))
	for i, token := range tokens {
		if token < 0 || int(token) >= m.Config.VocabSize {
			return nil, fmt.Errorf("token id %d is out of range", token)
		}
		if err := m.forwardOne(token, st, true, nil); err != nil {
			return nil, err
		}
		out[i] = append([]float32(nil), st.scratch.logits...)
	}
	return out, nil
}

// MatVecOutput computes the LM-head logits for a normalized hidden vector.
func (m *Model) MatVecOutput(dst, hidden []float32) error {
	if len(hidden) != m.Config.HiddenSize {
		return fmt.Errorf("hidden vector length %d, want %d", len(hidden), m.Config.HiddenSize)
	}
	if len(dst) != m.Config.VocabSize {
		return fmt.Errorf("logit vector length %d, want %d", len(dst), m.Config.VocabSize)
	}
	return m.Output.MatVec(dst, hidden)
}

// LastHidden returns the normalized hidden state produced by the last forward
// call. The slice is owned by st and is valid until the next forward call.
func (m *Model) LastHidden(st *State) []float32 { return st.scratch.norm }

func (m *Model) forwardOne(token int32, st *State, wantLogits bool, trace func(int, []float32)) error {
	if st.Pos >= st.Capacity {
		return fmt.Errorf("context capacity %d exhausted", st.Capacity)
	}
	rowBytes := int64(m.embeddingRowB)
	start := int64(token) * rowBytes
	end := start + rowBytes
	data := m.Embedding.Data
	if start < 0 || end > int64(len(data)) {
		return fmt.Errorf("embedding row for token %d is out of range", token)
	}
	if err := tensor.DequantizeRow(st.scratch.x, m.Embedding.DType, data[start:end]); err != nil {
		return fmt.Errorf("embedding token %d: %w", token, err)
	}

	for i := range m.Layers {
		layer := &m.Layers[i]
		if layer.Full != nil {
			if err := m.forwardFullAttention(i, layer, st); err != nil {
				return err
			}
		} else {
			if err := m.forwardRecurrent(i, layer, st); err != nil {
				return err
			}
		}
		if trace != nil {
			trace(i, st.scratch.x)
		}
	}

	cpu.RMSNorm(st.scratch.norm, st.scratch.x, m.OutputNorm, m.Config.RMSNormEps)
	if wantLogits {
		if err := m.Output.MatVec(st.scratch.logits, st.scratch.norm); err != nil {
			return fmt.Errorf("lm head: %w", err)
		}
	}
	st.Pos++
	return nil
}

func (m *Model) forwardFullAttention(index int, layer *Layer, st *State) error {
	cfg := m.Config
	s := &st.scratch
	attn := layer.Full
	cpu.RMSNorm(s.norm, s.x, layer.AttnNorm, cfg.RMSNormEps)
	if err := attn.Q.MatVec(s.q, s.norm); err != nil {
		return fmt.Errorf("attn_q: %w", err)
	}
	if err := attn.K.MatVec(s.k, s.norm); err != nil {
		return fmt.Errorf("attn_k: %w", err)
	}
	if err := attn.V.MatVec(s.v, s.norm); err != nil {
		return fmt.Errorf("attn_v: %w", err)
	}

	headDim := cfg.HeadDim
	for h := 0; h < cfg.HeadCount; h++ {
		q := s.q[h*2*headDim : h*2*headDim+headDim]
		cpu.RMSNormInPlace(q, attn.QNorm, cfg.RMSNormEps)
	}
	for h := 0; h < cfg.KVHeadCount; h++ {
		k := s.k[h*headDim : (h+1)*headDim]
		cpu.RMSNormInPlace(k, attn.KNorm, cfg.RMSNormEps)
	}
	cpu.ApplyRoPE(s.q, cfg.HeadCount, 2*headDim, headDim, cfg.RoPEDim, st.Pos, cfg.RoPEFreqBase)
	cpu.ApplyRoPE(s.k, cfg.KVHeadCount, headDim, headDim, cfg.RoPEDim, st.Pos, cfg.RoPEFreqBase)

	if err := st.pool.WriteRow(index, st.table, st.Pos, s.k, s.v); err != nil {
		return err
	}

	group := cfg.KVHeadsPerGroup()
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	length := st.Pos + 1
	for h := 0; h < cfg.HeadCount; h++ {
		kvh := h / group
		q := s.q[h*2*headDim : h*2*headDim+headDim]
		scores := s.scores[:length]
		for p := 0; p < length; p++ {
			if err := st.pool.ReadK(index, st.table, p, s.kvRow); err != nil {
				return err
			}
			base := kvh * headDim
			scores[p] = cpu.Dot(q, s.kvRow[base:base+headDim]) * scale
		}
		cpu.SoftmaxInPlace(scores)
		out := s.attn[h*headDim : (h+1)*headDim]
		clear(out)
		for p := 0; p < length; p++ {
			weight := scores[p]
			if err := st.pool.ReadV(index, st.table, p, s.kvRow); err != nil {
				return err
			}
			base := kvh * headDim
			v := s.kvRow[base : base+headDim]
			for d := range out {
				out[d] += weight * v[d]
			}
		}
		gate := s.q[h*2*headDim+headDim : h*2*headDim+2*headDim]
		for d := range out {
			out[d] *= cpu.Sigmoid(gate[d])
		}
	}
	if err := attn.O.MatVec(s.tmp, s.attn); err != nil {
		return fmt.Errorf("attn_output: %w", err)
	}
	cpu.AddInPlace(s.x, s.tmp)
	return m.forwardFFN(layer, st)
}

// forwardRecurrent and forwardMoEFFN convert the model weight structs to their
// backend/cpu forms, which requires identical field names, types, and order.
// Keep the assertions beside the conversions so a layout change fails in this
// file instead of at a distant call site.
var (
	_ = cpu.GDNWeights(Recurrent{})
	_ = cpu.MoEWeights(MoEFFN{})
)

func (m *Model) forwardRecurrent(index int, layer *Layer, st *State) error {
	cfg := m.Config
	s := &st.scratch
	rec := layer.Rec
	cpu.RMSNorm(s.norm, s.x, layer.AttnNorm, cfg.RMSNormEps)
	if err := cpu.GDNStep(s.tmp, s.norm, cpu.GDNWeights(*rec), st.rec[index], &s.recurrent, cfg.cpuGDN()); err != nil {
		return err
	}
	cpu.AddInPlace(s.x, s.tmp)
	return m.forwardFFN(layer, st)
}

func (m *Model) forwardFFN(layer *Layer, st *State) error {
	if m.Config.IsMoE() {
		return m.forwardMoEFFN(layer, st)
	}
	s := &st.scratch
	cpu.RMSNorm(s.norm, s.x, layer.PostNorm, m.Config.RMSNormEps)
	if err := layer.FFN.Gate.MatVec(s.ffnGate, s.norm); err != nil {
		return fmt.Errorf("ffn_gate: %w", err)
	}
	if err := layer.FFN.Up.MatVec(s.ffnUp, s.norm); err != nil {
		return fmt.Errorf("ffn_up: %w", err)
	}
	for i := range s.ffnGate {
		s.ffnGate[i] = cpu.SiLU(s.ffnGate[i]) * s.ffnUp[i]
	}
	if err := layer.FFN.Down.MatVec(s.tmp, s.ffnGate); err != nil {
		return fmt.Errorf("ffn_down: %w", err)
	}
	cpu.AddInPlace(s.x, s.tmp)
	return nil
}

// forwardMoEFFN routes one token through the top-k experts and adds the
// sigmoid-gated shared expert. Expert selection is deterministic: equal router
// logits choose the lower expert index.
func (m *Model) forwardMoEFFN(layer *Layer, st *State) error {
	cfg := m.Config
	s := &st.scratch
	moe := layer.MoE
	if moe == nil {
		return fmt.Errorf("qwen35: MoE layer has no expert tensors")
	}
	cpu.RMSNorm(s.norm, s.x, layer.PostNorm, cfg.RMSNormEps)
	if err := cpu.MoEStep(s.tmp, s.norm, cpu.MoEWeights(*moe), &s.moe, cfg.cpuMoE()); err != nil {
		return err
	}
	cpu.AddInPlace(s.x, s.tmp)
	return nil
}
