package ref

import (
	"fmt"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	qwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor/quant"
	"math"
)

// Forward processes tokens and returns the logits for the last token. The
// returned slice is owned by st and is valid until the next forward call.
func Forward(m *qwen35.Model, tokens []int32, st *State) ([]float32, error) {
	return ForwardTrace(m, tokens, st, nil)
}

// ForwardTrace is Forward with an optional per-layer hidden-state callback. The
// callback must copy x if it needs the values after the call returns.
func ForwardTrace(m *qwen35.Model, tokens []int32, st *State, trace func(layer int, x []float32)) ([]float32, error) {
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
		if err := forwardOne(m, token, st, i == len(tokens)-1, trace); err != nil {
			return nil, err
		}
	}
	return st.scratch.logits, nil
}

// Step processes one token and returns its logits.
func Step(m *qwen35.Model, token int32, st *State) ([]float32, error) {
	return Forward(m, []int32{token}, st)
}

// Prefill processes tokens and optionally computes logits for the final token.
// Chunked prefill uses wantLogits=false for every chunk that does not complete
// the prompt, which skips the LM head.
func Prefill(m *qwen35.Model, tokens []int32, st *State, wantLogits bool) ([]float32, error) {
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
		if err := forwardOne(m, token, st, wantLogits && i == len(tokens)-1, nil); err != nil {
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
func PrefillLogits(m *qwen35.Model, tokens []int32, st *State) ([][]float32, error) {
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
		if err := forwardOne(m, token, st, true, nil); err != nil {
			return nil, err
		}
		out[i] = append([]float32(nil), st.scratch.logits...)
	}
	return out, nil
}

func forwardOne(m *qwen35.Model, token int32, st *State, wantLogits bool, trace func(int, []float32)) error {
	if st.Pos >= st.Capacity {
		return fmt.Errorf("context capacity %d exhausted", st.Capacity)
	}
	rowBytes := int64(m.EmbeddingRowBytes())
	start := int64(token) * rowBytes
	end := start + rowBytes
	data := m.Embedding.Data
	if start < 0 || end > int64(len(data)) {
		return fmt.Errorf("embedding row for token %d is out of range", token)
	}
	if err := quant.DequantizeRow(st.scratch.x, m.Embedding.DType, data[start:end]); err != nil {
		return fmt.Errorf("embedding token %d: %w", token, err)
	}

	for i := range m.Layers {
		layer := &m.Layers[i]
		if layer.Full != nil {
			if err := forwardFullAttention(m, i, layer, st); err != nil {
				return err
			}
		} else {
			if err := forwardRecurrent(m, i, layer, st); err != nil {
				return err
			}
		}
		if trace != nil {
			trace(i, st.scratch.x)
		}
	}

	cpu.RMSNorm(st.scratch.norm, st.scratch.x, m.OutputNorm, m.Config.RMSNormEps)
	if wantLogits {
		if err := cpu.MatVec(m.Output, st.scratch.logits, st.scratch.norm); err != nil {
			return fmt.Errorf("lm head: %w", err)
		}
	}
	st.Pos++
	return nil
}

func forwardFullAttention(m *qwen35.Model, index int, layer *qwen35.Layer, st *State) error {
	cfg := m.Config
	s := &st.scratch
	attn := layer.Full
	cpu.RMSNorm(s.norm, s.x, layer.AttnNorm, cfg.RMSNormEps)
	if err := cpu.MatVec(attn.Q, s.q, s.norm); err != nil {
		return fmt.Errorf("attn_q: %w", err)
	}
	if err := cpu.MatVec(attn.K, s.k, s.norm); err != nil {
		return fmt.Errorf("attn_k: %w", err)
	}
	if err := cpu.MatVec(attn.V, s.v, s.norm); err != nil {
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
	if err := cpu.MatVec(attn.O, s.tmp, s.attn); err != nil {
		return fmt.Errorf("attn_output: %w", err)
	}
	cpu.AddInPlace(s.x, s.tmp)
	return forwardFFN(m, layer, st)
}

// toCPUGDNWeights converts recurrent weights by field name. Field order in
// Recurrent and cpu.GDNWeights is free; a missing or retyped field fails to
// compile here.
func toCPUGDNWeights(rec *qwen35.Recurrent) cpu.GDNWeights {
	return cpu.GDNWeights{
		QKV: rec.QKV, Gate: rec.Gate, Out: rec.Out,
		Beta: rec.Beta, Alpha: rec.Alpha,
		Conv: rec.Conv, DT: rec.DT, A: rec.A, Norm: rec.Norm,
	}
}

// toCPUMoEWeights converts MoE weights by field name without any struct
// field-order dependency.
func toCPUMoEWeights(moe *qwen35.MoEFFN) cpu.MoEWeights {
	return cpu.MoEWeights{
		Router: moe.Router, SharedGate: moe.SharedGate, SharedGateMat: moe.SharedGateMat,
		SharedUp: moe.SharedUp, SharedDown: moe.SharedDown,
		GateExps: moe.GateExps, UpExps: moe.UpExps, DownExps: moe.DownExps,
	}
}

func forwardRecurrent(m *qwen35.Model, index int, layer *qwen35.Layer, st *State) error {
	cfg := m.Config
	s := &st.scratch
	rec := layer.Rec
	cpu.RMSNorm(s.norm, s.x, layer.AttnNorm, cfg.RMSNormEps)
	if err := cpu.GDNStep(s.tmp, s.norm, toCPUGDNWeights(rec), st.rec[index], &s.recurrent, cpuGDN(cfg)); err != nil {
		return err
	}
	cpu.AddInPlace(s.x, s.tmp)
	return forwardFFN(m, layer, st)
}

func forwardFFN(m *qwen35.Model, layer *qwen35.Layer, st *State) error {
	if m.Config.IsMoE() {
		return forwardMoEFFN(m, layer, st)
	}
	s := &st.scratch
	cpu.RMSNorm(s.norm, s.x, layer.PostNorm, m.Config.RMSNormEps)
	if err := cpu.MatVec(layer.FFN.Gate, s.ffnGate, s.norm); err != nil {
		return fmt.Errorf("ffn_gate: %w", err)
	}
	if err := cpu.MatVec(layer.FFN.Up, s.ffnUp, s.norm); err != nil {
		return fmt.Errorf("ffn_up: %w", err)
	}
	for i := range s.ffnGate {
		s.ffnGate[i] = cpu.SiLU(s.ffnGate[i]) * s.ffnUp[i]
	}
	if err := cpu.MatVec(layer.FFN.Down, s.tmp, s.ffnGate); err != nil {
		return fmt.Errorf("ffn_down: %w", err)
	}
	cpu.AddInPlace(s.x, s.tmp)
	return nil
}

// forwardMoEFFN routes one token through the top-k experts and adds the
// sigmoid-gated shared expert. Expert selection is deterministic: equal router
// logits choose the lower expert index.
func forwardMoEFFN(m *qwen35.Model, layer *qwen35.Layer, st *State) error {
	cfg := m.Config
	s := &st.scratch
	moe := layer.MoE
	if moe == nil {
		return fmt.Errorf("qwen35: MoE layer has no expert tensors")
	}
	cpu.RMSNorm(s.norm, s.x, layer.PostNorm, cfg.RMSNormEps)
	if err := cpu.MoEStep(s.tmp, s.norm, toCPUMoEWeights(moe), &s.moe, cpuMoE(cfg)); err != nil {
		return err
	}
	cpu.AddInPlace(s.x, s.tmp)
	return nil
}
