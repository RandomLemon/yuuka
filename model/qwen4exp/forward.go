package qwen4exp

import (
	"fmt"
	"github.com/yuuka-ai/yuuka/backend/cpu"
)

// Trace observes the per-layer residual streams and sparse attention choices.
// Callback slices are read-only and valid only for the duration of the call.
type Trace struct {
	Layer func(pos, layer int, residual []float32)
	QSA   func(pos, layer int, selectedBlocks, tailPositions []int)
}

// Forward consumes tokens and returns the last logits, owned by the state.
func (m *Model) Forward(tokens []int32, st *State) ([]float32, error) {
	return m.Prefill(tokens, st, true)
}

// ForwardTrace is Forward with optional callbacks for CPU reference checks.
func (m *Model) ForwardTrace(tokens []int32, st *State, trace Trace) ([]float32, error) {
	return m.prefill(tokens, st, true, trace)
}

// Step consumes one token and returns logits valid until the next forward call.
func (m *Model) Step(token int32, st *State) ([]float32, error) {
	return m.Forward([]int32{token}, st)
}

// Prefill consumes tokens and optionally returns logits from the final token.
func (m *Model) Prefill(tokens []int32, st *State, wantLogits bool) ([]float32, error) {
	return m.prefill(tokens, st, wantLogits, Trace{})
}

func (m *Model) prefill(tokens []int32, st *State, wantLogits bool, trace Trace) ([]float32, error) {
	if err := m.validateInput(tokens, st); err != nil {
		return nil, err
	}
	for i, token := range tokens {
		if err := m.forwardOne(token, st, wantLogits && i == len(tokens)-1, trace); err != nil {
			return nil, err
		}
	}
	if wantLogits {
		return st.work.logits, nil
	}
	return nil, nil
}

// PrefillLogits returns independent logits for each token for speculative
// verification. The caller owns the returned slices.
func (m *Model) PrefillLogits(tokens []int32, st *State) ([][]float32, error) {
	if err := m.validateInput(tokens, st); err != nil {
		return nil, err
	}
	result := make([][]float32, len(tokens))
	for i, token := range tokens {
		if err := m.forwardOne(token, st, true, Trace{}); err != nil {
			return nil, err
		}
		result[i] = append([]float32(nil), st.work.logits...)
	}
	return result, nil
}

func (m *Model) validateInput(tokens []int32, st *State) error {
	if st == nil || st.config != m.Config {
		return fmt.Errorf("qwen4exp: incompatible model state")
	}
	if len(tokens) == 0 || st.Pos < 0 || len(tokens) > st.Capacity-st.Pos {
		return fmt.Errorf("qwen4exp: %d tokens exceed the remaining context or are empty", len(tokens))
	}
	for _, token := range tokens {
		if token < 0 || int64(token) >= m.Config.VocabSize {
			return fmt.Errorf("qwen4exp: token ID %d is out of range", token)
		}
	}
	for i, layer := range st.layers {
		if int64(i) >= m.Config.BlockCount {
			break // the MTP draft layer tracks mtpPos, not Pos
		}
		if layer.indexer != nil && layer.indexer.length != st.Pos%layer.ratio {
			return fmt.Errorf("qwen4exp: layer %d indexer tail disagrees with position %d", i, st.Pos)
		}
	}
	return nil
}

func (m *Model) forwardOne(token int32, st *State, wantLogits bool, trace Trace) error {
	c, s := m.Config, &st.work
	width := int(c.HiddenSize)
	stride, err := m.Embedding.DType.RowBytes(m.Embedding.Cols)
	if err != nil {
		return err
	}
	if err := lookupRow(s.residual[:width], m.Embedding, uint64(token), stride); err != nil {
		return fmt.Errorf("token embedding: %w", err)
	}
	for off := width; off < len(s.residual); off += width {
		copy(s.residual[off:off+width], s.residual[:width])
	}
	for i := range m.Layers {
		if err := m.forwardLayer(i, token, st, trace); err != nil {
			return fmt.Errorf("qwen4exp: layer %d at position %d: %w", i, st.Pos, err)
		}
		if trace.Layer != nil {
			trace.Layer(st.Pos, i, s.residual)
		}
	}
	if wantLogits {
		if err := hcMix(s, c, m.OutputHC, false); err != nil {
			return fmt.Errorf("output HC: %w", err)
		}
		if err := cpu.MatVec(m.Output, s.logits, s.in); err != nil {
			return fmt.Errorf("output projection: %w", err)
		}
	}
	st.Pos++
	return nil
}

func (m *Model) forwardLayer(i int, token int32, st *State, trace Trace) error {
	return m.forwardBlock(&m.Layers[i], i, token, st, trace)
}

// forwardBlock runs one decoder block on the current residual. The trunk layers
// call it through forwardLayer; the MTP draft head calls it with its own block
// and the extra layer index.
func (m *Model) forwardBlock(layer *Layer, i int, token int32, st *State, trace Trace) error {
	c, s := m.Config, &st.work
	history := &st.layers[i]
	if layer.PLE != nil {
		if err := m.applyPLE(layer.PLE, history.ple, s, token); err != nil {
			return fmt.Errorf("PLE: %w", err)
		}
	}
	if err := hcMix(s, c, layer.AttnHC, true); err != nil {
		return err
	}
	if rec := layer.Recurrent; rec != nil {
		w := toCPUGDNWeights(rec)
		if err := cpu.GDNStep(s.out, s.in, w, history.rec, &s.gdn, c.gdnConfig()); err != nil {
			return err
		}
	} else if err := st.qsaStep(i, layer.QSA, trace); err != nil {
		return fmt.Errorf("QSA: %w", err)
	}
	hcCombine(s)
	if err := hcMix(s, c, layer.FFNHC, true); err != nil {
		return err
	}
	if err := cpu.MoEStep(s.out, s.in, toCPUMoEWeights(&layer.MoE), &s.moe, c.moeConfig()); err != nil {
		return err
	}
	hcCombine(s)
	return nil
}

// MTPForward advances the MTP draft block by one position. hNextn is the
// target residual before the head mixer that pairs with token, token is the
// token whose successor the draft predicts, and the block runs at the state's
// current draft position. It returns the draft logits and the new draft hidden
// state; both are valid only until the next call.
func (m *Model) MTPForward(st *State, token int32, hNextn []float32, wantLogits bool) ([]float32, []float32, error) {
	if m.MTP == nil {
		return nil, nil, fmt.Errorf("qwen4exp: model has no MTP draft block")
	}
	if st == nil || st.config != m.Config {
		return nil, nil, fmt.Errorf("qwen4exp: incompatible model state")
	}
	c, s := m.Config, &st.work
	if len(hNextn) != int(c.hcWidth) {
		return nil, nil, fmt.Errorf("qwen4exp: MTP hidden state has %d values, want %d", len(hNextn), c.hcWidth)
	}
	if token < 0 || int64(token) >= c.VocabSize {
		return nil, nil, fmt.Errorf("qwen4exp: MTP token ID %d is out of range", token)
	}
	if st.mtpPos >= st.Capacity {
		return nil, nil, fmt.Errorf("qwen4exp: MTP position %d exceeds context %d", st.mtpPos, st.Capacity)
	}
	stride, err := m.Embedding.DType.RowBytes(m.Embedding.Cols)
	if err != nil {
		return nil, nil, err
	}
	if err := lookupRow(s.in, m.Embedding, uint64(token), stride); err != nil {
		return nil, nil, fmt.Errorf("MTP token embedding: %w", err)
	}
	groupedNorm(s.normalized, hNextn, m.MTP.HNorm, int(c.HiddenSize), float32(c.RMSNormEps))
	cpu.RMSNorm(s.out, s.in, m.MTP.ENorm, float32(c.RMSNormEps))
	hidden := int(c.HiddenSize)
	for k := 0; k < int(c.HCCount); k++ {
		off := k * hidden
		copy(s.mtpConcat[:hidden], s.out)
		copy(s.mtpConcat[hidden:], s.normalized[off:off+hidden])
		if err := cpu.MatVec(m.MTP.EHProj, s.residual[off:off+hidden], s.mtpConcat); err != nil {
			return nil, nil, fmt.Errorf("MTP eh_proj: %w", err)
		}
	}
	saved := st.Pos
	st.Pos = st.mtpPos
	err = m.forwardBlock(&m.MTP.Block, int(c.BlockCount), token, st, Trace{})
	st.Pos = saved
	if err != nil {
		return nil, nil, fmt.Errorf("MTP block at position %d: %w", st.mtpPos, err)
	}
	st.mtpPos++
	copy(st.mtpNextn, s.residual)
	if !wantLogits {
		return nil, st.mtpNextn, nil
	}
	if err := hcMix(s, c, m.MTP.HeadHC, false); err != nil {
		return nil, nil, fmt.Errorf("MTP head HC: %w", err)
	}
	if err := cpu.MatVec(m.Output, s.logits, s.in); err != nil {
		return nil, nil, fmt.Errorf("MTP output projection: %w", err)
	}
	return s.logits, st.mtpNextn, nil
}

// toCPUGDNWeights and toCPUMoEWeights convert model weight structs by field
// name so source field order carries no contract.
func toCPUGDNWeights(rec *Recurrent) cpu.GDNWeights {
	return cpu.GDNWeights{
		QKV: rec.QKV, Gate: rec.Gate, Out: rec.Out,
		Alpha: rec.Alpha, Beta: rec.Beta,
		Conv: rec.Conv, DT: rec.DT, A: rec.A, Norm: rec.Norm,
	}
}

func toCPUMoEWeights(moe *MoE) cpu.MoEWeights {
	return cpu.MoEWeights{
		Router: moe.Router, SharedGate: moe.SharedGate, SharedGateMat: moe.SharedGateMat,
		SharedUp: moe.SharedUp, SharedDown: moe.SharedDown,
		GateExps: moe.GateExps, UpExps: moe.UpExps, DownExps: moe.DownExps,
	}
}
