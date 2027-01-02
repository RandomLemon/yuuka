//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"errors"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

func (m *Qwen4Model) addDecodeMatvec(p *hip.Plan, name string, x, out *hip.Buffer, nIn, nOut int64) error {
	return m.addDecodeMatvecAt(p, name, x, 0, out, 0, nIn, nOut)
}

// qwen4ExactDecodeFloor pins the final decode step of the exact prefill route
// to the pre-route 512-output floor so its last-row logits stay bitwise
// reproducible. The fast and default routes take the measured per-dtype floor.
const qwen4ExactDecodeFloor int64 = 512

func (m *Qwen4Model) addDecodeMatvecAt(p *hip.Plan, name string, x *hip.Buffer, xOff uint64, out *hip.Buffer, outOff uint64, nIn, nOut int64) error {
	w, ok := m.weights[name]
	if !ok {
		return fmt.Errorf("gpu: missing qwen4exp device weight %q", name)
	}
	var err error
	// The exact prefill route ends with a decode step for the last row, so its
	// final logits need the pre-change 512-output floor to stay bitwise
	// reproducible. The fast/default route takes the lower non-F32 floor.
	var minOutputs int64
	if !m.opts.PrefillFastNumerics {
		minOutputs = qwen4ExactDecodeFloor
	}
	if !m.opts.ForceDecodeGemv && route.SelectDecodeGemvPathWithFloor(w.dtype, nIn, nOut, false, minOutputs) == route.DecodeGemvStreaming {
		err = p.AddLMHeadAt(w.buf, 0, x, xOff, out, outOff, nIn, nOut, 1, w.dtype)
	} else {
		err = p.AddGemvAt(w.buf, 0, x, xOff, out, outOff, nIn, nOut, w.dtype)
	}
	if err != nil {
		return fmt.Errorf("gpu: qwen4exp matvec %q: %w", name, err)
	}
	return nil
}

func (m *Qwen4Model) buildDecodePlan(bc *qwen4PlanBuildContext, s *Qwen4Session, trace bool) (_ *hip.Plan, err error) {
	p, err := m.device.NewPlan()
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.Close())
		}
	}()
	a, c, hidden := &m.act, m.config, m.config.HiddenSize
	emb := m.weights[tensorname.TokenEmbedding]
	rowBytes, err := emb.dtype.RowBytes(hidden)
	if err != nil {
		return nil, err
	}
	if err := errors.Join(
		p.AddEmbedding(emb.buf, a.subIn, hidden, int64(rowBytes), emb.dtype),
		p.AddHCReplicateAt(a.subIn, a.residual, 0, 0, hidden, c.HCCount, 1),
	); err != nil {
		return nil, fmt.Errorf("gpu: qwen4exp embedding: %w", err)
	}
	for i, ratio := range c.CompressRatios {
		prefix := tensorname.LayerPrefix(i)
		if s.pleConv[i] != nil {
			if err := m.addQwen4PLE(bc, p, s.pleConv[i], a, prefix, 1); err != nil {
				return nil, fmt.Errorf("gpu: %sPLE: %w", prefix, err)
			}
		}
		if err := m.addQwen4HCMix(bc, p, a, prefix+tensorname.HCAttnPrefix, 1, 0, true, false); err != nil {
			return nil, err
		}
		if ratio == 0 {
			err = m.addQwen4GDN(p, s, i, prefix)
		} else {
			err = m.addQwen4QSA(p, s, i, prefix, ratio)
		}
		if err != nil {
			return nil, fmt.Errorf("gpu: %ssequence mixer: %w", prefix, err)
		}
		if err := p.AddHCWriteCombineAt(a.residual, a.subOut, a.hcInject, 0, 0, 0, hidden, c.HCCount, 1); err != nil {
			return nil, fmt.Errorf("gpu: %sattention HC write: %w", prefix, err)
		}
		if err := m.addQwen4HCMix(bc, p, a, prefix+tensorname.HCFFNPrefix, 1, 0, true, false); err != nil {
			return nil, err
		}
		if err := m.addQwen4MoE(p, a, prefix); err != nil {
			return nil, fmt.Errorf("gpu: %sMoE: %w", prefix, err)
		}
		if err := p.AddHCWriteCombineAt(a.residual, a.subOut, a.hcInject, 0, 0, 0, hidden, c.HCCount, 1); err != nil {
			return nil, fmt.Errorf("gpu: %sFFN HC write: %w", prefix, err)
		}
		if trace {
			if err := p.AddCopy(s.traceBufs[i], a.residual, m.width.hc); err != nil {
				return nil, fmt.Errorf("gpu: %strace: %w", prefix, err)
			}
		}
	}
	if m.config.MTPCompressRatio != 0 {
		// The MTP draft head consumes the trunk residual before the head mixer.
		if err := p.AddCopy(a.hNextn, a.residual, m.width.hc); err != nil {
			return nil, fmt.Errorf("gpu: qwen4exp h_nextn copy: %w", err)
		}
	}
	p.MarkTail()
	if err := m.addQwen4HCMix(bc, p, a, tensorname.OutputHCPrefix, 1, 0, false, false); err != nil {
		return nil, err
	}
	if err := m.addDecodeMatvec(p, m.outputName, a.subIn, a.logits, hidden, c.VocabSize); err != nil {
		return nil, err
	}
	return p, nil
}

func (m *Qwen4Model) addQwen4HCMix(bc *qwen4PlanBuildContext, p *hip.Plan, a *qwen4Activations, prefix string, rows int64, residualOff uint64, inject bool, fuseInject bool) error {
	c, width := m.config, m.width.hc
	if m.usePrefillHCFusionQ8(prefix, rows) {
		return m.addQwen4HCMixQ8(bc, p, a, prefix, rows, residualOff, inject)
	}
	injectWeight := m.weights[prefix+tensorname.InjectWeight]
	fuseInject = fuseInject && inject &&
		(injectWeight.dtype == tensor.BF16 || injectWeight.dtype == tensor.Q8_0)
	injectQ8 := fuseInject && injectWeight.dtype == tensor.Q8_0
	if fuseInject {
		if err := p.AddHCNormBF16At(a.residual, m.weights[prefix+tensorname.NormWeight].buf, a.hcNorm, nil,
			injectWeight.buf, a.hcInject, [6]uint64{residualOff}, c.HiddenSize, c.HCCount, rows,
			float32(c.RMSNormEps), injectQ8); err != nil {
			return fmt.Errorf("gpu: %snorm: %w", prefix, err)
		}
	} else if err := p.AddHCNormAt(a.residual, m.weights[prefix+tensorname.NormWeight].buf, a.hcNorm,
		residualOff, 0, 0, c.HiddenSize, c.HCCount, rows, float32(c.RMSNormEps)); err != nil {
		return fmt.Errorf("gpu: %snorm: %w", prefix, err)
	}
	projections := []qwen4Projection{{name: prefix + tensorname.DownWeight, out: a.hcLowRank, width: c.HCLowRank}}
	if inject && !fuseInject {
		projections = append([]qwen4Projection{{name: prefix + tensorname.InjectWeight, out: a.hcInject, width: c.HCCount}}, projections...)
	}
	return errors.Join(
		m.addQwen4Projections(bc, p, a.hcNorm, 0, width, rows, false, projections...),
		p.AddHCScaleSiLUAt(a.hcLowRank, 0, rows*c.HCLowRank, 1/float32(c.HCCount)),
		m.addQwen4Projections(bc, p, a.hcLowRank, 0, c.HCLowRank, rows, false, qwen4Projection{name: prefix + tensorname.UpWeight, out: a.hcGate, width: width}),
		p.AddHCReadMixAt(a.hcNorm, a.hcGate, a.subIn, 0, 0, 0, c.HiddenSize, c.HCCount, rows),
	)
}

func (m *Qwen4Model) addQwen4PLE(bc *qwen4PlanBuildContext, p *hip.Plan, history *hip.Buffer, a *qwen4Activations, prefix string, rows int64) error {
	c := m.config
	w := func(name string) *hip.Buffer { return m.weights[prefix+name].buf }
	eps := float32(c.RMSNormEps)
	conv := m.weights[prefix+tensorname.PLEConv1D]
	return errors.Join(
		p.AddOp(hip.PLEDequantSpec{
			Cols:  uint64(c.HiddenSize),
			Rows:  uint64(rows),
			Dtype: m.pleTable.DType,
			Slots: [2]hip.BufferSlot{{Buf: a.pleStaged}, {Buf: a.pleEmb}},
		}),
		m.addQwen4Projections(bc, p, a.pleEmb, 0, c.HiddenSize, rows, false,
			qwen4Projection{name: prefix + tensorname.PLEKey, out: a.pleKey, width: m.width.hc},
			qwen4Projection{name: prefix + tensorname.PLEValue, out: a.pleValue, width: c.HiddenSize}),
		p.AddHCNormAt(a.pleKey, w(tensorname.PLENormKey), a.pleKey, 0, 0, 0, c.HiddenSize, c.HCCount, rows, eps),
		p.AddHCNormAt(a.residual, w(tensorname.PLENormQuery), a.pleQuery, 0, 0, 0, c.HiddenSize, c.HCCount, rows, eps),
		p.AddOp(hip.PLEGateMulSpec{
			Hidden:  uint64(c.HiddenSize),
			Streams: uint64(c.HCCount),
			Rows:    uint64(rows),
			Slots: [4]hip.BufferSlot{
				{Buf: a.pleKey}, {Buf: a.pleQuery}, {Buf: a.pleValue}, {Buf: a.pleGated},
			},
		}),
		p.AddHCNormAt(a.pleGated, w(tensorname.PLENormConv), a.pleNormConv, 0, 0, 0, c.HiddenSize, c.HCCount, rows, eps),
		p.AddOp(hip.PLEConvAddSpec{
			Width:       uint64(m.width.hc),
			Rows:        uint64(rows),
			Kernel:      uint64(c.PLE.ConvKernel),
			Dilation:    uint64(c.PLE.NGramSize),
			WeightDtype: conv.dtype,
			Slots: [5]hip.BufferSlot{
				{Buf: a.residual}, {Buf: a.pleGated}, {Buf: a.pleNormConv}, {Buf: history}, {Buf: conv.buf},
			},
		}),
	)
}

// qwen4DecodePairEligible is the fast-route gate for the narrow beta/alpha
// decode pair. The tier-1 decode contract keeps the separate per-row matvecs;
// the pair is selected only when the fast route is enabled, the fusion is not
// disabled for A/B measurement, both weights share a HIP-supported dense dtype,
// and the shared K step is the 512-value stride of the paired streaming kernel.
func (m *Qwen4Model) qwen4DecodePairEligible(a, b weight, nIn int64) bool {
	return m.opts.PrefillFastNumerics && !m.opts.NoPairFusion &&
		!m.opts.ForceDecodeGemv && a.dtype == b.dtype &&
		nIn > 0 && nIn%512 == 0 &&
		route.DTypeTraits(a.dtype).HIPDense
}

func (m *Qwen4Model) addQwen4GDN(p *hip.Plan, s *Qwen4Session, layer int, prefix string) error {
	a, c := &m.act, m.config
	w := func(name string) *hip.Buffer { return m.weights[prefix+name].buf }
	betaW, alphaW := m.weights[prefix+tensorname.SSMBeta], m.weights[prefix+tensorname.SSMAlpha]
	decodePair := m.qwen4DecodePairEligible(betaW, alphaW, c.HiddenSize)
	if decodePair {
		if err := p.AddGemvPairAt(betaW.buf, 0, alphaW.buf, 0, a.subIn, 0,
			a.beta, 0, a.alpha, 0, c.HiddenSize, c.SSMTimeStepRank,
			c.SSMTimeStepRank, betaW.dtype, alphaW.dtype, hip.PairWriteBoth); err != nil {
			return fmt.Errorf("gpu: %s beta/alpha decode pair: %w", prefix, err)
		}
	}
	if err := errors.Join(
		m.addDecodeMatvec(p, prefix+tensorname.AttnQKV, a.subIn, a.qkv, c.HiddenSize, m.width.conv),
		m.addDecodeMatvec(p, prefix+tensorname.AttnGate, a.subIn, a.z, c.HiddenSize, c.SSMInnerSize),
		func() error {
			if decodePair {
				return nil
			}
			return errors.Join(
				m.addDecodeMatvec(p, prefix+tensorname.SSMBeta, a.subIn, a.beta, c.HiddenSize, c.SSMTimeStepRank),
				m.addDecodeMatvec(p, prefix+tensorname.SSMAlpha, a.subIn, a.alpha, c.HiddenSize, c.SSMTimeStepRank))
		}(),
	); err != nil {
		return err
	}
	keyBytes := uint64(m.width.key) * 4
	groups, heads, state := int(c.SSMGroupCount), int(c.SSMTimeStepRank), int(c.SSMStateSize)
	eps, scale := float32(c.RMSNormEps), float32(1/math.Sqrt(float64(state)))
	if state == 128 && m.width.conv%256 == 0 && (2*m.width.key)%256 == 0 && !m.opts.LegacyDeltaNet {
		if err := errors.Join(
			p.AddConvL2Norm(s.conv[layer], w(tensorname.SSMConv1D), a.qkv, a.conv,
				int(m.width.conv), int(c.SSMConvKernel), 2*int(m.width.key), int(m.width.key), state, eps, scale),
			p.AddRecurrentTokenWithGate(s.recState[layer], a.conv, 0, a.conv, keyBytes, a.conv, 2*keyBytes,
				a.alpha, a.beta, w(tensorname.SSMTimeStepBias), w(tensorname.SSMA), a.gdnNorm, w(tensorname.SSMNorm),
				a.z, groups, heads, state, eps, hip.GateSigmoid),
		); err != nil {
			return err
		}
	} else if err := errors.Join(
		p.AddConv1D(s.conv[layer], w(tensorname.SSMConv1D), a.qkv, a.conv, int(m.width.conv), int(c.SSMConvKernel)),
		p.AddL2NormAt(a.conv, 0, a.conv, 0, int64(groups), int64(state), eps, scale),
		p.AddL2NormAt(a.conv, keyBytes, a.conv, keyBytes, int64(groups), int64(state), eps, 1),
		p.AddGDNAt(s.recState[layer], a.conv, 0, a.conv, keyBytes, a.conv, 2*keyBytes,
			a.alpha, a.beta, w(tensorname.SSMTimeStepBias), w(tensorname.SSMA), a.gdn, groups, heads, state),
		p.AddGatedRMSNormWithGate(a.gdn, w(tensorname.SSMNorm), a.z, a.gdnNorm,
			int64(heads), int64(state), eps, hip.GateSigmoid),
	); err != nil {
		return err
	}
	return m.addDecodeMatvec(p, prefix+tensorname.SSMOut, a.gdnNorm, a.subOut, c.SSMInnerSize, c.HiddenSize)
}

func (m *Qwen4Model) addQwen4QSA(p *hip.Plan, s *Qwen4Session, layer int, prefix string, ratio int64) error {
	a, c, width := &m.act, m.config, m.width
	w := func(name string) *hip.Buffer { return m.weights[prefix+name].buf }
	heads, kvHeads, rot := int(c.HeadCount), int(c.KVHeadCount), int(c.RoPEDim)
	dim, idxDim, idxHeads := c.HeadDim, c.IndexerHeadDim, c.IndexerHeadCount
	eps, ropeBase := float32(c.RMSNormEps), float32(c.RoPEFreqBase)
	capacity := uint32(s.tableBlocks * m.blockSize)
	main := hip.QSAPaging{BlockSize: uint32(m.blockSize), Capacity: capacity, Ratio: ratio, DType: m.kvType}
	index := main
	index.DType = m.idxType
	budget := c.IndexerTopK / ratio
	return errors.Join(
		m.addDecodeMatvec(p, prefix+tensorname.AttnQ, a.subIn, a.q, c.HiddenSize, 2*width.query),
		m.addDecodeMatvec(p, prefix+tensorname.AttnK, a.subIn, a.k, c.HiddenSize, width.kv),
		m.addDecodeMatvec(p, prefix+tensorname.AttnV, a.subIn, a.v, c.HiddenSize, width.kv),
		p.AddRMSNormHeadsAt(a.q, 0, w(tensorname.AttnQNorm), a.q, 0, heads, dim, 2*dim, eps),
		p.AddRMSNormHeadsAt(a.k, 0, w(tensorname.AttnKNorm), a.k, 0, kvHeads, dim, dim, eps),
		p.AddRoPE(a.q, heads, int(2*dim), int(dim), rot, ropeBase),
		p.AddRoPE(a.k, kvHeads, int(dim), int(dim), rot, ropeBase),
		p.AddKVWritePagedFormatAt(a.k, a.v, m.poolK[layer], m.poolV[layer], s.tableBuf, width.kv, int64(capacity), m.blockSize, m.kvType),
		m.addDecodeMatvec(p, prefix+tensorname.IndexerQProj, a.subIn, a.idxQ, c.HiddenSize, width.indexer),
		m.addDecodeMatvec(p, prefix+tensorname.IndexerKProj, a.subIn, a.idxK, c.HiddenSize, idxDim),
		p.AddRMSNormHeadsAt(a.idxQ, 0, w(tensorname.IndexerQNorm), a.idxQ, 0, int(idxHeads), idxDim, idxDim, eps),
		p.AddRoPE(a.idxQ, int(idxHeads), int(idxDim), int(idxDim), rot, ropeBase),
		p.AddQSAIndexerWrite(hip.QSAIndexerWriteArgs{
			RawK: a.idxK, Norm: w(tensorname.IndexerKNorm), Tail: s.idxTail[layer], Pool: m.poolIdx[layer],
			Table: s.tableBuf, Dim: idxDim, RotDim: int64(rot), Rows: 1, Epsilon: eps, RoPEBase: ropeBase, Paging: index,
		}),
		p.AddQSASelect(hip.QSASelectArgs{
			Query: a.idxQ, Pool: m.poolIdx[layer], Table: s.tableBuf, Selected: a.idxSel, Scratch: a.idxScores,
			Heads: idxHeads, Dim: idxDim, Budget: budget, Rows: 1, StripRows: 1, Paging: index,
		}),
		p.AddQSAAttention(hip.QSAAttentionArgs{
			Query: a.q, KeyPool: m.poolK[layer], ValuePool: m.poolV[layer], Output: a.attn, Table: s.tableBuf,
			Selected: a.idxSel, Scratch: a.qsaSplit, KVHeads: c.KVHeadCount, Heads: c.HeadCount, Dim: dim,
			Budget: budget, Rows: 1, Scale: float32(1 / math.Sqrt(float64(dim))), Paging: main,
		}),
		m.addDecodeMatvec(p, prefix+tensorname.AttnOutput, a.attn, a.subOut, width.query, c.HiddenSize),
	)
}

func (m *Qwen4Model) addQwen4MoE(p *hip.Plan, a *qwen4Activations, prefix string) error {
	c := m.config
	hidden, ffn, used, experts := c.HiddenSize, c.ExpertFFNSize, c.ExpertUsedCount, c.ExpertCount
	gate := m.weights[prefix+tensorname.FFNGateExps]
	up := m.weights[prefix+tensorname.FFNUpExps]
	down := m.weights[prefix+tensorname.FFNDownExps]
	if err := errors.Join(
		m.addDecodeMatvec(p, prefix+tensorname.FFNGateInp, a.subIn, a.moeLogits, hidden, experts),
		p.AddMoERouteSelected(a.moeLogits, a.moeIDs, a.moeWeights, experts, used),
		p.AddMoEGateUpSelected(a.subIn, a.moeIDs, gate.buf, up.buf, a.moeAct, hidden, ffn, 1, used, experts, gate.dtype),
		p.AddMoEDownSelected(a.moeAct, a.moeIDs, down.buf, a.moeOut, ffn, hidden, 1, used, experts, down.dtype),
		p.AddMoEReduceAddMode(a.subOut, a.moeOut, a.moeWeights, hidden, 1, used, true),
	); err != nil {
		return err
	}
	gate = m.weights[prefix+tensorname.FFNGateSHEXP]
	up = m.weights[prefix+tensorname.FFNUpSHEXP]
	shared := c.SharedFFNSize
	if !m.opts.NoPairFusion && !m.opts.ForceDecodeGemv && gate.dtype == up.dtype &&
		route.SelectDecodeGemvPath(gate.dtype, hidden, shared, false) == route.DecodeGemvStreaming {
		if err := p.AddGemvPairAt(gate.buf, 0, up.buf, 0, a.subIn, 0, a.sharedGate, 0, nil, 0,
			hidden, shared, shared, gate.dtype, up.dtype, hip.PairSwiglu); err != nil {
			return err
		}
	} else if err := errors.Join(
		m.addDecodeMatvec(p, prefix+tensorname.FFNGateSHEXP, a.subIn, a.sharedGate, hidden, shared),
		m.addDecodeMatvec(p, prefix+tensorname.FFNUpSHEXP, a.subIn, a.sharedUp, hidden, shared),
		p.AddSiluMul(a.sharedGate, a.sharedUp, a.sharedGate, shared),
	); err != nil {
		return err
	}
	w := m.weights[prefix+tensorname.FFNGateInpSHEXP]
	return errors.Join(
		m.addDecodeMatvec(p, prefix+tensorname.FFNDownSHEXP, a.sharedGate, a.sharedOut, shared, hidden),
		p.AddMoESharedAddTyped(a.subOut, a.sharedOut, w.buf, a.subIn, hidden, 1, w.dtype),
	)
}
