//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
)

// buildMTPPlan builds the single-row MTP draft step using the host token
// passed to Plan.Execute.
func (m *Qwen4Model) buildMTPPlan(bc *qwen4PlanBuildContext, s *Qwen4Session) (*hip.Plan, error) {
	return m.buildMTPPlanMode(bc, s, false)
}

// buildMTPChainPlan builds the draft step whose embedding reads the token from
// the device mtpTokenIn buffer. The MTP decode loop queues consecutive steps
// with this plan, copying each step's device argmax into the next step's input
// slot so the draft chain needs neither a host token round trip nor a host
// synchronization between steps.
func (m *Qwen4Model) buildMTPChainPlan(bc *qwen4PlanBuildContext, s *Qwen4Session) (*hip.Plan, error) {
	return m.buildMTPPlanMode(bc, s, true)
}

// buildMTPGraphPlan builds the host-token draft step plus the device position
// advance used by captured draft-chain graphs. Under graph capture the
// embedding reads the dynamic token slot and RoPE, QSA, and the paged KV write
// read the dynamic position slot. The advance op increments that position at
// the end of each replay so consecutive graph launches chain the draft state
// without a host update.
func (m *Qwen4Model) buildMTPGraphPlan(bc *qwen4PlanBuildContext, s *Qwen4Session) (*hip.Plan, error) {
	p, err := m.buildMTPPlanMode(bc, s, false)
	if err != nil {
		return nil, err
	}
	if err := p.AddDynamicAdvance(1); err != nil {
		return nil, errors.Join(err, p.Close())
	}
	return p, nil
}

// buildMTPPlanMode builds the single-row MTP draft step. The plan reads the
// draft token from its plan input, or from the device mtpTokenIn buffer when
// deviceToken is set, and the target hidden state from act.hNextn, then runs
// the bound draft block at the plan position so its own KV and indexer track
// advance. The h_nextn copy runs before MarkTail so it is available even when
// the head is skipped.
func (m *Qwen4Model) buildMTPPlanMode(bc *qwen4PlanBuildContext, s *Qwen4Session, deviceToken bool) (_ *hip.Plan, err error) {
	if m.config.MTPCompressRatio == 0 || m.config.NextNPredictLayers == 0 {
		return nil, fmt.Errorf("gpu: qwen4exp model has no MTP draft block")
	}
	p, err := m.device.NewPlan()
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.Close())
		}
	}()
	a, c := &m.act, m.config
	block := int(c.BlockCount)
	prefix := tensorname.LayerPrefix(block)
	hidden, hc := c.HiddenSize, c.HCCount
	eps := float32(c.RMSNormEps)
	emb := m.weights[tensorname.TokenEmbedding]
	rowBytes, err := emb.dtype.RowBytes(hidden)
	if err != nil {
		return nil, err
	}
	var embedErr error
	if deviceToken {
		embedErr = p.AddEmbeddingBatchAt(emb.buf, a.mtpEmb, s.mtpTokenIn, 0, 1,
			hidden, int64(rowBytes), c.VocabSize, emb.dtype)
	} else {
		embedErr = p.AddEmbedding(emb.buf, a.mtpEmb, hidden, int64(rowBytes), emb.dtype)
	}
	if err := errors.Join(
		embedErr,
		p.AddRMSNorm(a.mtpEmb, m.weights[prefix+tensorname.NextNENorm].buf, a.mtpENorm, hidden, eps),
		p.AddHCNormAt(s.mtpSrc, m.weights[prefix+tensorname.NextNHNorm].buf, a.mtpHNorm,
			0, 0, 0, hidden, hc, 1, eps),
	); err != nil {
		return nil, fmt.Errorf("gpu: qwen4exp MTP input norm: %w", err)
	}
	// Interleave [enorm ; hnorm_stream] per stream into a [2*hidden, hc] batch.
	for k := int64(0); k < hc; k++ {
		dst := uint64(k*2*hidden) * 4
		if err := errors.Join(
			p.AddCopyAt(a.mtpConcat, dst, a.mtpENorm, 0, hidden),
			p.AddCopyAt(a.mtpConcat, dst+uint64(hidden)*4, a.mtpHNorm, uint64(k*hidden)*4, hidden),
		); err != nil {
			return nil, fmt.Errorf("gpu: qwen4exp MTP concat: %w", err)
		}
	}
	eh := m.weights[prefix+tensorname.NextNEHProj]
	if route.SelectVerifyStreamingPath(eh.dtype, hc, 2*hidden, hidden) {
		// The draft step's eh_proj is a four-row batch over one shared packed
		// weight matrix; the packed-span streaming form reuses each decoded span
		// across the hyper-connection streams instead of the scalar batched GEMV.
		if err := p.AddLMHeadAt(eh.buf, 0, a.mtpConcat, 0, a.residual, 0, 2*hidden, hidden, hc, eh.dtype); err != nil {
			return nil, fmt.Errorf("gpu: qwen4exp MTP eh_proj: %w", err)
		}
	} else if err := p.AddGemvBatchAt(eh.buf, 0, a.mtpConcat, 0, a.residual, 0, 2*hidden, hidden, hc, eh.dtype); err != nil {
		return nil, fmt.Errorf("gpu: qwen4exp MTP eh_proj: %w", err)
	}
	if err := m.addQwen4HCMix(bc, p, a, prefix+tensorname.HCAttnPrefix, 1, 0, true, false); err != nil {
		return nil, err
	}
	if err := m.addQwen4QSA(p, s, block, prefix, c.MTPCompressRatio); err != nil {
		return nil, fmt.Errorf("gpu: %ssequence mixer: %w", prefix, err)
	}
	if err := p.AddHCWriteCombineAt(a.residual, a.subOut, a.hcInject, 0, 0, 0, hidden, hc, 1); err != nil {
		return nil, fmt.Errorf("gpu: %sattention HC write: %w", prefix, err)
	}
	if err := m.addQwen4HCMix(bc, p, a, prefix+tensorname.HCFFNPrefix, 1, 0, true, false); err != nil {
		return nil, err
	}
	if err := m.addQwen4MoE(p, a, prefix); err != nil {
		return nil, fmt.Errorf("gpu: %sMoE: %w", prefix, err)
	}
	if err := p.AddHCWriteCombineAt(a.residual, a.subOut, a.hcInject, 0, 0, 0, hidden, hc, 1); err != nil {
		return nil, fmt.Errorf("gpu: %sFFN HC write: %w", prefix, err)
	}
	if err := p.AddCopy(a.hNextnOut, a.residual, m.width.hc); err != nil {
		return nil, fmt.Errorf("gpu: %s h_nextn copy: %w", prefix, err)
	}
	p.MarkTail()
	if err := m.addQwen4HCMix(bc, p, a, prefix+tensorname.NextNHCHeadPrefix, 1, 0, false, false); err != nil {
		return nil, err
	}
	if err := m.addDecodeMatvec(p, m.outputName, a.subIn, a.logits, hidden, c.VocabSize); err != nil {
		return nil, err
	}
	if err := p.AddArgmax(a.logits, 0, s.mtpArgmax, 0, nil, 0, 1, c.VocabSize); err != nil {
		return nil, fmt.Errorf("gpu: qwen4exp MTP argmax: %w", err)
	}
	return p, nil
}
