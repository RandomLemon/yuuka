//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// buildMTPPlan builds the single-row MTP draft step. The plan reads the draft
// token from its plan input and the target hidden state from act.hNextn, then
// runs the bound draft block at the plan position so its own KV and indexer
// track advance. The h_nextn copy runs before MarkTail so it is available even
// when the head is skipped.
func (m *Qwen4Model) buildMTPPlan(s *Qwen4Session) (_ *hip.Plan, err error) {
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
	prefix := fmt.Sprintf("blk.%d.", block)
	hidden, hc := c.HiddenSize, c.HCCount
	eps := float32(c.RMSNormEps)
	emb := m.weights["token_embd.weight"]
	rowBytes, err := emb.dtype.RowBytes(hidden)
	if err != nil {
		return nil, err
	}
	if err := errors.Join(
		p.AddEmbedding(emb.buf, a.mtpEmb, hidden, int64(rowBytes), emb.dtype),
		p.AddRMSNorm(a.mtpEmb, m.weights[prefix+"nextn.enorm.weight"].buf, a.mtpENorm, hidden, eps),
		p.AddHCNormAt(s.mtpSrc, m.weights[prefix+"nextn.hnorm.weight"].buf, a.mtpHNorm,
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
	eh := m.weights[prefix+"nextn.eh_proj.weight"]
	if err := p.AddGemvBatchAt(eh.buf, 0, a.mtpConcat, 0, a.residual, 0, 2*hidden, hidden, hc, eh.dtype); err != nil {
		return nil, fmt.Errorf("gpu: qwen4exp MTP eh_proj: %w", err)
	}
	if err := m.addQwen4HCMix(p, a, prefix+"hc_attn_", 1, 0, true, false); err != nil {
		return nil, err
	}
	if err := m.addQwen4QSA(p, s, block, prefix, c.MTPCompressRatio); err != nil {
		return nil, fmt.Errorf("gpu: %ssequence mixer: %w", prefix, err)
	}
	if err := p.AddHCWriteCombineAt(a.residual, a.subOut, a.hcInject, 0, 0, 0, hidden, hc, 1); err != nil {
		return nil, fmt.Errorf("gpu: %sattention HC write: %w", prefix, err)
	}
	if err := m.addQwen4HCMix(p, a, prefix+"hc_ffn_", 1, 0, true, false); err != nil {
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
	if err := m.addQwen4HCMix(p, a, prefix+"nextn.hc_head_", 1, 0, false, false); err != nil {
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
