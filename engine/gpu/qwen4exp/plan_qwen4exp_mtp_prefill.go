//go:build hip && linux

package qwen4exp

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/backend/hip/route"
)

// buildMTPPrefillPlan builds the batched draft-KV prefill plan. Prompt
// positions only need the draft block's key, value, and indexer-key writes:
// the draft attention queries, the MoE, and the draft head outputs are
// discarded during prefill, and the next prompt position's draft input comes
// from the target hidden states, not from this block's output. The plan
// therefore stops after writing the draft KV pools at the executed position
// for rows rows.
func (m *Qwen4Model) buildMTPPrefillPlan(bc *qwen4PlanBuildContext, s *Qwen4Session, rows int) (_ *hip.Plan, err error) {
	c := m.config
	if c.MTPCompressRatio == 0 || c.NextNPredictLayers == 0 {
		return nil, fmt.Errorf("gpu: qwen4exp model has no MTP draft block")
	}
	if rows <= 0 || rows > m.prefillRows || rows > qwen4MTPPrefillBlockRows {
		return nil, fmt.Errorf("gpu: invalid qwen4exp MTP prefill rows %d", rows)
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
	pf := &m.prefill
	block := int(c.BlockCount)
	prefix := fmt.Sprintf("blk.%d.", block)
	hidden, hc := c.HiddenSize, c.HCCount
	n := int64(rows)
	eps, ropeBase := float32(c.RMSNormEps), float32(c.RoPEFreqBase)
	emb := m.weights["token_embd.weight"]
	rowBytes, err := emb.dtype.RowBytes(hidden)
	if err != nil {
		return nil, err
	}
	weight := func(name string) *hip.Buffer { return m.weights[prefix+name].buf }
	if err := p.AddEmbeddingBatchAt(emb.buf, pf.sharedOut, pf.tokens, 0, n, hidden,
		int64(rowBytes), c.VocabSize, emb.dtype); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill embedding: %w", err)
	}
	if err := p.AddRMSNormBatchAt(pf.sharedOut, 0, weight("nextn.enorm.weight"), pf.subIn, 0,
		n, hidden, hidden, hidden, eps); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill embedding norm: %w", err)
	}
	if err := p.AddHCNormAt(pf.mtpSource, weight("nextn.hnorm.weight"), pf.hcNorm, 0, 0, 0,
		hidden, hc, n, eps); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill hidden norm: %w", err)
	}
	if err := p.AddHCConcatAt(pf.subIn, pf.hcNorm, pf.mtpConcat, 0, 0, 0, hidden, hc, n); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill input concat: %w", err)
	}
	eh := m.weights[prefix+"nextn.eh_proj.weight"]
	if err := p.AddGemmPathAt(eh.buf, 0, pf.mtpConcat, 0, pf.residual, 0,
		2*hidden, hidden, n*hc, eh.dtype, route.GemmAuto); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill eh_proj: %w", err)
	}
	if _, err := m.addPrefillHCMix(bc, p, prefix+"hc_attn_", n, false, nil, false); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill attention HC mix: %w", err)
	}
	if err := m.addQwen4Projections(bc, p, pf.subIn, 0, hidden, n, false,
		qwen4Projection{name: prefix + "attn_k.weight", out: pf.k, width: m.width.kv},
		qwen4Projection{name: prefix + "attn_v.weight", out: pf.v, width: m.width.kv},
		qwen4Projection{name: prefix + "indexer.k_proj.weight", out: pf.idxK, width: c.IndexerHeadDim},
	); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill key projections: %w", err)
	}
	if err := p.AddRMSNormHeadsBatchAt(pf.k, 0, weight("attn_k_norm.weight"), pf.k, 0,
		n, int64(c.KVHeadCount), c.HeadDim, c.HeadDim, eps); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill key norm: %w", err)
	}
	if err := p.AddRoPEBatchAt(pf.k, 0, int(n), int(c.KVHeadCount), int(c.HeadDim),
		int(c.HeadDim), int(c.RoPEDim), ropeBase, m.width.kv); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill key RoPE: %w", err)
	}
	capacity := uint32(s.tableBlocks * m.blockSize)
	main := hip.QSAPaging{BlockSize: uint32(m.blockSize), Capacity: capacity,
		Ratio: c.MTPCompressRatio, DType: m.kvType}
	index := main
	index.DType = m.idxType
	if err := p.AddKVWriteBatchPagedFormatAt(pf.k, 0, pf.v, 0, m.poolK[block], m.poolV[block],
		s.tableBuf, m.width.kv, n, int64(capacity), m.blockSize, m.kvType); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill KV write: %w", err)
	}
	if err := p.AddQSAIndexerWrite(hip.QSAIndexerWriteArgs{
		RawK: pf.idxK, Norm: weight("indexer.k_norm.weight"), Tail: s.idxTail[block],
		Pool: m.poolIdx[block], Table: s.tableBuf, Dim: c.IndexerHeadDim, RotDim: c.RoPEDim,
		Rows: n, Epsilon: eps, RoPEBase: ropeBase, Paging: index,
	}); err != nil {
		return nil, fmt.Errorf("gpu: MTP prefill indexer write: %w", err)
	}
	return p, nil
}
