//go:build hip && linux

package qwen35

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

type prefillOutput uint8

const (
	prefillLastLogit prefillOutput = iota
	prefillAllLogits
	prefillLastLogitFullFFN // Full-row reference for correctness comparisons.
)

// prefillPlanKey is the identity of a cached qwen35 prefill plan. Every input
// that selects a distinct plan topology or bound buffer is part of it:
//
//   - Mode: prompt-last-logit vs all-logits vs the full-FFN reference graph;
//   - Rows: the exact row count the plan's buffers and kernel launch shapes use.
//
// Model-level route flags and prefill workspace geometry are guarded by
// model.prefillGen: a resize bumps it and the session drops its cached plans on
// its next submission.
type prefillPlanKey struct {
	Mode prefillOutput
	Rows int
}

// buildPrefillPlan constructs the chunked prompt graph for one session.
func (m *Model) buildPrefillPlan(s *Session, rows int, outputMode prefillOutput) (*hip.Plan, error) {
	plan, err := m.device.NewPlan()
	if err != nil {
		return nil, err
	}
	cfg := m.config
	p := &m.prefill
	rows64 := int64(rows)
	lastOff := uint64(rows-1) * uint64(cfg.HiddenSize) * 4
	crop := outputMode == prefillLastLogit && cfg.BlockCount > 0 && !cfg.IsRecurrent(cfg.BlockCount-1)
	embedding, err := m.weight(tensorname.TokenEmbedding)
	if err != nil {
		return nil, err
	}
	rowBytes, err := embedding.dtype.RowBytes(int64(cfg.HiddenSize))
	if err != nil {
		return nil, err
	}
	if err := plan.AddEmbeddingBatchAt(embedding.buf, p.x, p.tokens, 0, rows64,
		int64(cfg.HiddenSize), int64(rowBytes), int64(cfg.VocabSize), embedding.dtype); err != nil {
		return nil, err
	}
	for i := 0; i < cfg.BlockCount; i++ {
		prefix := tensorname.LayerPrefix(i)
		attnNorm, err := m.weight(prefix + tensorname.AttnNorm)
		if err != nil {
			return nil, err
		}
		postNorm, err := m.weight(prefix + tensorname.PostAttentionNorm)
		if err != nil {
			return nil, err
		}
		cropLayer := crop && i == cfg.BlockCount-1
		if cfg.IsRecurrent(i) {
			if err := m.addPrefillRecurrent(plan, s, i, attnNorm, rows64); err != nil {
				return nil, err
			}
		} else {
			if err := m.addPrefillFullAttention(plan, s, i, attnNorm, rows64, cropLayer); err != nil {
				return nil, err
			}
		}
		ffnRows := rows64
		if cropLayer {
			ffnRows, lastOff = 1, 0
		}
		// Preserve the parent chunk's projection arithmetic for the compact row.
		if err := m.addPrefillFFN(plan, prefix, postNorm, ffnRows, rows64); err != nil {
			return nil, err
		}
	}
	if !crop {
		plan.MarkTail()
	}
	outputNorm, err := m.weight(tensorname.OutputNorm)
	if err != nil {
		return nil, err
	}
	outputName := m.lmHeadWeightName()
	output, err := m.weight(outputName)
	if err != nil {
		return nil, err
	}
	if outputMode == prefillAllLogits {
		if rows > maxSpecDraft {
			return nil, fmt.Errorf("gpu: speculative logits rows %d exceed %d", rows, maxSpecDraft)
		}
		if err := plan.AddRMSNormBatchAt(p.x, 0, outputNorm.buf, p.norm, 0,
			rows64, int64(cfg.HiddenSize), int64(cfg.HiddenSize), int64(cfg.HiddenSize),
			cfg.RMSNormEps); err != nil {
			return nil, err
		}
		if route.SelectLMHeadPath(output.dtype, rows64, int64(cfg.HiddenSize), int64(cfg.VocabSize)) {
			// One streaming pass over the output matrix for every candidate
			// row instead of one GEMV per row.
			if err := plan.AddLMHeadAt(output.buf, 0, p.norm, 0, m.specLogits, 0,
				int64(cfg.HiddenSize), int64(cfg.VocabSize), rows64, output.dtype); err != nil {
				return nil, err
			}
			return plan, nil
		}
		for row := range rows {
			if err := plan.AddGemvAt(output.buf, 0, p.norm,
				uint64(row)*uint64(cfg.HiddenSize)*4, m.specLogits,
				uint64(row)*uint64(cfg.VocabSize)*4, int64(cfg.HiddenSize),
				int64(cfg.VocabSize), output.dtype); err != nil {
				return nil, err
			}
		}
		return plan, nil
	}
	if err := plan.AddRMSNormAt(p.x, lastOff, outputNorm.buf, p.norm, 0,
		int64(cfg.HiddenSize), cfg.RMSNormEps); err != nil {
		return nil, err
	}
	if route.SelectLMHeadPath(output.dtype, 1, int64(cfg.HiddenSize), int64(cfg.VocabSize)) {
		// The chunk tail needs the last row only. The projection reads the
		// output matrix once at streaming bandwidth instead of running the
		// decode GEMV, which is latency bound at a single row.
		if err := plan.AddLMHeadAt(output.buf, 0, p.norm, 0, m.act.logits, 0,
			int64(cfg.HiddenSize), int64(cfg.VocabSize), 1, output.dtype); err != nil {
			return nil, err
		}
		return plan, nil
	}
	if err := plan.AddGemv(output.buf, p.norm, m.act.logits,
		int64(cfg.HiddenSize), int64(cfg.VocabSize), output.dtype); err != nil {
		return nil, err
	}
	return plan, nil
}

func (m *Model) addPrefillFullAttention(plan *hip.Plan, s *Session, layerIndex int, attnNorm weight, rows int64, cropQuery bool) error {
	cfg := m.config
	p := &m.prefill
	prefix := tensorname.LayerPrefix(layerIndex)
	q, err := m.weight(prefix + tensorname.AttnQ)
	if err != nil {
		return err
	}
	k, err := m.weight(prefix + tensorname.AttnK)
	if err != nil {
		return err
	}
	v, err := m.weight(prefix + tensorname.AttnV)
	if err != nil {
		return err
	}
	o, err := m.weight(prefix + tensorname.AttnOutput)
	if err != nil {
		return err
	}
	qNorm, err := m.weight(prefix + tensorname.AttnQNorm)
	if err != nil {
		return err
	}
	kNorm, err := m.weight(prefix + tensorname.AttnKNorm)
	if err != nil {
		return err
	}
	hidden := int64(cfg.HiddenSize)
	headDim := int64(cfg.HeadDim)
	qDim := int64(cfg.HeadCount * cfg.HeadDim * 2)
	kvDim := int64(cfg.KVHeadCount * cfg.HeadDim)
	oDim := int64(cfg.HeadCount * cfg.HeadDim)
	if err := plan.AddRMSNormBatchAt(p.x, 0, attnNorm.buf, p.norm, 0,
		rows, hidden, hidden, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	projections := [...]prefillProjection{
		{w: q, out: p.q, nOut: qDim},
		{w: k, out: p.k, nOut: kvDim},
		{w: v, out: p.v, nOut: kvDim},
	}
	firstProjection := 0
	if cropQuery {
		firstProjection = 1
	}
	if err := m.prefillProjections(plan, p.norm, hidden, rows, projections[firstProjection:]); err != nil {
		return err
	}
	if err := plan.AddRMSNormHeadsBatchAt(p.k, 0, kNorm.buf, p.k, 0,
		rows, int64(cfg.KVHeadCount), headDim, headDim, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := plan.AddRoPEBatchAt(p.k, 0, int(rows), cfg.KVHeadCount, int(headDim),
		int(headDim), cfg.RoPEDim, float32(cfg.RoPEFreqBase), int64(cfg.KVHeadCount*cfg.HeadDim)); err != nil {
		return err
	}
	if err := plan.AddKVWriteBatchPagedFormatAt(p.k, 0, p.v, 0, m.poolK[layerIndex],
		m.poolV[layerIndex], s.tableBuf, kvDim, rows, int64(s.capacity), m.blockSize, m.kvType); err != nil {
		return err
	}
	queryRows := rows
	var displacement uint32
	if cropQuery {
		// All K/V rows are ready for subsequent chunks and decode. The
		// remaining operations only produce the requested final output.
		plan.MarkTail()
		queryRows = 1
		displacement = uint32(rows - 1)
		lastOff := uint64(rows-1) * uint64(hidden) * 4
		if rows > 1 {
			if err := plan.AddCopyAt(p.x, 0, p.x, lastOff, hidden); err != nil {
				return err
			}
		}
		qPath := route.SelectPrefillPath(q.dtype, rows, hidden, qDim)
		if err := m.prefillMatmulPath(plan, q, p.norm, lastOff, p.q, 0, hidden, qDim, queryRows, qPath); err != nil {
			return err
		}
	}
	if err := plan.AddRMSNormHeadsBatchAt(p.q, 0, qNorm.buf, p.q, 0,
		queryRows, int64(cfg.HeadCount), headDim, 2*headDim, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := plan.AddRoPEBatchOffsetAt(p.q, 0, int(queryRows), cfg.HeadCount, int(2*headDim),
		int(headDim), cfg.RoPEDim, float32(cfg.RoPEFreqBase), qDim, displacement); err != nil {
		return err
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	// The rocBLAS path only runs where the FP16 MMA kernel does not cover the
	// geometry, or where the measured position thresholds keep the chunk on the
	// tiled route, so F16 KV never selects the slower kernel by default. The
	// chunk's kernel row count is queryRows plus displacement, which is rows.
	wmmaEligible := route.AttentionPrefillWMMAEligible(int64(cfg.HeadCount), int64(cfg.KVHeadCount),
		int64(headDim), int64(m.blockSize), m.kvType, false)
	wmmaRoute := wmmaEligible &&
		route.AttentionPrefillWMMAPreferred(m.kvType, int64(rows), int64(s.position))
	// The dispatch selects rocBLAS only when the chunk reaches the prefix
	// threshold, so a planner that knows the position does not request a route
	// the dispatch will not take.
	useBlas := m.attentionBlasEnabled && !m.forceTiledAttention && !wmmaRoute &&
		route.AttentionPrefillBLASPreferred(route.AttentionPrefillBLASMinPrefix,
			int64(s.position), int64(queryRows), int64(displacement))
	minRows, minPrefix, q8MinPosition := route.AttentionPrefillWMMAThresholds(m.kvType,
		int64(queryRows)+int64(displacement))
	resolvedAttention := hip.AttentionPrefillPagedRoute{
		Tiled:             m.forceTiledAttention || !wmmaEligible,
		WmmaMinRows:       float32(minRows),
		RouteMinPrefix:    float32(minPrefix),
		WmmaQ8MinPosition: float32(q8MinPosition),
	}
	if useBlas {
		if err := plan.AddAttentionPrefillPagedBlasOffsetFormatAt(p.q, 0, m.poolK[layerIndex],
			m.poolV[layerIndex], p.attn, 0, s.tableBuf, p.attentionBlas,
			cfg.KVHeadCount, cfg.HeadCount, int(headDim), int(kvDim), int(queryRows),
			s.capacity, m.blockSize, scale, displacement,
			float32(route.AttentionPrefillBLASMinPrefix)); err != nil {
			return err
		}
	} else if p.attentionSplit != nil &&
		route.ResolveAttentionPrefillSplit(int64(queryRows), m.kvType, int64(s.position), int64(s.capacity)).Select {
		if route.ResolveAttentionPrefillSplit(int64(queryRows), m.kvType,
			int64(s.position)+int64(displacement), int64(s.capacity)).Select {
			resolvedAttention.SplitCount = 4
		}
		resolvedAttention.Tiled = !wmmaEligible
		if err := plan.AddAttentionPrefillPagedResolvedAt(p.q, 0, m.poolK[layerIndex],
			m.poolV[layerIndex], p.attn, 0, s.tableBuf, p.attentionSplit,
			cfg.KVHeadCount, cfg.HeadCount, int(headDim), int(kvDim), int(queryRows),
			s.capacity, m.blockSize, scale, m.kvType, displacement, false,
			resolvedAttention); err != nil {
			return err
		}
	} else if err := plan.AddAttentionPrefillPagedResolvedAt(p.q, 0, m.poolK[layerIndex],
		m.poolV[layerIndex], p.attn, 0, s.tableBuf, nil,
		cfg.KVHeadCount, cfg.HeadCount, int(headDim), int(kvDim), int(queryRows),
		s.capacity, m.blockSize, scale, m.kvType, displacement, false,
		resolvedAttention); err != nil {
		return err
	}
	oPath := route.SelectPrefillPath(o.dtype, rows, oDim, hidden)
	if err := m.prefillMatmulPath(plan, o, p.attn, 0, p.tmp, 0, oDim, hidden, queryRows, oPath); err != nil {
		return err
	}
	return plan.Add(p.x, p.tmp, queryRows*hidden)
}

func (m *Model) addPrefillRecurrent(plan *hip.Plan, s *Session, layerIndex int, attnNorm weight, rows int64) error {
	cfg := m.config
	p := &m.prefill
	prefix := tensorname.LayerPrefix(layerIndex)
	qkv, err := m.weight(prefix + tensorname.AttnQKV)
	if err != nil {
		return err
	}
	gate, err := m.weight(prefix + tensorname.AttnGate)
	if err != nil {
		return err
	}
	out, err := m.weight(prefix + tensorname.SSMOut)
	if err != nil {
		return err
	}
	beta, err := m.weight(prefix + tensorname.SSMBeta)
	if err != nil {
		return err
	}
	alpha, err := m.weight(prefix + tensorname.SSMAlpha)
	if err != nil {
		return err
	}
	conv, err := m.weight(prefix + tensorname.SSMConv1D)
	if err != nil {
		return err
	}
	dt, err := m.weight(prefix + tensorname.SSMTimeStepBias)
	if err != nil {
		return err
	}
	a, err := m.weight(prefix + tensorname.SSMA)
	if err != nil {
		return err
	}
	norm, err := m.weight(prefix + tensorname.SSMNorm)
	if err != nil {
		return err
	}
	hidden := int64(cfg.HiddenSize)
	inner := int64(cfg.SSMInnerSize)
	rank := int64(cfg.SSMTimeStepRank)
	stateSize := int64(cfg.SSMStateSize)
	convDim := int64(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)
	if err := plan.AddRMSNormBatchAt(p.x, 0, attnNorm.buf, p.norm, 0,
		rows, hidden, hidden, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	measured := core.IsMeasuredTarget(m.device.Info().GCNArch)
	pair := measured && hidden == 2560 && rank == 32 &&
		rows >= 128 && rows <= 2048 && beta.dtype == tensor.Q8_0 && alpha.dtype == tensor.Q8_0
	projections := []prefillProjection{
		{w: qkv, out: p.qkv, nOut: convDim},
		{w: gate, out: p.z, nOut: inner},
		{w: beta, out: p.beta, nOut: rank},
		{w: alpha, out: p.alpha, nOut: rank},
	}
	if pair {
		projections = projections[:2]
	}
	if err := m.prefillProjections(plan, p.norm, hidden, rows, projections); err != nil {
		return err
	}
	if pair {
		if err := plan.AddPrefillQ8Pair(beta.buf, alpha.buf, p.norm, p.beta, p.alpha, hidden, rank, rows); err != nil {
			return err
		}
	}
	qScale := float32(1.0 / math.Sqrt(float64(stateSize)))
	var prepared *hip.Buffer
	preparedWidth := uint64(convDim - inner + 2*rank)
	if measured && stateSize == 128 && rows >= gdnPreparedMinRows {
		// The preparation span fits the FFN gate buffer on the dense model.
		// The MoE gate buffer is only one expert width, so the recurrent chunk
		// falls back to the wider attention Q buffer, which the next
		// full-attention layer overwrites on the same stream. Both buffers are
		// dead until then, and neither aliases a recurrent operand.
		fits := func(buf *hip.Buffer) bool {
			return buf != nil && preparedWidth <= buf.Bytes()/4/uint64(rows)
		}
		if fits(p.ffnGate) {
			prepared = p.ffnGate
		} else if fits(p.q) {
			prepared = p.q
		}
	}
	if err := plan.AddRecurrentChunkAt(hip.RecurrentChunkArgs{
		ConvState:   s.conv[layerIndex],
		State:       s.recState[layerIndex],
		QKV:         p.qkv,
		Z:           p.z,
		Alpha:       p.alpha,
		Beta:        p.beta,
		ConvWeights: conv.buf,
		DT:          dt.buf,
		A:           a.buf,
		Norm:        norm.buf,
		Conv:        p.conv,
		Out:         p.gdnNorm,
		Prepared:    prepared,
		Rows:        rows,
		Groups:      int64(cfg.SSMGroupCount),
		Heads:       rank,
		StateSize:   stateSize,
		ConvDim:     convDim,
		Inner:       inner,
		Kernel:      int64(cfg.SSMConvKernel),
		Eps:         cfg.RMSNormEps,
		QScale:      qScale,
	}); err != nil {
		return err
	}
	if err := m.prefillMatmul(plan, out, p.gdnNorm, 0, p.tmp, 0, inner, hidden, rows); err != nil {
		return err
	}
	return plan.Add(p.x, p.tmp, rows*hidden)
}

func (m *Model) addPrefillFFN(plan *hip.Plan, prefix string, postNorm weight, rows, dispatchRows int64) error {
	cfg := m.config
	if cfg.IsMoE() {
		return m.addMoEPrefillFFN(plan, prefix, postNorm, rows, dispatchRows)
	}
	p := &m.prefill
	gate, err := m.weight(prefix + tensorname.FFNGate)
	if err != nil {
		return err
	}
	up, err := m.weight(prefix + tensorname.FFNUp)
	if err != nil {
		return err
	}
	down, err := m.weight(prefix + tensorname.FFNDown)
	if err != nil {
		return err
	}
	hidden := int64(cfg.HiddenSize)
	ffn := int64(cfg.FFNSize)
	if err := plan.AddRMSNormBatchAt(p.x, 0, postNorm.buf, p.norm, 0,
		rows, hidden, hidden, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := m.addPrefillSwiGLU(plan, gate, up, down, p.norm, rows, dispatchRows,
		hidden, ffn, false); err != nil {
		return err
	}
	return plan.Add(p.x, p.tmp, rows*hidden)
}

// addPrefillSwiGLU runs one gate/up/down feed-forward block over the activation
// tile norm and leaves the result in m.prefill.tmp. It does not touch the
// residual stream, so both the dense FFN and the MoE shared expert call it
// before adding their own contributions. normQ8Ready reports that the Q8_1
// form of norm is already in p.xQ8/p.xDS from the immediately preceding routed
// expert quantizer.
func (m *Model) addPrefillSwiGLU(plan *hip.Plan, gate, up, down weight, norm *hip.Buffer,
	rows, dispatchRows, hidden, ffn int64, normQ8Ready bool) error {
	p := &m.prefill
	// Fuse the gate/up pair when both matmuls select the custom WMMA path.
	// The fused kernel shares one activation tile and applies SwiGLU in the
	// epilogue, so neither intermediate is written.
	gatePath := route.SelectPrefillPath(gate.dtype, dispatchRows, hidden, ffn)
	upPath := route.SelectPrefillPath(up.dtype, dispatchRows, hidden, ffn)
	downPath := route.SelectPrefillPath(down.dtype, dispatchRows, ffn, hidden)
	fused := gate.dtype == up.dtype && gatePath == route.PrefillWMMA
	if fused {
		if err := plan.AddGemmSwigluAt(gate.buf, 0, up.buf, 0, norm, 0,
			p.ffnGate, 0, hidden, ffn, rows, gate.dtype); err != nil {
			return err
		}
	} else if gatePath == route.PrefillMMQ && upPath == route.PrefillMMQ {
		// The two projections read exactly the same activation tile, so the
		// Q8_1 quantization runs once for the pair. The MoE shared expert
		// already has that tile from the routed expert quantizer.
		if !normQ8Ready {
			if err := plan.AddQuantizeQ8_1At(norm, 0, p.xQ8, p.xDS, hidden, rows); err != nil {
				return err
			}
		}
		if err := m.addGemmMMQ(plan, gate, p.xQ8, p.xDS, p.ffnGate, 0, hidden, ffn, rows); err != nil {
			return err
		}
		if err := m.addGemmMMQ(plan, up, p.xQ8, p.xDS, p.ffnUp, 0, hidden, ffn, rows); err != nil {
			return err
		}
		if downPath == route.PrefillMMQ {
			// Both projections have consumed the activation tile. Reuse its
			// Q8_1 scratch for the down projection on the same stream.
			if err := plan.AddSiluMulQuantQ8_1At(p.ffnGate, 0, p.ffnUp, 0, p.xQ8, 0, p.xDS, 0, ffn, rows); err != nil {
				return err
			}
			return m.addGemmMMQ(plan, down, p.xQ8, p.xDS, p.tmp, 0, ffn, hidden, rows)
		}
	} else {
		if err := m.prefillMatmulPath(plan, gate, norm, 0, p.ffnGate, 0, hidden, ffn, rows, gatePath); err != nil {
			return err
		}
		if err := m.prefillMatmulPath(plan, up, norm, 0, p.ffnUp, 0, hidden, ffn, rows, upPath); err != nil {
			return err
		}
	}
	if !fused {
		if err := plan.AddSiluMul(p.ffnGate, p.ffnUp, p.ffnGate, rows*ffn); err != nil {
			return err
		}
	}
	return m.prefillMatmulPath(plan, down, p.ffnGate, 0, p.tmp, 0, ffn, hidden, rows, downPath)
}

// addMoEPrefillFFN builds one MoE sub-layer for a prompt chunk. The routed
// experts use the grouped kernels, which schedule one grid over all experts and
// let each expert read its binned assignment range; SelectMoEPrefillPath picks
// the quantized or FP32 form. The shared expert reuses the dense prefill
// SwiGLU and its sigmoid gate.
func (m *Model) addMoEPrefillFFN(plan *hip.Plan, prefix string, postNorm weight, rows, dispatchRows int64) error {
	cfg := m.config
	p := &m.prefill
	router, err := m.weight(prefix + tensorname.FFNGateInp)
	if err != nil {
		return err
	}
	sharedGateVec, err := m.weight(prefix + tensorname.FFNGateInpSHEXP)
	if err != nil {
		return err
	}
	sharedGate, err := m.weight(prefix + tensorname.FFNGateSHEXP)
	if err != nil {
		return err
	}
	sharedUp, err := m.weight(prefix + tensorname.FFNUpSHEXP)
	if err != nil {
		return err
	}
	sharedDown, err := m.weight(prefix + tensorname.FFNDownSHEXP)
	if err != nil {
		return err
	}
	gate, err := m.weight(prefix + tensorname.FFNGateExps)
	if err != nil {
		return err
	}
	up, err := m.weight(prefix + tensorname.FFNUpExps)
	if err != nil {
		return err
	}
	down, err := m.weight(prefix + tensorname.FFNDownExps)
	if err != nil {
		return err
	}
	hidden := int64(cfg.HiddenSize)
	experts := int64(cfg.ExpertCount)
	used := int64(cfg.ExpertUsedCount)
	ffn := int64(cfg.ExpertFFNSize)
	sharedFFN := int64(cfg.SharedFFNSize)
	if gate.dtype != up.dtype {
		return fmt.Errorf("gpu: %s expert gate dtype %s differs from up dtype %s",
			prefix, gate.dtype, up.dtype)
	}
	if err := plan.AddRMSNormBatchAt(p.x, 0, postNorm.buf, p.norm, 0,
		rows, hidden, hidden, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	routerPath := route.SelectPrefillPath(router.dtype, dispatchRows, hidden, experts)
	if router.dtype == tensor.F32 {
		// The router decides which experts run, and this model is routing
		// sensitive: perturbing its router weights by 1e-4 relative moves the
		// first-token logits by 0.6, because a perturbation flips near-tie
		// expert selections. The FP16 activation staging of the WMMA tile is
		// that much noise, so an F32 router takes the FP32 batched GEMM, which
		// keeps the activations at full width. Other router dtypes keep the
		// measured prefill dispatch.
		schedule := route.SelectF32RouterSchedule(hidden, experts, rows, false, 0)
		if err := plan.AddGemmPathFlagsScheduleAt(router.buf, 0, p.norm, 0, p.moeLogits, 0,
			hidden, experts, rows, tensor.F32, route.GemmF32Native, 0, schedule); err != nil {
			return err
		}
	} else if err := m.prefillMatmulPath(plan, router, p.norm, 0, p.moeLogits, 0,
		hidden, experts, rows, routerPath); err != nil {
		return err
	}
	if err := plan.AddMoERoute(p.moeLogits, p.moeIDs, p.moeWeights, p.moeCounts,
		p.moeAssignRows, p.moeAssignSlots, p.moeAssignWeights, rows, experts, used); err != nil {
		return err
	}
	// Both quantized expert routes need a Q8_1 activation tile and one whole
	// activation tile per K step; the int8 WMMA route additionally needs an
	// assignment tile width, which SelectMoEPrefillPath takes from its measured
	// table. The two ends of the FFN select their route independently, but the
	// plan keeps them on the same quantized form: a mixed pair (one end
	// quantized, the other not) has no measured plan and keeps the FP32 grouped
	// path.
	gatePath, gateTile := route.SelectMoEPrefillPath(gate.dtype, rows, used, experts,
		hidden, ffn, m.forceMoEQ8)
	downPath, downTile := route.SelectMoEPrefillPath(down.dtype, rows, used, experts,
		ffn, hidden, m.forceMoEQ8)
	quantized := gatePath == downPath &&
		(gatePath == route.MoEPrefillMMQ || gatePath == route.MoEPrefillQ8)
	if quantized {
		if err := plan.AddQuantizeQ8_1At(p.norm, 0, p.xQ8, p.xDS, hidden, rows); err != nil {
			return err
		}
		if gatePath == route.MoEPrefillMMQ {
			directAll := route.SelectMoEMMQDirectAll(gate.dtype, gateTile, rows, hidden, ffn)
			if err := plan.AddMoEGateUpMMQ(p.xQ8, p.xDS, gate.buf, up.buf, p.moeCounts,
				p.moeAssignRows, p.moeAssignSlots, p.moeGate, p.moeUp, hidden, ffn,
				rows, experts, used, gateTile, gate.dtype, directAll); err != nil {
				return err
			}
		} else if err := plan.AddMoEGateUpQ8(p.xQ8, p.xDS, gate.buf, up.buf, p.moeCounts,
			p.moeAssignRows, p.moeAssignSlots, p.moeGate, p.moeUp, hidden, ffn,
			rows, experts, used, gate.dtype); err != nil {
			return err
		}
		if err := plan.AddSiluMulQuantQ8_1At(p.moeGate, 0, p.moeUp, 0, p.moeQ8, 0,
			p.moeDS, 0, ffn, rows*used); err != nil {
			return err
		}
		if downPath == route.MoEPrefillMMQ {
			if err := plan.AddMoEDownMMQ(p.moeQ8, p.moeDS, down.buf, p.moeCounts,
				p.moeAssignRows, p.moeAssignSlots, p.moeOut, ffn, hidden, rows,
				experts, used, downTile, down.dtype); err != nil {
				return err
			}
		} else if err := plan.AddMoEDownQ8(p.moeQ8, p.moeDS, down.buf, p.moeCounts,
			p.moeAssignRows, p.moeAssignSlots, p.moeOut, ffn, hidden, rows,
			experts, used, down.dtype); err != nil {
			return err
		}
	} else {
		if err := plan.AddMoEGateUpGrouped(p.norm, gate.buf, up.buf, p.moeCounts,
			p.moeAssignRows, p.moeAssignSlots, p.moeGate, p.moeUp, hidden, ffn, rows,
			experts, used, gate.dtype); err != nil {
			return err
		}
		if err := plan.AddSiluMul(p.moeGate, p.moeUp, p.moeGate, rows*used*ffn); err != nil {
			return err
		}
		if err := plan.AddMoEDownGrouped(p.moeGate, down.buf, p.moeCounts,
			p.moeAssignRows, p.moeAssignSlots, p.moeOut, ffn, hidden, rows, experts,
			used, down.dtype); err != nil {
			return err
		}
	}
	if err := plan.AddMoEReduceAdd(p.x, p.moeOut, p.moeWeights, hidden, rows, used); err != nil {
		return err
	}
	// The shared expert reads the normalized tile, which none of the routed
	// expert operations write.
	if err := m.addPrefillSwiGLU(plan, sharedGate, sharedUp, sharedDown, p.norm,
		rows, dispatchRows, hidden, sharedFFN, quantized); err != nil {
		return err
	}
	return plan.AddMoESharedAdd(p.x, p.tmp, sharedGateVec.buf, p.norm, hidden, rows)
}
