//go:build hip && linux

package qwen35

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

// buildDecodePlan constructs the single-token graph over one session's block
// table and recurrent state.
func (m *Model) buildDecodePlan(s *Session, trace bool) (*hip.Plan, error) {
	plan, err := m.device.NewPlan()
	if err != nil {
		return nil, err
	}
	// One build context per plan: the int8 activation group it records belongs
	// to this build only.
	bc := &planBuildContext{}
	cfg := m.config
	embedding, err := m.weight(tensorname.TokenEmbedding)
	if err != nil {
		return nil, err
	}
	rowBytes, err := embedding.dtype.RowBytes(int64(cfg.HiddenSize))
	if err != nil {
		return nil, err
	}
	if err := plan.AddEmbedding(embedding.buf, m.act.x, int64(cfg.HiddenSize), int64(rowBytes), embedding.dtype); err != nil {
		return nil, err
	}
	for i := range cfg.BlockCount {
		prefix := tensorname.LayerPrefix(i)
		attnNorm, err := m.weight(prefix + tensorname.AttnNorm)
		if err != nil {
			return nil, err
		}
		postNorm, err := m.weight(prefix + tensorname.PostAttentionNorm)
		if err != nil {
			return nil, err
		}
		if cfg.IsRecurrent(i) {
			if err := m.addRecurrent(bc, plan, s, i, attnNorm); err != nil {
				return nil, err
			}
		} else {
			if err := m.addFullAttention(bc, plan, s, i, attnNorm); err != nil {
				return nil, err
			}
		}
		if err := m.addFFN(bc, plan, prefix, postNorm); err != nil {
			return nil, err
		}
		if trace {
			if err := plan.AddCopy(s.traceBufs[i], m.act.x, int64(cfg.HiddenSize)); err != nil {
				return nil, err
			}
		}
	}
	plan.MarkTail()
	outputNorm, err := m.weight(tensorname.OutputNorm)
	if err != nil {
		return nil, err
	}
	if err := plan.AddRMSNorm(m.act.x, outputNorm.buf, m.act.norm, int64(cfg.HiddenSize), cfg.RMSNormEps); err != nil {
		return nil, err
	}
	outputName := m.lmHeadWeightName()
	output, err := m.weight(outputName)
	if err != nil {
		return nil, err
	}
	if err := m.decodeActGroup(bc, plan, m.act.norm, int64(cfg.HiddenSize), output.dtype); err != nil {
		return nil, err
	}
	if err := m.decodeMatmul(bc, plan, output, m.act.norm, m.act.logits,
		int64(cfg.HiddenSize), int64(cfg.VocabSize)); err != nil {
		return nil, err
	}
	return plan, nil
}

func (m *Model) addFullAttention(bc *planBuildContext, plan *hip.Plan, s *Session, layerIndex int, attnNorm weight) error {
	cfg := m.config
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
	if err := plan.AddRMSNorm(m.act.x, attnNorm.buf, m.act.norm, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	// q, k, and v read the same normalized row, so its Q8_1 digits are produced
	// once for the group.
	if err := m.decodeActGroup(bc, plan, m.act.norm, hidden, q.dtype, k.dtype, v.dtype); err != nil {
		return err
	}
	// q, k, and v are independent and read the same row, but only a pair of
	// comparable widths pays for a merge: the q and k pair was measured 0.4 ms
	// slower per step than two launches, because the grid follows the wider
	// matrix and the narrow one then shares its staging. They keep
	// their own launches.
	if err := m.decodeMatmul(bc, plan, q, m.act.norm, m.act.q, hidden, qDim); err != nil {
		return err
	}
	// K and V are the same Q5_K shape at 2048->512 in the target model, so one
	// pair launch reads the activation row once for both. Q stays separate: its
	// 8192-output matrix is four times wider and pairing it with K was measured
	// slower. Other models keep the two launches.
	if k.dtype == tensor.Q5_K && v.dtype == tensor.Q5_K && hidden == 2048 && kvDim == 512 {
		if err := m.decodeMatmulPair(bc, plan, k, v, m.act.norm, m.act.k, m.act.v,
			hidden, kvDim, kvDim, hip.PairWriteBoth); err != nil {
			return err
		}
	} else {
		if err := m.decodeMatmul(bc, plan, k, m.act.norm, m.act.k, hidden, kvDim); err != nil {
			return err
		}
		if err := m.decodeMatmul(bc, plan, v, m.act.norm, m.act.v, hidden, kvDim); err != nil {
			return err
		}
	}
	if err := plan.AddRMSNormHeadsAt(m.act.q, 0, qNorm.buf, m.act.q, 0,
		cfg.HeadCount, headDim, 2*headDim, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := plan.AddRMSNormHeadsAt(m.act.k, 0, kNorm.buf, m.act.k, 0,
		cfg.KVHeadCount, headDim, headDim, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := plan.AddRoPE(m.act.q, cfg.HeadCount, int(2*headDim), int(headDim), cfg.RoPEDim, float32(cfg.RoPEFreqBase)); err != nil {
		return err
	}
	if err := plan.AddRoPE(m.act.k, cfg.KVHeadCount, int(headDim), int(headDim), cfg.RoPEDim, float32(cfg.RoPEFreqBase)); err != nil {
		return err
	}
	if err := plan.AddKVWritePagedFormatAt(m.act.k, m.act.v, m.poolK[layerIndex], m.poolV[layerIndex],
		s.tableBuf, kvDim, int64(s.capacity), m.blockSize, m.kvType); err != nil {
		return err
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	if err := plan.AddAttentionPagedFormatAt(m.act.q, m.poolK[layerIndex], m.poolV[layerIndex],
		m.act.attn, m.act.scores, s.tableBuf,
		cfg.KVHeadCount, cfg.HeadCount, int(headDim), int(kvDim),
		m.capacity, s.capacity, m.blockSize, scale, m.kvType); err != nil {
		return err
	}
	if err := m.decodeActGroup(bc, plan, m.act.attn, oDim, o.dtype); err != nil {
		return err
	}
	return m.decodeMatmulResidual(bc, plan, o, m.act.attn, m.act.x, m.act.x, oDim, hidden)
}

// fusedDeltaNet reports whether the recurrent layer can take the fused
// conv_l2norm and recurrent_token pair. Both kernels are compiled for a 128-wide
// state and for norm groups and channel blocks that do not cross, so a model
// with any other recurrent shape keeps the separate operators instead of failing
// the plan.
func (m *Model) fusedDeltaNet(convDim, qkDim, keyDim, stateSize int64) bool {
	if m.legacyDeltaNet {
		return false
	}
	return stateSize == 128 && convDim%256 == 0 && qkDim%256 == 0 && keyDim%128 == 0
}

func (m *Model) addRecurrent(bc *planBuildContext, plan *hip.Plan, s *Session, layerIndex int, attnNorm weight) error {
	cfg := m.config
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
	keyDim := int64(cfg.SSMGroupCount * cfg.SSMStateSize)
	convDim := int64(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)
	if err := plan.AddRMSNorm(m.act.x, attnNorm.buf, m.act.norm, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	// The qkv, gate, alpha, and beta projections all read the normalized row.
	if err := m.decodeActGroup(bc, plan, m.act.norm, hidden, qkv.dtype, gate.dtype,
		alpha.dtype, beta.dtype); err != nil {
		return err
	}
	// The qkv projection and the delta-net gate read the same row, but their
	// dtypes differ in this model (Q5_K against Q4_K) and their widths are 2:1, so
	// they keep separate launches.
	if err := m.decodeMatmul(bc, plan, qkv, m.act.norm, m.act.qkv, hidden, convDim); err != nil {
		return err
	}
	if err := m.decodeMatmul(bc, plan, gate, m.act.norm, m.act.z, hidden, inner); err != nil {
		return err
	}
	// beta and alpha are the same narrow shape over the same row. One launch
	// reads the activation once for both instead of once per matrix; the pair
	// form is the same kernel the gate/up projection uses, and the two per-row
	// launches stay for a shape it does not cover.
	if err := m.decodeMatmulPair(bc, plan, beta, alpha, m.act.norm, m.act.beta, m.act.alpha,
		hidden, rank, rank, hip.PairWriteBoth); err != nil {
		return err
	}
	qScale := float32(1.0 / math.Sqrt(float64(stateSize)))
	if m.fusedDeltaNet(convDim, 2*keyDim, keyDim, stateSize) {
		// conv_l2norm advances the convolution state and normalizes the q and k
		// channels; recurrent_token keeps the head's state in registers and
		// writes the gated RMSNorm of the head directly, so the raw delta-net
		// row (m.act.gdn) is not materialized.
		if err := plan.AddConvL2Norm(s.conv[layerIndex], conv.buf, m.act.qkv, m.act.conv,
			int(convDim), cfg.SSMConvKernel, int(2*keyDim), int(keyDim), int(stateSize),
			cfg.RMSNormEps, qScale); err != nil {
			return err
		}
		if err := plan.AddRecurrentTokenAt(s.recState[layerIndex],
			m.act.conv, 0,
			m.act.conv, uint64(keyDim)*4,
			m.act.conv, uint64(2*keyDim)*4,
			m.act.alpha, m.act.beta, dt.buf, a.buf, m.act.gdnNorm, norm.buf, m.act.z,
			cfg.SSMGroupCount, cfg.SSMTimeStepRank, int(stateSize),
			cfg.RMSNormEps); err != nil {
			return err
		}
	} else {
		if err := plan.AddConv1D(s.conv[layerIndex], conv.buf, m.act.qkv, m.act.conv, int(convDim), cfg.SSMConvKernel); err != nil {
			return err
		}
		if err := plan.AddL2NormAt(m.act.conv, 0, m.act.conv, 0,
			int64(cfg.SSMGroupCount), stateSize, cfg.RMSNormEps, qScale); err != nil {
			return err
		}
		if err := plan.AddL2NormAt(m.act.conv, uint64(keyDim)*4, m.act.conv, uint64(keyDim)*4,
			int64(cfg.SSMGroupCount), stateSize, cfg.RMSNormEps, 1); err != nil {
			return err
		}
		if err := plan.AddGDNAt(s.recState[layerIndex],
			m.act.conv, 0,
			m.act.conv, uint64(keyDim)*4,
			m.act.conv, uint64(2*keyDim)*4,
			m.act.alpha, m.act.beta, dt.buf, a.buf, m.act.gdn,
			cfg.SSMGroupCount, cfg.SSMTimeStepRank, int(stateSize)); err != nil {
			return err
		}
		if err := plan.AddGatedRMSNorm(m.act.gdn, norm.buf, m.act.z, m.act.gdnNorm,
			rank, stateSize, cfg.RMSNormEps); err != nil {
			return err
		}
	}
	if err := m.decodeActGroup(bc, plan, m.act.gdnNorm, inner, out.dtype); err != nil {
		return err
	}
	return m.decodeMatmulResidual(bc, plan, out, m.act.gdnNorm, m.act.x, m.act.x, inner, hidden)
}

func (m *Model) addFFN(bc *planBuildContext, plan *hip.Plan, prefix string, postNorm weight) error {
	cfg := m.config
	if cfg.IsMoE() {
		return m.addMoEDecodeFFN(bc, plan, prefix, postNorm)
	}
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
	if err := plan.AddRMSNorm(m.act.x, postNorm.buf, m.act.norm, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	// Gate and up read the same normalized row.
	if err := m.decodeActGroup(bc, plan, m.act.norm, hidden, gate.dtype, up.dtype); err != nil {
		return err
	}
	if err := m.decodeMatmulSwiglu(bc, plan, gate, up, m.act.norm, m.act.ffnGate, hidden, ffn); err != nil {
		return err
	}
	if err := m.decodeActGroup(bc, plan, m.act.ffnGate, ffn, down.dtype); err != nil {
		return err
	}
	// The projection that ends the sub-layer adds the residual itself.
	return m.decodeMatmulResidual(bc, plan, down, m.act.ffnGate, m.act.x, m.act.x, ffn, hidden)
}

// addMoEDecodeFFN builds one MoE sub-layer for a single token. The router picks
// cfg.ExpertUsedCount experts, the selected-expert kernels compute only those
// expert rows, the routing weights accumulate into the residual stream, and the
// shared expert adds its sigmoid-gated result. The grouped kernels stay on the
// prefill path: their grid is (experts, ffn) blocks, which would schedule every
// unselected expert row for one token.
func (m *Model) addMoEDecodeFFN(bc *planBuildContext, plan *hip.Plan, prefix string, postNorm weight) error {
	cfg := m.config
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
	// One selected-expert launch decodes the gate and the up matrix with the
	// same dtype instantiation; a mixed pair would need two grids per row.
	if gate.dtype != up.dtype {
		return fmt.Errorf("gpu: %s expert gate dtype %s differs from up dtype %s",
			prefix, gate.dtype, up.dtype)
	}
	if err := plan.AddRMSNorm(m.act.x, postNorm.buf, m.act.norm, hidden, cfg.RMSNormEps); err != nil {
		return err
	}
	if err := m.decodeActGroup(bc, plan, m.act.norm, hidden, router.dtype,
		sharedGate.dtype, sharedUp.dtype); err != nil {
		return err
	}
	// The router is one dense row over the experts; every MoE model in the
	// supported set stores it as F32, which keeps the per-row GEMV.
	if err := m.decodeMatmul(bc, plan, router, m.act.norm, m.act.moeLogits, hidden, experts); err != nil {
		return err
	}
	if m.moeDecodeUsesSelectedRoute() {
		// The selected-expert kernels read only the ids and weights, so the
		// one-row form skips the count memset and assignment atomics.
		if err := plan.AddMoERouteSelected(m.act.moeLogits, m.act.moeIDs,
			m.act.moeWeights, experts, used); err != nil {
			return err
		}
	} else if err := plan.AddMoERoute(m.act.moeLogits, m.act.moeIDs,
		m.act.moeWeights, m.act.moeCounts, m.act.moeAssignRows,
		m.act.moeAssignSlots, m.act.moeAssignWeights, 1, experts, used); err != nil {
		return err
	}
	if err := plan.AddMoEGateUpSelected(m.act.norm, m.act.moeIDs, gate.buf, up.buf,
		m.act.moeAct, hidden, ffn, 1, used, experts, gate.dtype); err != nil {
		return err
	}
	if err := plan.AddMoEDownSelected(m.act.moeAct, m.act.moeIDs, down.buf,
		m.act.moeOut, ffn, hidden, 1, used, experts, down.dtype); err != nil {
		return err
	}
	if err := plan.AddMoEReduceAdd(m.act.x, m.act.moeOut, m.act.moeWeights,
		hidden, 1, used); err != nil {
		return err
	}
	// The shared expert is a dense SwiGLU FFN over the same normalized row.
	if err := m.decodeMatmulSwiglu(bc, plan, sharedGate, sharedUp, m.act.norm,
		m.act.ffnGate, hidden, sharedFFN); err != nil {
		return err
	}
	if err := m.decodeMatmul(bc, plan, sharedDown, m.act.ffnGate, m.act.tmp,
		sharedFFN, hidden); err != nil {
		return err
	}
	return plan.AddMoESharedAdd(m.act.x, m.act.tmp, sharedGateVec.buf, m.act.norm,
		hidden, 1)
}
