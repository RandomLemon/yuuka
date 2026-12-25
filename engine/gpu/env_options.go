//go:build hip && linux

package gpu

import (
	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/internal/config"
)

// ApplyRuntimeEnvFromLookup parses the qwen4exp runtime environment once via
// lookup and merges it into opts and q4 using applyRuntimeEnv. It is used by
// OpenQwen4 and exposed for harnesses that want explicit lookup injection.
func ApplyRuntimeEnvFromLookup(opts *Options, q4 *Qwen4ExpOptions, lookup config.EnvGetter) error {
	env, err := config.ParseRuntimeEnv(lookup)
	if err != nil {
		return err
	}
	applyRuntimeEnv(opts, q4, env)
	return nil
}

// applyRuntimeEnv merges parsed environment overrides onto programmatic options.
// Precedence: boolean A/B opt-out flags OR together (env "1" turns an override on
// and never silently clears a programmatic true). Numeric overrides apply only
// when the programmatic field is 0 (explicit programmatic value wins).
func applyRuntimeEnv(opts *Options, q4 *Qwen4ExpOptions, env config.RuntimeEnv) {
	tuning := &q4.Tuning
	if env.PrefillRowLimit > 0 && tuning.Prefill.RowLimit == 0 {
		tuning.Prefill.RowLimit = env.PrefillRowLimit
	}
	if env.PrefillDenseTile != 0 && tuning.Prefill.DenseTile == 0 {
		tuning.Prefill.DenseTile = env.PrefillDenseTile
	}
	if env.PrefillDenseThreads != 0 && tuning.Prefill.DenseThreads == 0 {
		tuning.Prefill.DenseThreads = env.PrefillDenseThreads
	}
	if env.ReduceCombineBlock > 0 && tuning.HC.ReduceBlock == 0 {
		tuning.HC.ReduceBlock = env.ReduceCombineBlock
	}
	orTrue := func(dst *bool, src bool) {
		if src {
			*dst = true
		}
	}
	orTrue(&tuning.Prefill.DisableTailFast, env.DisablePrefillTailFast)
	orTrue(&tuning.MoE.DisableSharedExpertOverlap, env.DisableSharedExpertOverlap)
	orTrue(&tuning.Prefill.DisablePairWide, env.DisablePrefillPairWide)
	orTrue(&tuning.MoE.DisableMoEOutF16, env.DisablePrefillMoEOutF16)
	orTrue(&tuning.Attention.DisablePipeline, env.DisablePrefillQSAPipeline)
	orTrue(&tuning.Attention.DisableDenseSplit, env.DisablePrefillQSADenseSplit)
	orTrue(&tuning.Prefill.DisableGDNRowSplit, env.DisablePrefillGDNRowSplit)
	orTrue(&tuning.HC.DisableMixRetile, env.DisablePrefillHCMixRetile)
	orTrue(&tuning.Prefill.DisableDensePrefetch, env.DisablePrefillDensePrefetch)
	orTrue(&tuning.MoE.DisableF16Wide, env.DisableMoEF16Wide)
	orTrue(&tuning.HC.DisableCombineNorm, env.DisablePrefillHCCombineNorm)
	orTrue(&tuning.Prefill.DisableW8A8, env.DisablePrefillW8A8)
	orTrue(&tuning.Attention.DisableFusion, env.DisablePrefillAttentionFusion)
	orTrue(&tuning.MoE.DisableSharedExpertFusion, env.DisablePrefillSharedExpertFusion)
	orTrue(&tuning.MoE.DisableTiles, env.DisableMoETiles)
	orTrue(&tuning.MoE.DisableRouterTile, env.DisableRouterTile)
	orTrue(&tuning.HC.DisableQ8, env.DisablePrefillHCQ8)
	orTrue(&tuning.Prefill.DisableDenseF16, env.DisablePrefillDenseF16)
	orTrue(&tuning.MoE.DisablePrefillF16, env.DisableMoEPrefillF16)
	orTrue(&tuning.Prefill.DisableSSMConv, env.DisablePrefillSSMConv)
	orTrue(&tuning.HC.DisableReduceCombine, env.DisablePrefillReduceCombine)
	orTrue(&tuning.Attention.DisablePacked, env.DisableQSAPacked)
	orTrue(&tuning.Prefill.DisableVerifyStreaming, env.DisableVerifyStreaming)
	orTrue(&tuning.MoE.F16ReferenceRoute, env.MoEF16ReferenceRoute)
	orTrue(&tuning.HC.NormBF16, env.HCNormBF16)
	orTrue(&q4.MTPAdaptiveDepth, env.MTPAdaptiveDepth)
	orTrue(&tuning.Prefill.DisableDenseLargeRaster, env.DisableDenseLargeRaster)
	orTrue(&tuning.Prefill.DisableGDNRowPair, env.DisableGDNRowPair)
	orTrue(&tuning.HC.CombineNormReRead, env.HCCombineNormReRead)
	orTrue(&tuning.HC.ReduceRestage, env.ReduceCombineRestage)
	if !env.HCRestageRecon {
		tuning.HC.DisableRecon = true
	}
	orTrue(&tuning.MTP.Profile, env.MTPProfile)
	if env.F32RouterOrder != 0 && tuning.MoE.RouterOrder == 0 {
		tuning.MoE.RouterOrder = env.F32RouterOrder
	}
	if env.MMQDirectTileJ != 0 && tuning.Prefill.MMQDirectTileJ == 0 {
		tuning.Prefill.MMQDirectTileJ = env.MMQDirectTileJ
	}
}

// EffectiveConfig returns a non-sensitive summary of effective qwen4exp HIP
// model settings for serving health/metrics reporting. env_overrides lists
// only environment variable names (never values or host paths).
func (m *Qwen4Model) EffectiveConfig() map[string]any {
	return map[string]any{
		"engine_backend":      "hip",
		"abi":                 hip.RequiredABI,
		"graph":               m.opts.EnableGraph,
		"prefill_chunk_rows":  m.prefillRows,
		"prefill_row_limit":   m.prefillRowLimit(),
		"prefill_fast":        m.opts.PrefillFastNumerics,
		"reencode_prefill_q8": m.opts.ReencodePrefillQ8,
		"packed_hc_down":      len(m.packedHCDown) > 0,
		"kv_format":           m.kvType.String(),
		"indexer_kv_format":   m.idxType.String(),
		"mtp_available":       m.HasMTP(),
		"env_overrides":       append([]string(nil), m.runtimeEnv.AppliedEnv...),
	}
}
