//go:build hip && linux

package gpu

import (
	"fmt"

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
	if env.PrefillRowLimit > 0 && q4.PrefillRowLimit == 0 {
		q4.PrefillRowLimit = env.PrefillRowLimit
	}
	if env.PrefillDenseTile != 0 && q4.PrefillDenseTile == 0 {
		q4.PrefillDenseTile = env.PrefillDenseTile
	}
	if env.PrefillDenseThreads != 0 && q4.PrefillDenseThreads == 0 {
		q4.PrefillDenseThreads = env.PrefillDenseThreads
	}
	orTrue := func(dst *bool, src bool) {
		if src {
			*dst = true
		}
	}
	orTrue(&q4.DisablePrefillTailFast, env.DisablePrefillTailFast)
	orTrue(&q4.DisablePrefillSharedExpertOverlap, env.DisableSharedExpertOverlap)
	orTrue(&q4.DisablePrefillPairWide, env.DisablePrefillPairWide)
	orTrue(&q4.DisablePrefillMoEOutF16, env.DisablePrefillMoEOutF16)
	orTrue(&q4.DisablePrefillQSAPipeline, env.DisablePrefillQSAPipeline)
	orTrue(&q4.DisablePrefillQSADenseSplit, env.DisablePrefillQSADenseSplit)
	orTrue(&q4.DisablePrefillGDNRowSplit, env.DisablePrefillGDNRowSplit)
	orTrue(&q4.DisablePrefillHCMixRetile, env.DisablePrefillHCMixRetile)
	orTrue(&q4.DisablePrefillDensePrefetch, env.DisablePrefillDensePrefetch)
	orTrue(&q4.DisableMoEF16Wide, env.DisableMoEF16Wide)
	orTrue(&q4.DisablePrefillHCCombineNorm, env.DisablePrefillHCCombineNorm)
	orTrue(&q4.DisablePrefillW8A8, env.DisablePrefillW8A8)
	orTrue(&q4.DisablePrefillAttentionFusion, env.DisablePrefillAttentionFusion)
	orTrue(&q4.DisablePrefillSharedExpertFusion, env.DisablePrefillSharedExpertFusion)
	orTrue(&q4.DisableMoETiles, env.DisableMoETiles)
	orTrue(&q4.DisableRouterTile, env.DisableRouterTile)
	orTrue(&q4.DisablePrefillHCQ8, env.DisablePrefillHCQ8)
	orTrue(&q4.DisablePrefillDenseF16, env.DisablePrefillDenseF16)
	orTrue(&q4.DisableMoEPrefillF16, env.DisableMoEPrefillF16)
	orTrue(&q4.DisablePrefillSSMConv, env.DisablePrefillSSMConv)
	orTrue(&q4.DisablePrefillReduceCombine, env.DisablePrefillReduceCombine)
	orTrue(&q4.DisableQSAPacked, env.DisableQSAPacked)
	orTrue(&q4.DisableVerifyStreaming, env.DisableVerifyStreaming)
	orTrue(&q4.MoEF16ReferenceRoute, env.MoEF16ReferenceRoute)
	orTrue(&q4.HCNormBF16, env.HCNormBF16)
	orTrue(&q4.MTPAdaptiveDepth, env.MTPAdaptiveDepth)
	orTrue(&q4.DisableDenseLargeRaster, env.DisableDenseLargeRaster)
	orTrue(&q4.DisableGDNRowPair, env.DisableGDNRowPair)
	if env.F32RouterOrder != 0 && q4.F32RouterOrder == 0 {
		q4.F32RouterOrder = env.F32RouterOrder
	}
	if env.MMQDirectTileJ != 0 && q4.MMQDirectTileJ == 0 {
		q4.MMQDirectTileJ = env.MMQDirectTileJ
	}
}

// Validate checks Qwen4ExpOptions mutual-exclusion rules and enum-like numeric
// domains against the base Options, returning a descriptive error on invalid
// combinations. OpenQwen4 calls this after merging runtime env overrides so
// both programmatic and env-derived contradictions fail at model Open.
func (q Qwen4ExpOptions) Validate(opts Options) error {
	if q.PrefillExpertRoute != hip.MoEPrefillRouteAuto &&
		(opts.ForceMoEQ8 || q.ForceMoEF32Grouped) {
		return fmt.Errorf("gpu: PrefillExpertRoute %s cannot be combined with ForceMoEQ8 or ForceMoEF32Grouped",
			q.PrefillExpertRoute)
	}
	if q.PackedHCDown && q.DisablePackedHCDown {
		return fmt.Errorf("gpu: packed HC down cannot be both required and disabled")
	}
	if q.MoEVerifySelected && q.DisableMoEVerifySelected {
		return fmt.Errorf("gpu: MoEVerifySelected and DisableMoEVerifySelected cannot both be true")
	}
	switch q.PrefillDenseTile {
	case 0, 128, 256:
	default:
		return fmt.Errorf("gpu: PrefillDenseTile must be 0, 128, or 256, got %d", q.PrefillDenseTile)
	}
	switch q.PrefillDenseThreads {
	case 0, 256, 512:
	default:
		return fmt.Errorf("gpu: PrefillDenseThreads must be 0, 256, or 512, got %d", q.PrefillDenseThreads)
	}
	if q.PrefillRowLimit < 0 {
		return fmt.Errorf("gpu: PrefillRowLimit must not be negative, got %d", q.PrefillRowLimit)
	}
	if q.F32RouterOrder < 0 || q.F32RouterOrder > 2 {
		return fmt.Errorf("gpu: F32RouterOrder must be 0, 1, or 2, got %d", q.F32RouterOrder)
	}
	if q.MMQDirectTileJ != 0 && q.MMQDirectTileJ != 32 && q.MMQDirectTileJ != 64 {
		return fmt.Errorf("gpu: MMQDirectTileJ must be 0, 32, or 64, got %d", q.MMQDirectTileJ)
	}
	if q.MMQDirectSwizzle < 0 || q.MMQDirectSwizzle > 2 {
		return fmt.Errorf("gpu: MMQDirectSwizzle must be 0, 1, or 2, got %d", q.MMQDirectSwizzle)
	}
	if q.MoEMMQDirectAllSchedule < 0 || q.MoEMMQDirectAllSchedule > 2 {
		return fmt.Errorf("gpu: MoEMMQDirectAllSchedule must be 0, 1, or 2, got %d", q.MoEMMQDirectAllSchedule)
	}
	return nil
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
