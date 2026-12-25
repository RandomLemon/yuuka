//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/internal/config"
)

// ApplyRuntimeEnvFromLookup parses the qwen4exp runtime environment once via
// lookup and merges it into opts and q4 using applyRuntimeEnv. It is used by
// OpenQwen4 and exposed for harnesses that want explicit lookup injection.
func ApplyRuntimeEnvFromLookup(opts *core.Options, q4 *Qwen4ExpOptions, lookup config.EnvGetter) error {
	env, err := config.ParseRuntimeEnv(lookup)
	if err != nil {
		return err
	}
	applyRuntimeEnv(opts, q4, env)
	return nil
}

// applyRuntimeEnv merges the production runtime environment override onto
// programmatic options. Boolean overrides OR together: env "1" enables the
// option and never silently clears a programmatic true.
func applyRuntimeEnv(_ *core.Options, q4 *Qwen4ExpOptions, env config.RuntimeEnv) {
	if env.MTPAdaptiveDepth {
		q4.MTPAdaptiveDepth = true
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
