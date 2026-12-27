// Package config centralizes production runtime environment parsing and
// environment-variable classification shared by model construction, CLI, and
// server. It is pure Go and has no HIP or cgo dependency.
package config

import (
	"os"
	"slices"
	"strings"
)

// EnvGetter retrieves an environment variable value and whether it is set.
// os.LookupEnv satisfies this signature directly; tests can inject a map lookup
// so parsing never depends on process-global state.
type EnvGetter func(name string) (string, bool)

// OSLookup is the production EnvGetter backed by os.LookupEnv.
func OSLookup(name string) (string, bool) { return os.LookupEnv(name) }

// EnvClass identifies the single owner of a recognized environment variable.
// Production runtime variables are parsed at model open; test-only variables
// are read only by benchmark/diagnostic harness code; C-side variables would be
// read by native launcher code (currently none).
type EnvClass string

const (
	// EnvClassProduction is a runtime variable parsed by ParseRuntimeEnv.
	EnvClassProduction EnvClass = "production"
	// EnvClassTestOnly is a benchmark or diagnostic variable never read at
	// model open in production builds.
	EnvClassTestOnly EnvClass = "test-only"
	// EnvClassC marks a variable read by native C++/HIP code.
	EnvClassC EnvClass = "c-side"
)

// RuntimeEnv holds the production runtime environment overrides recognized at
// model open. Measurement and A/B route overrides moved to the programmatic
// Qwen4ExpOptions.Tuning structures and are no longer read from process env in
// production binaries.
type RuntimeEnv struct {
	// MTPAdaptiveDepth enables acceptance-adaptive MTP draft depth (exact "1").
	MTPAdaptiveDepth bool

	// AppliedEnv lists sorted names of production runtime vars explicitly set
	// to a non-empty value in the environment snapshot. Names only (no values),
	// safe for health/metrics diagnostics.
	AppliedEnv []string
}

type envSpec struct {
	name  string
	apply func(out *RuntimeEnv, value string) error
}

var runtimeSpecs = []envSpec{
	{
		name: "YUUKA_QWEN4_MTP_ADAPTIVE",
		apply: func(out *RuntimeEnv, value string) error {
			out.MTPAdaptiveDepth = value == "1"
			return nil
		},
	},
}

// CEnvNames returns environment variables still read directly by C++/HIP
// kernel or bridge production code. All legacy C envs moved into Go options;
// the list stays empty and is retained for the kernelpolicy tests.
func CEnvNames() []string {
	return nil
}

// testOnlyQwen4EnvNames is the explicit catalog of variables read only by
// test/benchmark harness code and never by production model Open. It includes
// the retired measurement/A-B runtime variables (now tuning-option harness
// inputs) and the diagnostic variables. YUUKA_TEST_* variables are test-only by
// naming convention as well.
var testOnlyQwen4EnvNames = []string{
	"YUUKA_F32_ROUTER_ROWMAJOR",
	"YUUKA_GDN_ROW_PAIR",
	"YUUKA_MMQ_DIRECT_J",
	"YUUKA_QWEN4_COUNTS_DIR",
	"YUUKA_QWEN4_DENSE_THREADS",
	"YUUKA_QWEN4_DENSE_TILE",
	"YUUKA_QWEN4_DISABLE_DENSE_F16",
	"YUUKA_QWEN4_DISABLE_HC_Q8",
	"YUUKA_QWEN4_DISABLE_MOE_F16",
	"YUUKA_QWEN4_DISABLE_QSA_PACKED",
	"YUUKA_QWEN4_DISABLE_REDUCE_COMBINE",
	"YUUKA_QWEN4_DISABLE_SSM_CONV",
	"YUUKA_QWEN4_DISABLE_VERIFY_STREAMING",
	"YUUKA_QWEN4_DUMP_DENSE_TENSOR",
	"YUUKA_QWEN4_DUMP_DIR",
	"YUUKA_QWEN4_DUMP_MOE_LAYER",
	"YUUKA_QWEN4_ENABLE_GRAPH",
	"YUUKA_QWEN4_EXPERT_ROUTE",
	"YUUKA_QWEN4_FAST_NUMERICS",
	"YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE",
	"YUUKA_QWEN4_HC_DETAIL",
	"YUUKA_QWEN4_HC_MIX_TILE_ROWS",
	"YUUKA_QWEN4_HC_NORM_BF16",
	"YUUKA_QWEN4_HC_RECON",
	"YUUKA_QWEN4_MOE_DIAG",
	"YUUKA_QWEN4_MOE_F16_REFERENCE",
	"YUUKA_QWEN4_MOE_VERIFY_SELECTED",
	"YUUKA_QWEN4_MTP_CHUNK",
	"YUUKA_QWEN4_MTP_DECODE",
	"YUUKA_QWEN4_MTP_DRAFT",
	"YUUKA_QWEN4_MTP_PROFILE",
	"YUUKA_QWEN4_MTP_PROMPT",
	"YUUKA_QWEN4_MTP_TOKENS",
	"YUUKA_QWEN4_NO_ATTENTION_FUSION",
	"YUUKA_QWEN4_NO_DENSE_LARGE_RASTER",
	"YUUKA_QWEN4_NO_DENSE_PREFETCH",
	"YUUKA_QWEN4_NO_GDN_ROWSPLIT",
	"YUUKA_QWEN4_NO_HC_COMBINE_NORM",
	"YUUKA_QWEN4_NO_HC_MIX_RETILE",
	"YUUKA_QWEN4_NO_MOE_F16_WIDE",
	"YUUKA_QWEN4_NO_MOE_OUT_F16",
	"YUUKA_QWEN4_NO_MOE_TILES",
	"YUUKA_QWEN4_NO_PAIR_FUSION",
	"YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE",
	"YUUKA_QWEN4_NO_PREFILL_TAIL_FAST",
	"YUUKA_QWEN4_NO_QSA_DENSE_SPLIT",
	"YUUKA_QWEN4_NO_QSA_PIPELINE",
	"YUUKA_QWEN4_NO_ROUTER_TILE",
	"YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION",
	"YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP",
	"YUUKA_QWEN4_NO_W8A8",
	"YUUKA_QWEN4_PACKED_HC_DOWN",
	"YUUKA_QWEN4_PREFILL_ROW_LIMIT",
	"YUUKA_QWEN4_PROFILE_PREFIX",
	"YUUKA_QWEN4_PROFILE_ROWS",
	"YUUKA_QWEN4_PROFILE_TOKENS",
	"YUUKA_QWEN4_REDUCE_COMBINE_BLOCK",
	"YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE",
	"YUUKA_QWEN4_SERVING_CONCURRENCY",
	"YUUKA_QWEN4_SERVING_DECODE",
	"YUUKA_QWEN4_SERVING_EXACT",
	"YUUKA_QWEN4_SERVING_GRAPH",
	"YUUKA_QWEN4_SERVING_MTP",
	"YUUKA_QWEN4_SERVING_PREFIX",
	"YUUKA_QWEN4_SERVING_PROMPT",
	"YUUKA_QWEN4_SERVING_REQUESTS",
}

// RuntimeEnvNames returns the sorted list of production runtime env names
// parsed at model open.
func RuntimeEnvNames() []string {
	out := make([]string, 0, len(runtimeSpecs))
	for _, s := range runtimeSpecs {
		out = append(out, s.name)
	}
	slices.Sort(out)
	return out
}

// TestOnlyEnvNames returns a copy of the sorted harness-only env list.
func TestOnlyEnvNames() []string {
	return append([]string(nil), testOnlyQwen4EnvNames...)
}

// IsTestOnlyEnvName reports whether name is classified as harness-only (either
// YUUKA_TEST_* or a catalogued benchmark/diagnostic variable).
func IsTestOnlyEnvName(name string) bool {
	if strings.HasPrefix(name, "YUUKA_TEST_") {
		return true
	}
	return slices.Contains(testOnlyQwen4EnvNames, name)
}

// ClassifyEnv returns the single classification of a recognized environment
// variable name, or ok=false when the name is unknown. Test-only variables
// include all YUUKA_TEST_* names by convention.
func ClassifyEnv(name string) (class EnvClass, ok bool) {
	if slices.Contains(runtimeSpecsNameList(), name) {
		return EnvClassProduction, true
	}
	if slices.Contains(CEnvNames(), name) {
		return EnvClassC, true
	}
	if IsTestOnlyEnvName(name) {
		return EnvClassTestOnly, true
	}
	return "", false
}

func runtimeSpecsNameList() []string {
	out := make([]string, 0, len(runtimeSpecs))
	for _, s := range runtimeSpecs {
		out = append(out, s.name)
	}
	return out
}

// ParseRuntimeEnv parses the production runtime environment snapshot using
// getenv exactly once per recognized variable. Only exact "1" enables the
// boolean production override; retired measurement variables are ignored.
func ParseRuntimeEnv(getenv EnvGetter) (RuntimeEnv, error) {
	var out RuntimeEnv
	if getenv == nil {
		getenv = OSLookup
	}
	for _, spec := range runtimeSpecs {
		value, ok := getenv(spec.name)
		if !ok {
			continue
		}
		if value != "" {
			out.AppliedEnv = append(out.AppliedEnv, spec.name)
		}
		if err := spec.apply(&out, value); err != nil {
			return RuntimeEnv{}, err
		}
	}
	return out, nil
}
