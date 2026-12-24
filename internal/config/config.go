// Package config centralizes runtime environment variable parsing and
// configuration policy shared by model construction, CLI, and server.
// It is pure Go and has no HIP or cgo dependency.
package config

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
)

// EnvGetter retrieves an environment variable value and whether it is set.
// os.LookupEnv satisfies this signature directly; tests can inject a map lookup
// so parsing never depends on process-global state.
type EnvGetter func(string) (string, bool)

// OSLookup is the production EnvGetter backed by os.LookupEnv.
func OSLookup(name string) (string, bool) { return os.LookupEnv(name) }

// RuntimeEnv holds every runtime environment override recognized by the Go
// model runtime (parsed once at model Open). Booleans use exact "1" true
// semantics except the default-on HCRestageRecon flag ("0" disables, "1"
// enables). Invalid positive-integer or restricted-value variables are errors.
type RuntimeEnv struct {
	// PrefillRowLimit overrides qwen4exp prefill row cap when > 0 (0 = unset).
	PrefillRowLimit            int
	DisableSharedExpertOverlap bool
	DisablePrefillPairWide     bool
	DisablePrefillMoEOutF16    bool
	DisablePrefillTailFast     bool

	DisablePrefillQSAPipeline        bool
	DisablePrefillQSADenseSplit      bool
	DisablePrefillGDNRowSplit        bool
	DisablePrefillHCMixRetile        bool
	DisablePrefillDensePrefetch      bool
	DisableMoEF16Wide                bool
	DisablePrefillHCCombineNorm      bool
	DisablePrefillW8A8               bool
	DisablePrefillAttentionFusion    bool
	DisablePrefillSharedExpertFusion bool
	DisableMoETiles                  bool
	DisableRouterTile                bool
	DisablePrefillHCQ8               bool
	DisablePrefillDenseF16           bool
	DisableMoEPrefillF16             bool
	DisablePrefillSSMConv            bool
	DisablePrefillReduceCombine      bool
	DisableQSAPacked                 bool
	DisableVerifyStreaming           bool
	MoEF16ReferenceRoute             bool
	HCNormBF16                       bool
	MTPAdaptiveDepth                 bool
	// MTPProfile enables per-phase MTP profile printing (exact "1" only).
	MTPProfile bool

	// HCCombineNormReRead selects HCReReadRow instead of HCStageRowLDS for the
	// fused HC write/combine/norm Q8 kernel (YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE=1).
	HCCombineNormReRead bool
	// ReduceCombineRestage selects HCReReadRow for the fused reduce/combine pass.
	ReduceCombineRestage bool
	// HCRestageRecon enables HC norm reconstruction (default true; env "0" disables).
	HCRestageRecon bool
	// ReduceCombineBlock caps fused reduce/combine row block size (0 = default tile).
	ReduceCombineBlock int
	// PrefillDenseTile and PrefillDenseThreads override wide F16 dense tile params
	// (0 = model default).
	PrefillDenseTile    int
	PrefillDenseThreads int

	// Migrated Step 4.3 settings (formerly read by C launchers/bridge):
	// DisableDenseLargeRaster keeps the four-block dense raster cap.
	DisableDenseLargeRaster bool
	// DisableGDNRowPair disables the K4 row-pair depthwise convolution path.
	DisableGDNRowPair bool
	// F32RouterOrder: 0 measured default, 1 force row-major grid, 2 force col-major.
	F32RouterOrder int
	// MMQDirectTileJ: 0 auto measured policy, or explicit 32/64 token tile.
	MMQDirectTileJ int

	// AppliedEnv lists sorted names of runtime env vars explicitly set to a
	// non-empty value in the environment snapshot. Names only (no values), safe
	// for health/metrics diagnostics.
	AppliedEnv []string
}

func parsePositiveInt(name, value string) (int, error) {
	n, err := strconv.Atoi(value)
	if err != nil || n <= 0 {
		return 0, fmt.Errorf("%s=%q is not a positive integer count", name, value)
	}
	return n, nil
}

type envSpec struct {
	name  string
	apply func(out *RuntimeEnv, value string) error
}

// extraSpecsMigrated holds the four migrated Step 4.3 specs; merged into
// runtimeSpecs in sorted order by sortedRuntimeSpecs below.
var rawEnvSpecs = []envSpec{
	{
		name: "YUUKA_QWEN4_DENSE_THREADS",
		apply: func(out *RuntimeEnv, value string) error {
			if value == "0" {
				out.PrefillDenseThreads = 0
				return nil
			}
			n, err := parsePositiveInt("YUUKA_QWEN4_DENSE_THREADS", value)
			if err != nil {
				return err
			}
			if n != 256 && n != 512 {
				return fmt.Errorf("YUUKA_QWEN4_DENSE_THREADS=%q: must be 0, 256, or 512", value)
			}
			out.PrefillDenseThreads = n
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DENSE_TILE",
		apply: func(out *RuntimeEnv, value string) error {
			if value == "0" {
				out.PrefillDenseTile = 0
				return nil
			}
			n, err := parsePositiveInt("YUUKA_QWEN4_DENSE_TILE", value)
			if err != nil {
				return err
			}
			if n != 128 && n != 256 {
				return fmt.Errorf("YUUKA_QWEN4_DENSE_TILE=%q: must be 0, 128, or 256", value)
			}
			out.PrefillDenseTile = n
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DISABLE_DENSE_F16",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillDenseF16 = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DISABLE_HC_Q8",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillHCQ8 = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DISABLE_MOE_F16",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisableMoEPrefillF16 = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DISABLE_QSA_PACKED",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisableQSAPacked = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DISABLE_REDUCE_COMBINE",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillReduceCombine = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DISABLE_SSM_CONV",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillSSMConv = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_DISABLE_VERIFY_STREAMING",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisableVerifyStreaming = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE",
		apply: func(out *RuntimeEnv, value string) error {
			out.HCCombineNormReRead = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_HC_NORM_BF16",
		apply: func(out *RuntimeEnv, value string) error {
			out.HCNormBF16 = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_HC_RECON",
		apply: func(out *RuntimeEnv, value string) error {
			switch value {
			case "", "1":
				out.HCRestageRecon = true
			case "0":
				out.HCRestageRecon = false
			default:
				return fmt.Errorf("YUUKA_QWEN4_HC_RECON=%q: expected \"0\" or \"1\"", value)
			}
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_MOE_F16_REFERENCE",
		apply: func(out *RuntimeEnv, value string) error {
			out.MoEF16ReferenceRoute = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_MTP_ADAPTIVE",
		apply: func(out *RuntimeEnv, value string) error {
			out.MTPAdaptiveDepth = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_MTP_PROFILE",
		apply: func(out *RuntimeEnv, value string) error {
			out.MTPProfile = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_ATTENTION_FUSION",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillAttentionFusion = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_DENSE_PREFETCH",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillDensePrefetch = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_GDN_ROWSPLIT",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillGDNRowSplit = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_HC_COMBINE_NORM",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillHCCombineNorm = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_HC_MIX_RETILE",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillHCMixRetile = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_MOE_F16_WIDE",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisableMoEF16Wide = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_MOE_OUT_F16",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillMoEOutF16 = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_MOE_TILES",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisableMoETiles = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillPairWide = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_PREFILL_TAIL_FAST",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillTailFast = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_QSA_DENSE_SPLIT",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillQSADenseSplit = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_QSA_PIPELINE",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillQSAPipeline = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_ROUTER_TILE",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisableRouterTile = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillSharedExpertFusion = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisableSharedExpertOverlap = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_NO_W8A8",
		apply: func(out *RuntimeEnv, value string) error {
			out.DisablePrefillW8A8 = value == "1"
			return nil
		},
	},
	{
		name: "YUUKA_QWEN4_PREFILL_ROW_LIMIT",
		apply: func(out *RuntimeEnv, value string) error {
			n, err := parsePositiveInt("YUUKA_QWEN4_PREFILL_ROW_LIMIT", value)
			out.PrefillRowLimit = n
			return err
		},
	},
	{
		name: "YUUKA_QWEN4_REDUCE_COMBINE_BLOCK",
		apply: func(out *RuntimeEnv, value string) error {
			n, err := parsePositiveInt("YUUKA_QWEN4_REDUCE_COMBINE_BLOCK", value)
			out.ReduceCombineBlock = n
			return err
		},
	},
	{
		name: "YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE",
		apply: func(out *RuntimeEnv, value string) error {
			out.ReduceCombineRestage = value == "1"
			return nil
		},
	},
}

var runtimeSpecs []envSpec

func init() {
	rawEnvSpecs = append(rawEnvSpecs,
		envSpec{name: "YUUKA_F32_ROUTER_ROWMAJOR", apply: func(out *RuntimeEnv, value string) error {
			switch value {
			case "":
				out.F32RouterOrder = 0
			case "1":
				out.F32RouterOrder = 1
			case "0":
				out.F32RouterOrder = 2
			default:
				return fmt.Errorf("YUUKA_F32_ROUTER_ROWMAJOR=%q: expected \"0\", \"1\", or unset", value)
			}
			return nil
		}},
		envSpec{name: "YUUKA_GDN_ROW_PAIR", apply: func(out *RuntimeEnv, value string) error {
			switch value {
			case "", "1":
				out.DisableGDNRowPair = false
			case "0":
				out.DisableGDNRowPair = true
			default:
				return fmt.Errorf("YUUKA_GDN_ROW_PAIR=%q: expected \"0\" or \"1\"", value)
			}
			return nil
		}},
		envSpec{name: "YUUKA_MMQ_DIRECT_J", apply: func(out *RuntimeEnv, value string) error {
			switch value {
			case "", "0":
				out.MMQDirectTileJ = 0
			case "32":
				out.MMQDirectTileJ = 32
			case "64":
				out.MMQDirectTileJ = 64
			default:
				return fmt.Errorf("YUUKA_MMQ_DIRECT_J=%q: expected 32, 64, or unset/0", value)
			}
			return nil
		}},
		envSpec{name: "YUUKA_QWEN4_NO_DENSE_LARGE_RASTER", apply: func(out *RuntimeEnv, value string) error {
			out.DisableDenseLargeRaster = value == "1"
			return nil
		}},
	)
	slices.SortFunc(rawEnvSpecs, func(a, b envSpec) int { return strings.Compare(a.name, b.name) })
	runtimeSpecs = append([]envSpec(nil), rawEnvSpecs...)
}

// CEnvNames returns environment variables still read directly by C++/HIP
// kernel or bridge production code. Step 4.3 migrated all four legacy C envs
// into RuntimeEnv, so this list is now empty; the name is retained for callers
// and tests that verify no C-side env reads remain.
func CEnvNames() []string {
	return nil
}

// testOnlyQwen4EnvNames is the explicit catalog of YUUKA_QWEN4_* variables read
// only by test/benchmark harness code (never by model Open). YUUKA_TEST_*
// variables are test-only by naming convention as well.
var testOnlyQwen4EnvNames = []string{
	"YUUKA_QWEN4_COUNTS_DIR",
	"YUUKA_QWEN4_DUMP_DENSE_TENSOR",
	"YUUKA_QWEN4_DUMP_DIR",
	"YUUKA_QWEN4_DUMP_MOE_LAYER",
	"YUUKA_QWEN4_ENABLE_GRAPH",
	"YUUKA_QWEN4_EXPERT_ROUTE",
	"YUUKA_QWEN4_FAST_NUMERICS",
	"YUUKA_QWEN4_HC_DETAIL",
	"YUUKA_QWEN4_MOE_DIAG",
	"YUUKA_QWEN4_MOE_VERIFY_SELECTED",
	"YUUKA_QWEN4_MTP_CHUNK",
	"YUUKA_QWEN4_MTP_DECODE",
	"YUUKA_QWEN4_MTP_DRAFT",
	"YUUKA_QWEN4_MTP_PROMPT",
	"YUUKA_QWEN4_MTP_TOKENS",
	"YUUKA_QWEN4_NO_PAIR_FUSION",
	"YUUKA_QWEN4_PACKED_HC_DOWN",
	"YUUKA_QWEN4_PROFILE_PREFIX",
	"YUUKA_QWEN4_PROFILE_ROWS",
	"YUUKA_QWEN4_PROFILE_TOKENS",
	"YUUKA_QWEN4_SERVING_CONCURRENCY",
	"YUUKA_QWEN4_SERVING_DECODE",
	"YUUKA_QWEN4_SERVING_EXACT",
	"YUUKA_QWEN4_SERVING_GRAPH",
	"YUUKA_QWEN4_SERVING_MTP",
	"YUUKA_QWEN4_SERVING_PREFIX",
	"YUUKA_QWEN4_SERVING_PROMPT",
	"YUUKA_QWEN4_SERVING_REQUESTS",
}

// RuntimeEnvNames returns the sorted list of runtime-accepted qwen4exp env names.
func RuntimeEnvNames() []string {
	out := make([]string, 0, len(runtimeSpecs))
	for _, s := range runtimeSpecs {
		out = append(out, s.name)
	}
	return out
}

// TestOnlyEnvNames returns a copy of the sorted harness-only YUUKA_QWEN4_* list.
func TestOnlyEnvNames() []string {
	return append([]string(nil), testOnlyQwen4EnvNames...)
}

// IsTestOnlyEnvName reports whether name is classified as harness-only (either
// YUUKA_TEST_* or a catalogued YUUKA_QWEN4_* benchmark/diagnostic variable).
func IsTestOnlyEnvName(name string) bool {
	if strings.HasPrefix(name, "YUUKA_TEST_") {
		return true
	}
	for _, n := range testOnlyQwen4EnvNames {
		if n == name {
			return true
		}
	}
	return false
}

// ParseRuntimeEnv parses the runtime qwen4exp environment snapshot using getenv
// exactly once per recognized variable. Only exact "1" enables boolean opt-outs;
// invalid positive-integer or restricted-value variables return a named error.
func ParseRuntimeEnv(getenv EnvGetter) (RuntimeEnv, error) {
	out := RuntimeEnv{HCRestageRecon: true}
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
