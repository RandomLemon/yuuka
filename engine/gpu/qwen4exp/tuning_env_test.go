//go:build hip && linux

package qwen4exp

import (
	"fmt"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"strconv"

	"github.com/yuuka-ai/yuuka/internal/config"
)

// applyTuningEnvForTest is the test/benchmark-only reader for retired
// measurement environment variables. Production model Open never calls it: it
// exists so benchmark harnesses can keep their legacy env interface while
// populating the grouped Qwen4TuningOptions explicitly.
func applyTuningEnvForTest(opts *core.Options, q4 *Qwen4ExpOptions, lookup config.EnvGetter) error {
	if lookup == nil {
		lookup = config.OSLookup
	}
	if err := ApplyRuntimeEnvFromLookup(opts, q4, lookup); err != nil {
		return err
	}
	tuning := &q4.Tuning
	value := func(name string) (string, bool) { return lookup(name) }
	orBool := func(name string, dst *bool) {
		if v, ok := value(name); ok && v == "1" {
			*dst = true
		}
	}
	positiveInt := func(name string) (int, bool, error) {
		v, ok := value(name)
		if !ok {
			return 0, false, nil
		}
		n, err := strconv.Atoi(v)
		if err != nil || n <= 0 {
			return 0, true, fmt.Errorf("%s=%q is not a positive integer count", name, v)
		}
		return n, true, nil
	}

	if n, ok, err := positiveInt("YUUKA_QWEN4_PREFILL_ROW_LIMIT"); err != nil {
		return err
	} else if ok && tuning.Prefill.RowLimit == 0 {
		tuning.Prefill.RowLimit = n
	}
	if v, ok := value("YUUKA_QWEN4_DENSE_TILE"); ok {
		switch v {
		case "0":
		case "128", "256":
			n, _ := strconv.Atoi(v)
			if tuning.Prefill.DenseTile == 0 {
				tuning.Prefill.DenseTile = n
			}
		default:
			return fmt.Errorf("YUUKA_QWEN4_DENSE_TILE=%q: must be 0, 128, or 256", v)
		}
	}
	if v, ok := value("YUUKA_QWEN4_DENSE_THREADS"); ok {
		switch v {
		case "0":
		case "256", "512":
			n, _ := strconv.Atoi(v)
			if tuning.Prefill.DenseThreads == 0 {
				tuning.Prefill.DenseThreads = n
			}
		default:
			return fmt.Errorf("YUUKA_QWEN4_DENSE_THREADS=%q: must be 0, 256, or 512", v)
		}
	}
	if n, ok, err := positiveInt("YUUKA_QWEN4_HC_MIX_TILE_ROWS"); err != nil {
		return err
	} else if ok && tuning.HC.MixTileRows == 0 {
		tuning.HC.MixTileRows = n
	}
	if n, ok, err := positiveInt("YUUKA_QWEN4_REDUCE_COMBINE_BLOCK"); err != nil {
		return err
	} else if ok && tuning.HC.ReduceBlock == 0 {
		tuning.HC.ReduceBlock = n
	}

	orBool("YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP", &tuning.MoE.DisableSharedExpertOverlap)
	orBool("YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE", &tuning.Prefill.DisablePairWide)
	orBool("YUUKA_QWEN4_NO_MOE_OUT_F16", &tuning.MoE.DisableMoEOutF16)
	orBool("YUUKA_QWEN4_NO_PREFILL_TAIL_FAST", &tuning.Prefill.DisableTailFast)
	orBool("YUUKA_QWEN4_NO_QSA_PIPELINE", &tuning.Attention.DisablePipeline)
	orBool("YUUKA_QWEN4_NO_QSA_DENSE_SPLIT", &tuning.Attention.DisableDenseSplit)
	orBool("YUUKA_QWEN4_NO_GDN_ROWSPLIT", &tuning.Prefill.DisableGDNRowSplit)
	orBool("YUUKA_QWEN4_NO_HC_MIX_RETILE", &tuning.HC.DisableMixRetile)
	orBool("YUUKA_QWEN4_NO_DENSE_PREFETCH", &tuning.Prefill.DisableDensePrefetch)
	orBool("YUUKA_QWEN4_NO_MOE_F16_WIDE", &tuning.MoE.DisableF16Wide)
	orBool("YUUKA_QWEN4_NO_HC_COMBINE_NORM", &tuning.HC.DisableCombineNorm)
	orBool("YUUKA_QWEN4_NO_W8A8", &tuning.Prefill.DisableW8A8)
	orBool("YUUKA_QWEN4_NO_ATTENTION_FUSION", &tuning.Attention.DisableFusion)
	orBool("YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION", &tuning.MoE.DisableSharedExpertFusion)
	orBool("YUUKA_QWEN4_NO_MOE_TILES", &tuning.MoE.DisableTiles)
	orBool("YUUKA_QWEN4_NO_ROUTER_TILE", &tuning.MoE.DisableRouterTile)
	orBool("YUUKA_QWEN4_DISABLE_HC_Q8", &tuning.HC.DisableQ8)
	orBool("YUUKA_QWEN4_DISABLE_DENSE_F16", &tuning.Prefill.DisableDenseF16)
	orBool("YUUKA_QWEN4_DISABLE_MOE_F16", &tuning.MoE.DisablePrefillF16)
	orBool("YUUKA_QWEN4_DISABLE_SSM_CONV", &tuning.Prefill.DisableSSMConv)
	orBool("YUUKA_QWEN4_DISABLE_REDUCE_COMBINE", &tuning.HC.DisableReduceCombine)
	orBool("YUUKA_QWEN4_DISABLE_QSA_PACKED", &tuning.Attention.DisablePacked)
	orBool("YUUKA_QWEN4_DISABLE_VERIFY_STREAMING", &tuning.Prefill.DisableVerifyStreaming)
	orBool("YUUKA_QWEN4_MOE_F16_REFERENCE", &tuning.MoE.F16ReferenceRoute)
	orBool("YUUKA_QWEN4_HC_NORM_BF16", &tuning.HC.NormBF16)
	orBool("YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE", &tuning.HC.CombineNormReRead)
	orBool("YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE", &tuning.HC.ReduceRestage)
	orBool("YUUKA_QWEN4_MTP_PROFILE", &tuning.MTP.Profile)

	if v, ok := value("YUUKA_QWEN4_HC_RECON"); ok {
		switch v {
		case "", "1":
		case "0":
			tuning.HC.DisableRecon = true
		default:
			return fmt.Errorf("YUUKA_QWEN4_HC_RECON=%q: expected \"0\" or \"1\"", v)
		}
	}
	if v, ok := value("YUUKA_GDN_ROW_PAIR"); ok {
		switch v {
		case "", "1":
		case "0":
			tuning.Prefill.DisableGDNRowPair = true
		default:
			return fmt.Errorf("YUUKA_GDN_ROW_PAIR=%q: expected \"0\" or \"1\"", v)
		}
	}
	if v, ok := value("YUUKA_F32_ROUTER_ROWMAJOR"); ok {
		switch v {
		case "":
		case "1":
			if tuning.MoE.RouterOrder == 0 {
				tuning.MoE.RouterOrder = 1
			}
		case "0":
			if tuning.MoE.RouterOrder == 0 {
				tuning.MoE.RouterOrder = 2
			}
		default:
			return fmt.Errorf("YUUKA_F32_ROUTER_ROWMAJOR=%q: expected \"0\", \"1\", or unset", v)
		}
	}
	if v, ok := value("YUUKA_MMQ_DIRECT_J"); ok {
		switch v {
		case "", "0":
		case "32", "64":
			n, _ := strconv.Atoi(v)
			if tuning.Prefill.MMQDirectTileJ == 0 {
				tuning.Prefill.MMQDirectTileJ = n
			}
		default:
			return fmt.Errorf("YUUKA_MMQ_DIRECT_J=%q: expected 32, 64, or unset/0", v)
		}
	}
	if v, ok := value("YUUKA_QWEN4_NO_DENSE_LARGE_RASTER"); ok && v == "1" {
		tuning.Prefill.DisableDenseLargeRaster = true
	}
	return nil
}
