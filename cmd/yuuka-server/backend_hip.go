//go:build hip && linux

package main

import (
	"fmt"
	"os"
	"strconv"

	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/serving"
)

// qwen4PrefillRowLimitEnv reads the measurement-only prefill row limit
// override. Production runs leave it unset and use the qwen4exp row cap.
func qwen4PrefillRowLimitEnv() (int, error) {
	text := os.Getenv("YUUKA_QWEN4_PREFILL_ROW_LIMIT")
	if text == "" {
		return 0, nil
	}
	rows, err := strconv.Atoi(text)
	if err != nil || rows <= 0 {
		return 0, fmt.Errorf("YUUKA_QWEN4_PREFILL_ROW_LIMIT=%q is not a positive row count", text)
	}
	return rows, nil
}

// qwen4DisableSharedExpertOverlapEnv reports the measurement-only opt-out of
// the P5.6 shared-expert side-stream overlap.
func qwen4DisableSharedExpertOverlapEnv() bool {
	return os.Getenv("YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP") == "1"
}

// qwen4DisablePrefillPairWideEnv reports the measurement-only opt-out of the
// P6 64-output wide prefill pair kernel.
func qwen4DisablePrefillPairWideEnv() bool {
	return os.Getenv("YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE") == "1"
}

// qwen4DisablePrefillMoEOutF16Env reports the measurement-only opt-out of the
// P6 F16 routed-expert down rows for the fused reduce.
func qwen4DisablePrefillMoEOutF16Env() bool {
	return os.Getenv("YUUKA_QWEN4_NO_MOE_OUT_F16") == "1"
}

// qwen4DisablePrefillTailFastEnv reports the measurement-only opt-out of the
// lower-row fast final tail.
func qwen4DisablePrefillTailFastEnv() bool {
	return os.Getenv("YUUKA_QWEN4_NO_PREFILL_TAIL_FAST") == "1"
}

func newHIPBackend(reader *gguf.Reader, model *loadedServerModel, cfg backendConfig) (serving.Backend, error) {
	if model.qwen4 != nil {
		rowLimit, err := qwen4PrefillRowLimitEnv()
		if err != nil {
			return nil, err
		}
		return serving.NewQwen4ExpGPUBackendWithOptions(reader, model.qwen4, cfg.ModelKey, gpu.Options{
			Blocks: cfg.Blocks, BlockSize: cfg.BlockSize, PrefillChunk: cfg.PrefillChunk,
			EnableGraph: cfg.Graph, GraphMinSteps: 1, KVType: cfg.KVFormat.DType(), KVTypeSet: true,
		}, gpu.Qwen4ExpOptions{DisablePackedHCDown: cfg.NoPackedHCDown, PrefillFastNumerics: !cfg.PrefillExact,
			ReencodePrefillQ8: cfg.ReencodePrefillQ8, PrefillRowLimit: rowLimit,
			DisablePrefillSharedExpertOverlap: qwen4DisableSharedExpertOverlapEnv(),
			DisablePrefillPairWide:            qwen4DisablePrefillPairWideEnv(),
			DisablePrefillMoEOutF16:           qwen4DisablePrefillMoEOutF16Env(),
			DisablePrefillTailFast:            qwen4DisablePrefillTailFastEnv()})
	}
	return serving.NewQwen35GPUBackendWithKV(reader, model.qwen35, cfg.ModelKey, cfg.Blocks,
		cfg.BlockSize, cfg.PrefillChunk, cfg.Graph, cfg.KVFormat.DType())
}
