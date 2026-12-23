//go:build hip && linux

package main

import (
	"errors"
	"fmt"
	"os"
	"strconv"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/model/qwen35"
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

func newHIPRuntime(l *loadedModel, capacity int, format qwen35.KVFormat, chunk chunkSizeOption, graph, noPackedHCDown, prefillExact, reencodePrefill bool) (engine.Runtime, error) {
	if chunk.rows <= 0 {
		return nil, fmt.Errorf("chunk size must be positive")
	}
	opts := gpu.Options{
		KVType: format.DType(), KVTypeSet: true, PrefillChunk: chunk.rows,
		EnableGraph: graph, GraphMinSteps: 1,
	}
	if l.qwen4 != nil {
		rowLimit, err := qwen4PrefillRowLimitEnv()
		if err != nil {
			return nil, err
		}
		runtime, err := gpu.NewQwen4RuntimeWithOptions(l.reader, l.qwen4, capacity, opts,
			gpu.Qwen4ExpOptions{DisablePackedHCDown: noPackedHCDown, PrefillFastNumerics: !prefillExact,
				ReencodePrefillQ8: reencodePrefill, PrefillRowLimit: rowLimit,
				DisablePrefillSharedExpertOverlap: qwen4DisableSharedExpertOverlapEnv(),
				DisablePrefillPairWide:            qwen4DisablePrefillPairWideEnv(),
				DisablePrefillMoEOutF16:           qwen4DisablePrefillMoEOutF16Env(),
				DisablePrefillTailFast:            qwen4DisablePrefillTailFastEnv()})
		if err != nil {
			return nil, fmt.Errorf("HIP runtime: %w", err)
		}
		return runtime, nil
	}
	runtime, err := gpu.NewWithOptions(l.reader, l.qwen, capacity, opts, gpu.Qwen35Options{})
	if err != nil {
		return nil, fmt.Errorf("HIP runtime: %w", err)
	}
	rows := chunk.resolve(runtime.DeviceArchitecture(), l.qwen.Config, l.quantizationLabel(), format)
	if rows != chunk.rows {
		if err := runtime.SetPrefillChunk(rows); err != nil {
			return nil, errors.Join(err, runtime.Close())
		}
	}
	return runtime, nil
}
