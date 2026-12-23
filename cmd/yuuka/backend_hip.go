//go:build hip && linux

package main

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/cmd/internal/qwen4env"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func newHIPRuntime(l *loadedModel, capacity int, format qwen35.KVFormat, chunk chunkSizeOption, graph, noPackedHCDown, prefillExact, reencodePrefill bool) (engine.Runtime, error) {
	if chunk.rows <= 0 {
		return nil, fmt.Errorf("chunk size must be positive")
	}
	opts := gpu.Options{
		KVType: format.DType(), KVTypeSet: true, PrefillChunk: chunk.rows,
		EnableGraph: graph, GraphMinSteps: 1,
	}
	if l.qwen4 != nil {
		ov, err := qwen4env.FromEnv()
		if err != nil {
			return nil, err
		}
		runtime, err := gpu.NewQwen4RuntimeWithOptions(l.reader, l.qwen4, capacity, opts,
			gpu.Qwen4ExpOptions{DisablePackedHCDown: noPackedHCDown, PrefillFastNumerics: !prefillExact,
				ReencodePrefillQ8: reencodePrefill, PrefillRowLimit: ov.PrefillRowLimit,
				DisablePrefillSharedExpertOverlap: ov.DisableSharedExpertOverlap,
				DisablePrefillPairWide:            ov.DisablePrefillPairWide,
				DisablePrefillMoEOutF16:           ov.DisablePrefillMoEOutF16,
				DisablePrefillTailFast:            ov.DisablePrefillTailFast})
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
