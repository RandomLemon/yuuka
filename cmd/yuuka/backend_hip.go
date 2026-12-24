//go:build hip && linux

package main

import (
	"errors"
	"fmt"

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
		// OpenQwen4 parses and validates all runtime YUUKA_QWEN4_* env overrides
		// once at model Open (invalid values fail Open and startup).
		runtime, err := gpu.NewQwen4RuntimeWithOptions(l.reader, l.qwen4, capacity, opts,
			gpu.Qwen4ExpOptions{DisablePackedHCDown: noPackedHCDown, PrefillFastNumerics: !prefillExact,
				ReencodePrefillQ8: reencodePrefill})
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
