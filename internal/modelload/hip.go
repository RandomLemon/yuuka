//go:build hip && linux

package modelload

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	gpuqwen35 "github.com/yuuka-ai/yuuka/engine/gpu/qwen35"
	gpuqwen4 "github.com/yuuka-ai/yuuka/engine/gpu/qwen4exp"
	"github.com/yuuka-ai/yuuka/serving"
	servinghip "github.com/yuuka-ai/yuuka/serving/hipbackend"
)

// NewHIPRuntime builds a HIP engine.Runtime for the loaded model.
func NewHIPRuntime(l *Loaded, capacity int, cfg HIPRuntimeConfig) (engine.Runtime, error) {
	if cfg.PrefillChunkRows <= 0 {
		return nil, fmt.Errorf("chunk size must be positive")
	}
	opts := core.Options{
		KVType: cfg.KVType, KVTypeSet: true, PrefillChunk: cfg.PrefillChunkRows,
		EnableGraph: cfg.Graph, GraphMinSteps: 1,
	}
	if l.Qwen4 != nil {
		runtime, err := gpuqwen4.NewQwen4RuntimeWithOptions(l.Qwen4, capacity, opts,
			gpuqwen4.Qwen4ExpOptions{DisablePackedHCDown: cfg.NoPackedHCDown, PrefillFastNumerics: !cfg.PrefillExact,
				ReencodePrefillQ8: cfg.ReencodePrefillQ8})
		if err != nil {
			return nil, fmt.Errorf("HIP runtime: %w", err)
		}
		rows := cfg.PrefillChunkRows
		if !cfg.ChunkExplicit {
			rows = RecommendedQwen4ExpPrefillChunk(runtime.DeviceArchitecture(), cfg.ChunkPromptTokens, cfg.PrefillChunkRows)
		}
		if rows != cfg.PrefillChunkRows {
			if err := runtime.SetPrefillChunk(rows); err != nil {
				return nil, errors.Join(err, runtime.Close())
			}
		}
		return runtime, nil
	}
	runtime, err := gpuqwen35.NewWithOptions(l.Qwen35, capacity, opts, gpuqwen35.Qwen35Options{})
	if err != nil {
		return nil, fmt.Errorf("HIP runtime: %w", err)
	}
	rows := cfg.PrefillChunkRows
	if !cfg.ChunkExplicit {
		rows = RecommendedPrefillChunk(runtime.DeviceArchitecture(), l.Qwen35.Config, l.QuantizationLabel(), cfg.Format, cfg.ChunkPromptTokens, cfg.PrefillChunkRows)
	}
	if rows != cfg.PrefillChunkRows {
		if err := runtime.SetPrefillChunk(rows); err != nil {
			return nil, errors.Join(err, runtime.Close())
		}
	}
	return runtime, nil
}

func newHIPServingBackend(l *Loaded, cfg ServingBackendConfig) (serving.Backend, error) {
	if l.Qwen4 != nil {
		return servinghip.NewQwen4ExpGPUBackendWithOptions(l.Qwen4, cfg.ModelKey, core.Options{
			Blocks: cfg.Blocks, BlockSize: cfg.BlockSize, PrefillChunk: cfg.PrefillChunk,
			EnableGraph: cfg.Graph, GraphMinSteps: 1, KVType: cfg.KVFormat.DType(), KVTypeSet: true,
		}, gpuqwen4.Qwen4ExpOptions{DisablePackedHCDown: cfg.NoPackedHCDown, PrefillFastNumerics: !cfg.PrefillExact,
			ReencodePrefillQ8: cfg.ReencodePrefillQ8})
	}
	return servinghip.NewQwen35GPUBackendWithKV(l.Qwen35, cfg.ModelKey, cfg.Blocks,
		cfg.BlockSize, cfg.PrefillChunk, cfg.Graph, cfg.KVFormat.DType())
}
