//go:build hip && linux

package main

import (
	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/serving"
)

func newHIPBackend(reader *gguf.Reader, model *loadedServerModel, cfg backendConfig) (serving.Backend, error) {
	if model.qwen4 != nil {
		// Env overrides are parsed once inside gpu.OpenQwen4.
		return serving.NewQwen4ExpGPUBackendWithOptions(reader, model.qwen4, cfg.ModelKey, gpu.Options{
			Blocks: cfg.Blocks, BlockSize: cfg.BlockSize, PrefillChunk: cfg.PrefillChunk,
			EnableGraph: cfg.Graph, GraphMinSteps: 1, KVType: cfg.KVFormat.DType(), KVTypeSet: true,
		}, gpu.Qwen4ExpOptions{DisablePackedHCDown: cfg.NoPackedHCDown, PrefillFastNumerics: !cfg.PrefillExact,
			ReencodePrefillQ8: cfg.ReencodePrefillQ8})
	}
	return serving.NewQwen35GPUBackendWithKV(reader, model.qwen35, cfg.ModelKey, cfg.Blocks,
		cfg.BlockSize, cfg.PrefillChunk, cfg.Graph, cfg.KVFormat.DType())
}
