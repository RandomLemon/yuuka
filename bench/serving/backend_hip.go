//go:build hip && linux

package main

import (
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/serving"
	servinghip "github.com/yuuka-ai/yuuka/serving/hipbackend"
)

func newBenchHIPBackend(reader *gguf.Reader, model *qwen35.Model, cfg benchBackendConfig) (serving.Backend, error) {
	return servinghip.NewQwen35GPUBackendWithKV(model, cfg.ModelKey, cfg.Blocks,
		cfg.BlockSize, cfg.PrefillChunk, cfg.Graph, cfg.KVFormat.DType())
}
