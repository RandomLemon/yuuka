package main

import (
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/internal/modelload"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/serving"
)

type loadedServerModel = modelload.Loaded

type backendConfig struct {
	Backend           string
	Blocks            int
	BlockSize         int
	PrefillChunk      int
	PrefillExact      bool
	NoPackedHCDown    bool
	ReencodePrefillQ8 bool
	Graph             bool
	ModelKey          string
	KVFormat          memory.KVFormat
}

func loadServerModel(reader *gguf.Reader) (*loadedServerModel, error) {
	return modelload.Load(reader)
}

// newBackend selects the CPU or HIP serving backend for the loaded model.
func newBackend(model *loadedServerModel, cfg backendConfig) (serving.Backend, error) {
	return modelload.NewServingBackend(model, modelload.ServingBackendConfig{
		Backend: cfg.Backend, Blocks: cfg.Blocks, BlockSize: cfg.BlockSize,
		PrefillChunk: cfg.PrefillChunk, PrefillExact: cfg.PrefillExact,
		NoPackedHCDown: cfg.NoPackedHCDown, ReencodePrefillQ8: cfg.ReencodePrefillQ8,
		Graph: cfg.Graph, ModelKey: cfg.ModelKey, KVFormat: cfg.KVFormat,
	})
}
