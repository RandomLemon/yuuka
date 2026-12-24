package main

import (
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/internal/modelload"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func newHIPRuntime(l *loadedModel, capacity int, format qwen35.KVFormat, chunk chunkSizeOption, graph, noPackedHCDown, prefillExact, reencodePrefill bool) (engine.Runtime, error) {
	return modelload.NewHIPRuntime(l.Loaded, capacity, modelload.HIPRuntimeConfig{
		KVType: format.DType(), Format: format, PrefillChunkRows: chunk.rows,
		ChunkPromptTokens: chunk.promptTokens, ChunkExplicit: chunk.explicit,
		Graph: graph, NoPackedHCDown: noPackedHCDown, PrefillExact: prefillExact,
		ReencodePrefillQ8: reencodePrefill,
	})
}
