//go:build hip && linux

package hipbackend

import (
	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	gpuqwen35 "github.com/yuuka-ai/yuuka/engine/gpu/qwen35"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/serving"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Qwen35GPUBackend executes requests on the HIP backend over a shared paged KV
// pool. Sessions are stepped serially by the scheduler.
type Qwen35GPUBackend struct {
	serving.BaseBackend
	model    *gpuqwen35.Model
	graph    bool
	kvType   tensor.DType
	chunkRow int
}

// NewQwen35GPUBackend opens the shared device model and KV pools.
func NewQwen35GPUBackend(model *qwen35.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool) (*Qwen35GPUBackend, error) {
	return NewQwen35GPUBackendWithKV(model, key, blocks, blockSize,
		prefillChunk, graph, core.DefaultKVType)
}

// NewQwen35GPUBackendWithKV is NewQwen35GPUBackend with an explicit KV pool
// storage type. key must include the format for prefix-cache correctness.
func NewQwen35GPUBackendWithKV(model *qwen35.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool, kvType tensor.DType) (*Qwen35GPUBackend, error) {
	m, err := gpuqwen35.Open(model, core.Options{
		Blocks:        blocks,
		BlockSize:     blockSize,
		PrefillChunk:  prefillChunk,
		EnableGraph:   graph,
		GraphMinSteps: 1,
		KVType:        kvType,
		KVTypeSet:     true,
	}, gpuqwen35.Qwen35Options{})
	if err != nil {
		return nil, err
	}
	return &Qwen35GPUBackend{
		BaseBackend: serving.NewBaseBackend(key, m.VocabSize(), m.BlockSize(), m.Allocator()),
		model:       m,
		graph:       graph,
		kvType:      kvType,
		chunkRow:    prefillChunk,
	}, nil
}

// EffectiveConfig implements EffectiveConfigReporter.
func (b *Qwen35GPUBackend) EffectiveConfig() map[string]any {
	return map[string]any{
		"engine_backend":     "hip",
		"abi":                hip.RequiredABI,
		"graph":              b.graph,
		"kv_format":          b.kvType.String(),
		"prefill_chunk_rows": b.chunkRow,
	}
}

// NewSession binds a block table and restores recurrent state.
func (b *Qwen35GPUBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (serving.Sequence, error) {
	s, err := b.model.NewSession(table, position, state, core.SessionOptions{
		Capacity:      capacity,
		EnableGraph:   b.graph,
		GraphMinSteps: 1,
	})
	if err != nil {
		return nil, err
	}
	return s, nil
}

// CopyBlock copies a complete KV block across all full-attention layers.
func (b *Qwen35GPUBackend) CopyBlock(dst, src int) error { return b.model.CopyBlock(dst, src) }

// Close releases the device model and KV pools.
func (b *Qwen35GPUBackend) Close() error { return b.model.Close() }

var (
	_ serving.Backend                 = (*Qwen35GPUBackend)(nil)
	_ serving.Sequence                = (*gpuqwen35.Session)(nil)
	_ serving.EffectiveConfigReporter = (*Qwen35GPUBackend)(nil)
)
