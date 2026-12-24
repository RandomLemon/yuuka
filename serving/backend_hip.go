//go:build hip && linux

package serving

import (
	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Qwen35GPUBackend executes requests on the HIP backend over a shared paged KV
// pool. Sessions are stepped serially by the scheduler.
type Qwen35GPUBackend struct {
	backendBase
	model    *gpu.Model
	graph    bool
	kvType   tensor.DType
	chunkRow int
}

// NewQwen35GPUBackend opens the shared device model and KV pools.
func NewQwen35GPUBackend(reader *gguf.Reader, model *qwen35.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool) (*Qwen35GPUBackend, error) {
	return NewQwen35GPUBackendWithKV(reader, model, key, blocks, blockSize,
		prefillChunk, graph, gpu.DefaultKVType)
}

// NewQwen35GPUBackendWithKV is NewQwen35GPUBackend with an explicit KV pool
// storage type. key must include the format for prefix-cache correctness.
func NewQwen35GPUBackendWithKV(reader *gguf.Reader, model *qwen35.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool, kvType tensor.DType) (*Qwen35GPUBackend, error) {
	m, err := gpu.Open(reader, model, gpu.Options{
		Blocks:        blocks,
		BlockSize:     blockSize,
		PrefillChunk:  prefillChunk,
		EnableGraph:   graph,
		GraphMinSteps: 1,
		KVType:        kvType,
		KVTypeSet:     true,
	}, gpu.Qwen35Options{})
	if err != nil {
		return nil, err
	}
	return &Qwen35GPUBackend{
		backendBase: backendBase{
			key:       key,
			vocabSize: m.VocabSize(),
			blockSize: m.BlockSize(),
			alloc:     m.Allocator(),
		},
		model:    m,
		graph:    graph,
		kvType:   kvType,
		chunkRow: prefillChunk,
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
func (b *Qwen35GPUBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	s, err := b.model.NewSession(table, position, state, gpu.SessionOptions{
		Capacity:      capacity,
		EnableGraph:   b.graph,
		GraphMinSteps: 1,
	})
	if err != nil {
		return nil, err
	}
	return &sessionSequence[*gpu.Session]{session: s}, nil
}

// CopyBlock copies a complete KV block across all full-attention layers.
func (b *Qwen35GPUBackend) CopyBlock(dst, src int) error { return b.model.CopyBlock(dst, src) }

// Close releases the device model and KV pools.
func (b *Qwen35GPUBackend) Close() error { return b.model.Close() }

// GPUModel exposes the shared model for diagnostics and tests.
func (b *Qwen35GPUBackend) GPUModel() *gpu.Model { return b.model }

var (
	_ Backend  = (*Qwen35GPUBackend)(nil)
	_ Sequence = (*sessionSequence[*gpu.Session])(nil)
)
