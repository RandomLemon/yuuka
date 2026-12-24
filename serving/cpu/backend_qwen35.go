package cpu

import (
	"fmt"

	qwen35ref "github.com/yuuka-ai/yuuka/model/qwen35/ref"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/serving"
)

// Qwen35Backend executes Qwen3.5 requests on the CPU reference path over a
// shared host KV pool. The scheduler serializes sequence execution.
type Qwen35Backend struct {
	serving.BaseBackend
	model *qwen35.Model
	pool  *qwen35ref.KVPool
}

// NewQwen35Backend creates a host KV pool in DefaultKVFormat with fixed-size
// blocks. key must identify the model and tokenizer configuration for prefix
// caching.
func NewQwen35Backend(model *qwen35.Model, key string, blocks, blockSize int) (*Qwen35Backend, error) {
	return NewQwen35BackendWithFormat(model, key, blocks, blockSize, qwen35.DefaultKVFormat)
}

// NewQwen35BackendWithFormat creates a host KV pool in format. key must include
// the format for prefix-cache correctness.
func NewQwen35BackendWithFormat(model *qwen35.Model, key string, blocks, blockSize int, format qwen35.KVFormat) (*Qwen35Backend, error) {
	if model == nil {
		return nil, fmt.Errorf("serving: qwen35 model is required")
	}
	alloc, err := memory.NewAllocator(blocks, blockSize)
	if err != nil {
		return nil, err
	}
	pool, err := qwen35ref.NewKVPoolWithFormat(model.Config, blocks, blockSize, format)
	if err != nil {
		return nil, err
	}
	return &Qwen35Backend{
		BaseBackend: serving.NewBaseBackend(key, model.Config.VocabSize, alloc.BlockSize(), alloc),
		model:       model,
		pool:        pool,
	}, nil
}

// EffectiveConfig implements EffectiveConfigReporter.
func (b *Qwen35Backend) EffectiveConfig() map[string]any {
	return map[string]any{
		"engine_backend": "cpu",
		"graph":          false,
		"kv_format":      b.pool.Format().DType().String(),
	}
}

// KVFormat returns the host pool storage format.
func (b *Qwen35Backend) KVFormat() qwen35.KVFormat { return b.pool.Format() }

// NewSession binds a block table at position and restores state.
func (b *Qwen35Backend) NewSession(table *memory.Table, capacity, position int, state []byte) (serving.Sequence, error) {
	st, err := qwen35ref.NewPagedState(b.model.Config, b.pool, table, capacity)
	if err != nil {
		return nil, err
	}
	if err := st.SetPos(position); err != nil {
		return nil, err
	}
	if len(state) > 0 {
		if err := st.Restore(state); err != nil {
			return nil, err
		}
	}
	m := b.model
	return &stateSequence[*qwen35ref.State]{
		prefill: func(tokens []int32, state *qwen35ref.State, final bool) ([]float32, error) {
			return qwen35ref.Prefill(m, tokens, state, final)
		},
		step: func(token int32, state *qwen35ref.State) ([]float32, error) {
			return qwen35ref.Step(m, token, state)
		},
		state: st,
	}, nil
}

// CopyBlock copies one complete host KV block.
func (b *Qwen35Backend) CopyBlock(dst, src int) error { return b.pool.CopyBlock(dst, src) }

// Close releases backend-owned resources. The shared model stays open.
func (b *Qwen35Backend) Close() error { return nil }

var (
	_ serving.Backend  = (*Qwen35Backend)(nil)
	_ serving.Sequence = (*stateSequence[*qwen35ref.State])(nil)
)
