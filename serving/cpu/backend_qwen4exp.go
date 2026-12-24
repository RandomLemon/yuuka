package cpu

import (
	"fmt"
	qwen4ref "github.com/yuuka-ai/yuuka/model/qwen4exp/ref"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/serving"
)

// Qwen4ExpBackend serves CPU requests over shared main and indexer KV pages.
type Qwen4ExpBackend struct {
	serving.BaseBackend
	model *qwen4exp.Model
	pool  *qwen4ref.KVPool
}

// NewQwen4ExpBackend creates a CPU backend with the default F16 main KV pool.
func NewQwen4ExpBackend(model *qwen4exp.Model, key string, blocks, blockSize int) (*Qwen4ExpBackend, error) {
	return NewQwen4ExpBackendWithFormat(model, key, blocks, blockSize, memory.DefaultKVFormat)
}

// NewQwen4ExpBackendWithFormat creates a CPU backend with explicit main KV
// storage. The key identifies the model, tokenizer, and KV format.
func NewQwen4ExpBackendWithFormat(model *qwen4exp.Model, key string, blocks, blockSize int, format memory.KVFormat) (*Qwen4ExpBackend, error) {
	if model == nil || model.Config == nil {
		return nil, fmt.Errorf("serving: qwen4exp model is required")
	}
	alloc, err := memory.NewAllocator(blocks, blockSize)
	if err != nil {
		return nil, err
	}
	pool, err := qwen4ref.NewKVPool(model.Config, blocks, blockSize, format)
	if err != nil {
		return nil, err
	}
	return &Qwen4ExpBackend{
		BaseBackend: serving.NewBaseBackend(key, int(model.Config.VocabSize), alloc.BlockSize(), alloc),
		model:       model,
		pool:        pool,
	}, nil
}

// EffectiveConfig implements EffectiveConfigReporter.
func (b *Qwen4ExpBackend) EffectiveConfig() map[string]any {
	out := map[string]any{
		"engine_backend": "cpu",
		"graph":          false,
		"kv_format":      b.pool.Format().String(),
	}
	return out
}

// DefaultStopTokens implements serving.DefaultStopTokenProvider.
func (b *Qwen4ExpBackend) DefaultStopTokens() []int32 {
	if b == nil || b.model == nil || b.model.Config == nil {
		return nil
	}
	return b.model.Config.DefaultStopTokens()
}

// KVFormat returns the main KV storage format.
func (b *Qwen4ExpBackend) KVFormat() memory.KVFormat { return b.pool.Format() }

// NewSession binds a table from this backend and optionally restores a YQ4S
// snapshot. A nonzero position requires a matching snapshot and paged history.
func (b *Qwen4ExpBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (serving.Sequence, error) {
	if table == nil || table.Allocator() != b.Allocator() || (position != 0 && len(state) == 0) {
		return nil, fmt.Errorf("serving: qwen4exp needs a local block table and a snapshot at nonzero position")
	}
	st, err := qwen4ref.NewPagedState(b.model.Config, b.pool, table, capacity)
	if err != nil {
		return nil, err
	}
	if len(state) != 0 {
		if err := st.RestoreAt(state, position); err != nil {
			return nil, err
		}
	}
	m := b.model
	return &stateSequence[*qwen4ref.State]{
		prefill: func(tokens []int32, state *qwen4ref.State, final bool) ([]float32, error) {
			return qwen4ref.Prefill(m, tokens, state, final)
		},
		step: func(token int32, state *qwen4ref.State) ([]float32, error) {
			return qwen4ref.Step(m, token, state)
		},
		state: st,
	}, nil
}

// CopyBlock duplicates main K/V rows and compressed indexer keys for a page.
func (b *Qwen4ExpBackend) CopyBlock(dst, src int) error { return b.pool.CopyBlock(dst, src) }

// Close completes CPU backend use. The caller owns the model and GGUF reader.
func (b *Qwen4ExpBackend) Close() error { return nil }

var (
	_ serving.Backend  = (*Qwen4ExpBackend)(nil)
	_ serving.Sequence = (*stateSequence[*qwen4ref.State])(nil)
)
