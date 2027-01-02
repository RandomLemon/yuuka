//go:build hip && linux

package hipbackend

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	gpuqwen4 "github.com/yuuka-ai/yuuka/engine/gpu/qwen4exp"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/serving"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Qwen4ExpGPUBackend serves HIP requests over shared main and indexer KV pages.
// The caller keeps the GGUF reader open until the backend closes.
type Qwen4ExpGPUBackend struct {
	serving.BaseBackend
	model         *gpuqwen4.Qwen4Model
	graph         bool
	graphMinSteps int
}

// NewQwen4ExpGPUBackend opens the shared device model and KV pools.
func NewQwen4ExpGPUBackend(model *qwen4exp.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool) (*Qwen4ExpGPUBackend, error) {
	return NewQwen4ExpGPUBackendWithKV(model, key, blocks, blockSize,
		prefillChunk, graph, core.DefaultKVType)
}

// NewQwen4ExpGPUBackendWithKV is NewQwen4ExpGPUBackend with an explicit KV pool
// storage type. key must include the format for prefix-cache correctness.
func NewQwen4ExpGPUBackendWithKV(model *qwen4exp.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool, kvType tensor.DType) (*Qwen4ExpGPUBackend, error) {
	return NewQwen4ExpGPUBackendWithOptions(model, key, core.Options{
		Blocks:        blocks,
		BlockSize:     blockSize,
		PrefillChunk:  prefillChunk,
		EnableGraph:   graph,
		GraphMinSteps: 1,
		KVType:        kvType,
		KVTypeSet:     true,
	}, gpuqwen4.Qwen4ExpOptions{})
}

// NewQwen4ExpGPUBackendWithOptions opens a shared model with explicit HIP
// options. key must include the KV format for prefix-cache correctness.
func NewQwen4ExpGPUBackendWithOptions(model *qwen4exp.Model, key string,
	opts core.Options, q4 gpuqwen4.Qwen4ExpOptions) (*Qwen4ExpGPUBackend, error) {
	m, err := gpuqwen4.OpenQwen4(model, opts, q4)
	if err != nil {
		return nil, err
	}
	return &Qwen4ExpGPUBackend{
		BaseBackend:   serving.NewBaseBackend(key, m.VocabSize(), m.BlockSize(), m.Allocator()),
		model:         m,
		graph:         opts.EnableGraph,
		graphMinSteps: opts.GraphMinSteps,
	}, nil
}

// NewSession binds a block table and optionally restores a YQ4S snapshot.
func (b *Qwen4ExpGPUBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (serving.Sequence, error) {
	s, err := b.model.NewSession(table, position, state, core.SessionOptions{
		Capacity:      capacity,
		EnableGraph:   b.graph,
		GraphMinSteps: b.graphMinSteps,
	})
	if err != nil {
		return nil, err
	}
	return s, nil
}

// CopyBlock duplicates main K/V rows and compressed indexer keys for a page.
func (b *Qwen4ExpGPUBackend) CopyBlock(dst, src int) error { return b.model.CopyBlock(dst, src) }

// Close releases the device model and KV pools.
func (b *Qwen4ExpGPUBackend) Close() error { return b.model.Close() }

// DefaultStopTokens implements serving.DefaultStopTokenProvider.
func (b *Qwen4ExpGPUBackend) DefaultStopTokens() []int32 {
	if b == nil || b.model == nil {
		return nil
	}
	return b.model.DefaultStopTokens()
}

// MTPAvailable reports whether the loaded qwen4exp model has a draft block.
func (b *Qwen4ExpGPUBackend) MTPAvailable() bool { return b.model.HasMTP() }

// MTPSessionBytes returns the per-session MTP checkpoint and draft-state budget.
func (b *Qwen4ExpGPUBackend) MTPSessionBytes() uint64 { return b.model.MTPSessionBytes() }

// MTPPrefixReady reports whether state is a qwen4exp MTP prompt snapshot with
// the draft state needed to resume an MTP request from a cached prefix.
func (b *Qwen4ExpGPUBackend) MTPPrefixReady(state []byte) bool {
	return gpuqwen4.MTPPrefixSnapshotReady(state)
}

// MTPResumeMutatesLastBlock reports that the qwen4exp draft resume writes the
// draft KV row at the last cached position, so the last full cached block must
// be private.
func (b *Qwen4ExpGPUBackend) MTPResumeMutatesLastBlock() bool { return true }

// EffectiveConfig implements EffectiveConfigReporter.
func (b *Qwen4ExpGPUBackend) EffectiveConfig() map[string]any {
	return b.model.EffectiveConfig()
}

var (
	_ serving.Backend                 = (*Qwen4ExpGPUBackend)(nil)
	_ serving.MTPBackend              = (*Qwen4ExpGPUBackend)(nil)
	_ serving.Sequence                = (*gpuqwen4.Qwen4Session)(nil)
	_ serving.MTPSequence             = (*gpuqwen4.Qwen4Session)(nil)
	_ serving.EffectiveConfigReporter = (*Qwen4ExpGPUBackend)(nil)
)
