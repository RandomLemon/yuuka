//go:build hip && linux

package serving

import (
	"context"

	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Qwen4ExpGPUBackend serves HIP requests over shared main and indexer KV pages.
// The caller keeps the GGUF reader open until the backend closes.
type Qwen4ExpGPUBackend struct {
	backendBase
	model         *gpu.Qwen4Model
	graph         bool
	graphMinSteps int
}

// NewQwen4ExpGPUBackend opens the shared device model and KV pools.
func NewQwen4ExpGPUBackend(reader *gguf.Reader, model *qwen4exp.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool) (*Qwen4ExpGPUBackend, error) {
	return NewQwen4ExpGPUBackendWithKV(reader, model, key, blocks, blockSize,
		prefillChunk, graph, gpu.DefaultKVType)
}

// NewQwen4ExpGPUBackendWithKV is NewQwen4ExpGPUBackend with an explicit KV pool
// storage type. key must include the format for prefix-cache correctness.
func NewQwen4ExpGPUBackendWithKV(reader *gguf.Reader, model *qwen4exp.Model, key string,
	blocks, blockSize, prefillChunk int, graph bool, kvType tensor.DType) (*Qwen4ExpGPUBackend, error) {
	return NewQwen4ExpGPUBackendWithOptions(reader, model, key, gpu.Options{
		Blocks:        blocks,
		BlockSize:     blockSize,
		PrefillChunk:  prefillChunk,
		EnableGraph:   graph,
		GraphMinSteps: 1,
		KVType:        kvType,
		KVTypeSet:     true,
	}, gpu.Qwen4ExpOptions{})
}

// NewQwen4ExpGPUBackendWithOptions opens a shared model with explicit HIP
// options. key must include the KV format for prefix-cache correctness.
func NewQwen4ExpGPUBackendWithOptions(reader *gguf.Reader, model *qwen4exp.Model, key string,
	opts gpu.Options, q4 gpu.Qwen4ExpOptions) (*Qwen4ExpGPUBackend, error) {
	m, err := gpu.OpenQwen4(reader, model, opts, q4)
	if err != nil {
		return nil, err
	}
	return &Qwen4ExpGPUBackend{
		backendBase: backendBase{
			key:       key,
			vocabSize: m.VocabSize(),
			blockSize: m.BlockSize(),
			alloc:     m.Allocator(),
		},
		model:         m,
		graph:         opts.EnableGraph,
		graphMinSteps: opts.GraphMinSteps,
	}, nil
}

// NewSession binds a block table and optionally restores a YQ4S snapshot.
func (b *Qwen4ExpGPUBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	s, err := b.model.NewSession(table, position, state, gpu.SessionOptions{
		Capacity:      capacity,
		EnableGraph:   b.graph,
		GraphMinSteps: b.graphMinSteps,
	})
	if err != nil {
		return nil, err
	}
	return &qwen4GPUSequence{session: s}, nil
}

// qwen4GPUSequence implements Sequence and the optional greedy MTP
// speculative surface for the qwen4exp HIP session.
type qwen4GPUSequence struct {
	session *gpu.Qwen4Session
}

func (q *qwen4GPUSequence) Prefill(tokens []int32, final bool) ([]float32, error) {
	return q.session.Prefill(tokens, final)
}

func (q *qwen4GPUSequence) Decode(token int32) ([]float32, error) {
	return q.session.Decode(token)
}

func (q *qwen4GPUSequence) Snapshot() ([]byte, error) { return q.session.Snapshot() }

func (q *qwen4GPUSequence) SnapshotMTP() ([]byte, error) { return q.session.SnapshotMTP() }

func (q *qwen4GPUSequence) Close() error { return q.session.Close() }

func (q *qwen4GPUSequence) MTPAvailable() bool { return q.session.MTPAvailable() }

func (q *qwen4GPUSequence) PrefillMTPStep(tokens []int32, final bool) ([]float32, error) {
	return q.session.PrefillMTPStep(tokens, final)
}

func (q *qwen4GPUSequence) MTPDecodeCycle(ctx context.Context, anchor int32, limit int) (
	[]int32, int, int, int32, error) {
	return q.session.MTPDecodeCycle(ctx, anchor, limit)
}

// CopyBlock duplicates main K/V rows and compressed indexer keys for a page.
func (b *Qwen4ExpGPUBackend) CopyBlock(dst, src int) error { return b.model.CopyBlock(dst, src) }

// Close releases the device model and KV pools.
func (b *Qwen4ExpGPUBackend) Close() error { return b.model.Close() }

// MTPAvailable reports whether the loaded qwen4exp model has a draft block.
func (b *Qwen4ExpGPUBackend) MTPAvailable() bool { return b.model.HasMTP() }

// MTPSessionBytes returns the per-session MTP checkpoint and draft-state budget.
func (b *Qwen4ExpGPUBackend) MTPSessionBytes() uint64 { return b.model.MTPSessionBytes() }

// MTPPrefixReady reports whether state is a qwen4exp MTP prompt snapshot with
// the draft state needed to resume an MTP request from a cached prefix.
func (b *Qwen4ExpGPUBackend) MTPPrefixReady(state []byte) bool {
	return gpu.MTPPrefixSnapshotReady(state)
}

// EffectiveConfig implements EffectiveConfigReporter.
func (b *Qwen4ExpGPUBackend) EffectiveConfig() map[string]any {
	return b.model.EffectiveConfig()
}

// GPUModel exposes the shared model for diagnostics and tests.
func (b *Qwen4ExpGPUBackend) GPUModel() *gpu.Qwen4Model { return b.model }

var (
	_ Backend     = (*Qwen4ExpGPUBackend)(nil)
	_ MTPBackend  = (*Qwen4ExpGPUBackend)(nil)
	_ Sequence    = (*qwen4GPUSequence)(nil)
	_ MTPSequence = (*qwen4GPUSequence)(nil)
)
