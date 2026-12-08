//go:build hip && linux

package serving

import (
	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Qwen4ExpGPUBackend serves HIP requests over shared main and indexer KV pages.
// The caller keeps the GGUF reader open until the backend closes.
type Qwen4ExpGPUBackend struct {
	model         *gpu.Qwen4Model
	key           string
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
	return &Qwen4ExpGPUBackend{model: m, key: key, graph: opts.EnableGraph, graphMinSteps: opts.GraphMinSteps}, nil
}

// ModelKey returns the prefix-cache identity.
func (b *Qwen4ExpGPUBackend) ModelKey() string { return b.key }

// VocabSize returns the model vocabulary size.
func (b *Qwen4ExpGPUBackend) VocabSize() int { return b.model.VocabSize() }

// BlockSize returns the KV block size.
func (b *Qwen4ExpGPUBackend) BlockSize() int { return b.model.BlockSize() }

// Allocator returns the shared block allocator.
func (b *Qwen4ExpGPUBackend) Allocator() *memory.Allocator { return b.model.Allocator() }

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

// CopyBlock duplicates main K/V rows and compressed indexer keys for a page.
func (b *Qwen4ExpGPUBackend) CopyBlock(dst, src int) error { return b.model.CopyBlock(dst, src) }

// Close releases the device model and KV pools.
func (b *Qwen4ExpGPUBackend) Close() error { return b.model.Close() }

// GPUModel exposes the shared model for diagnostics and tests.
func (b *Qwen4ExpGPUBackend) GPUModel() *gpu.Qwen4Model { return b.model }

type qwen4GPUSequence struct {
	session *gpu.Qwen4Session
}

func (s *qwen4GPUSequence) Prefill(tokens []int32, final bool) ([]float32, error) {
	return s.session.Prefill(tokens, final)
}

func (s *qwen4GPUSequence) Decode(token int32) ([]float32, error) {
	return s.session.Decode(token)
}

func (s *qwen4GPUSequence) Snapshot() ([]byte, error) { return s.session.Snapshot() }

func (s *qwen4GPUSequence) Close() error { return s.session.Close() }

var (
	_ Backend  = (*Qwen4ExpGPUBackend)(nil)
	_ Sequence = (*qwen4GPUSequence)(nil)
)
