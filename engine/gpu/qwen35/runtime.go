//go:build hip && linux

package qwen35

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/memory"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Runtime is a single-request HIP execution backend implementing
// engine.Runtime. It owns one block table and one session over a shared Model.
type Runtime struct {
	core.RuntimeBase[*Model, *Session]
}

func (r *Runtime) isClosed() bool { return r.RuntimeBase.IsClosed() }

// New uploads model weights and builds a single-request session with a
// default KV pool and a contiguous block table covering capacity positions.
func New(model *modelqwen35.Model, capacity int) (*Runtime, error) {
	return NewWithKVType(model, capacity, core.DefaultKVType)
}

// NewWithKVType is New with an explicit KV pool storage type.
func NewWithKVType(model *modelqwen35.Model, capacity int, kvType tensor.DType) (*Runtime, error) {
	return newRuntime(model, capacity, core.Options{KVType: kvType, KVTypeSet: true}, Qwen35Options{})
}

// NewWithOptions opens a single-request runtime with explicit execution
// options. The runtime derives page geometry from the requested capacity.
func NewWithOptions(model *modelqwen35.Model, capacity int, opts core.Options, route Qwen35Options) (*Runtime, error) {
	return newRuntime(model, capacity, opts, route)
}

// newRuntime is NewWithKVType with dispatch overrides for tests and A/B
// measurement. Pool geometry is derived from capacity.
func newRuntime(model *modelqwen35.Model, capacity int, opts core.Options, route Qwen35Options) (*Runtime, error) {
	if model == nil {
		return nil, fmt.Errorf("gpu: model is required")
	}
	if capacity <= 0 || capacity > model.Config.ContextLength {
		return nil, fmt.Errorf("gpu: invalid context capacity %d", capacity)
	}
	blockSize := 16
	if capacity < blockSize {
		blockSize = capacity
	}
	blocks := (capacity + blockSize - 1) / blockSize
	chunk := opts.PrefillChunk
	if chunk <= 0 {
		chunk = defaultPrefillChunk
	}
	chunk = min(chunk, capacity)
	opts.Blocks = blocks
	opts.BlockSize = blockSize
	opts.PrefillChunk = chunk
	m, err := Open(model, opts, route)
	if err != nil {
		return nil, err
	}
	table := memory.NewTable(m.Alloc)
	if err := table.Cover(capacity); err != nil {
		_ = m.Close()
		return nil, errors.Join(err, table.Release())
	}
	session, err := m.NewSession(table, 0, nil, core.SessionOptions{
		Capacity:      capacity,
		EnableGraph:   opts.EnableGraph,
		GraphMinSteps: opts.GraphMinSteps,
		Trace:         true,
	})
	if err != nil {
		_ = m.Close()
		return nil, errors.Join(err, table.Release())
	}
	return &Runtime{RuntimeBase: core.RuntimeBase[*Model, *Session]{
		Model: m, Session: session, Table: table,
		ClosedMessage: "gpu: runtime is closed",
	}}, nil
}

// SetPrefillChunk selects the prompt chunk size. It clamps the request to the
// runtime capacity and maxPrefillChunk, reallocates chunk buffers, and rebuilds
// cached plans.
func (r *Runtime) SetPrefillChunk(rows int) error {
	if r == nil || r.isClosed() {
		return fmt.Errorf("runtime is closed")
	}
	if rows <= 0 {
		return fmt.Errorf("prefill chunk %d must be positive", rows)
	}
	if rows > maxPrefillChunk {
		rows = maxPrefillChunk
	}
	if cap := r.Capacity(); rows > cap {
		rows = cap
	}
	return r.Model.SetPrefillChunk(rows)
}

// Reset clears recurrent state and returns the position to zero, propagating
// session reset errors (including a closed session) to the caller.
func (r *Runtime) Reset() error {
	if r == nil {
		return fmt.Errorf("gpu: runtime is closed")
	}
	return r.RuntimeBase.Reset()
}

// Forward processes a prompt and returns the logits for its last token.
func (r *Runtime) Forward(tokens []int32) ([]float32, error) {
	if r == nil {
		return nil, fmt.Errorf("runtime is closed")
	}
	return r.RuntimeBase.Forward(tokens)
}

// Step processes one token and returns its logits.
func (r *Runtime) Step(token int32) ([]float32, error) {
	if r == nil {
		return nil, fmt.Errorf("runtime is closed")
	}
	return r.RuntimeBase.Step(token)
}

// PrefillLogits returns logits for every position in tokens.
func (r *Runtime) PrefillLogits(tokens []int32) ([][]float32, error) {
	if r == nil {
		return nil, fmt.Errorf("runtime is closed")
	}
	return r.RuntimeBase.PrefillLogits(tokens)
}

// SnapshotState captures recurrent state and the current position.
func (r *Runtime) SnapshotState() ([]byte, int, error) {
	if r == nil {
		return nil, 0, fmt.Errorf("runtime is closed")
	}
	if err := r.RuntimeBase.CheckOpen(); err != nil {
		return nil, 0, err
	}
	data, err := r.RuntimeBase.Session.Snapshot()
	if err != nil {
		return nil, 0, err
	}
	return data, r.RuntimeBase.Session.Position(), nil
}

// RestoreState restores recurrent state and rewinds to position.
func (r *Runtime) RestoreState(data []byte, position int) error {
	if r == nil {
		return fmt.Errorf("runtime is closed")
	}
	if err := r.RuntimeBase.CheckOpen(); err != nil {
		return err
	}
	if err := r.RuntimeBase.Session.Restore(data); err != nil {
		return err
	}
	return r.RuntimeBase.Session.SetPosition(position)
}

// ForwardTrace returns logits and per-layer hidden state for the last token.
func (r *Runtime) ForwardTrace(tokens []int32) ([]float32, [][]float32, error) {
	if r == nil {
		return nil, nil, fmt.Errorf("runtime is closed")
	}
	return r.RuntimeBase.ForwardTrace(tokens)
}

// ProfileStep executes one token with per-operation HIP events.
func (r *Runtime) ProfileStep(token int32) ([]hip.OpTime, error) {
	if r == nil {
		return nil, fmt.Errorf("runtime is closed")
	}
	return r.RuntimeBase.ProfileStep(token)
}

// Capacity returns the reserved token positions.
func (r *Runtime) Capacity() int {
	if r == nil {
		return 0
	}
	return r.RuntimeBase.Capacity()
}

// DeviceArchitecture returns the cached GCN architecture of the HIP device.
func (r *Runtime) DeviceArchitecture() string { return r.Model.Device.Info().GCNArch }

// VocabSize returns the model vocabulary size.
func (r *Runtime) VocabSize() int { return r.Model.config.VocabSize }

// Close releases the session, block table, and model allocations. It is
// idempotent.
func (r *Runtime) Close() error {
	if r == nil {
		return nil
	}
	return r.RuntimeBase.Close()
}

var _ engine.Runtime = (*Runtime)(nil)

// The runtime implements the speculative surface (per-position logits plus
// snapshot and restore), and engine.Generate selects it with a runtime type
// assertion. Pin it here so a signature drift fails the build instead of
// silently degrading to prompt-lookup drafting.
var _ engine.SpeculativeRuntime = (*Runtime)(nil)
