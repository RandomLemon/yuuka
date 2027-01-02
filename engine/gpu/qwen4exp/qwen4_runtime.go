//go:build hip && linux

package qwen4exp

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/memory"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Qwen4Runtime runs a single request through the qwen4exp HIP decode plan.
// The caller keeps the GGUF reader open for the runtime's lifetime.
type Qwen4Runtime struct {
	core.RuntimeBase[*Qwen4Model, *Qwen4Session]
}

func (r *Qwen4Runtime) isClosed() bool { return r.RuntimeBase.IsClosed() }

// DefaultStopTokens implements engine.DefaultStopTokenProvider.
func (r *Qwen4Runtime) DefaultStopTokens() []int32 {
	if r == nil || r.Model == nil {
		return nil
	}
	return r.Model.DefaultStopTokens()
}

var _ engine.Runtime = (*Qwen4Runtime)(nil)
var _ engine.SpeculativeRuntime = (*Qwen4Runtime)(nil)
var _ engine.MTPRuntime = (*Qwen4Runtime)(nil)
var _ engine.DefaultStopTokenProvider = (*Qwen4Runtime)(nil)

// NewQwen4Runtime opens a single request with the default F16 KV format.
func NewQwen4Runtime(model *modelqwen4exp.Model, capacity int) (*Qwen4Runtime, error) {
	return NewQwen4RuntimeWithOptions(model, capacity, core.Options{}, Qwen4ExpOptions{})
}

// NewQwen4RuntimeWithKVType opens a single request with explicit KV storage.
func NewQwen4RuntimeWithKVType(model *modelqwen4exp.Model, capacity int, kvType tensor.DType) (*Qwen4Runtime, error) {
	return NewQwen4RuntimeWithOptions(model, capacity, core.Options{KVType: kvType, KVTypeSet: true}, Qwen4ExpOptions{})
}

func qwen4KVGeometry(cfg *modelqwen4exp.Config, capacity int) (blockSize, blocks int, err error) {
	if cfg == nil || capacity <= 0 || capacity > math.MaxInt32 || int64(capacity) > cfg.ContextLength {
		return 0, 0, fmt.Errorf("gpu: invalid qwen4exp model or capacity %d", capacity)
	}
	// The device plans index pages and tails with int32 arithmetic, so reject
	// ratios the shared page geometry would otherwise accept.
	for _, ratio := range cfg.AllRatios() {
		if ratio < 0 || (ratio != 0 && (ratio < 2 || ratio > math.MaxInt32)) {
			return 0, 0, fmt.Errorf("gpu: invalid qwen4exp compression ratio %d", ratio)
		}
	}
	blockSize, blocks, err = cfg.KVPageGeometry(capacity)
	if err != nil {
		return 0, 0, err
	}
	if blockSize > math.MaxInt32 {
		return 0, 0, fmt.Errorf("gpu: qwen4exp page alignment exceeds the device plan range")
	}
	return blockSize, blocks, nil
}

// NewQwen4RuntimeWithOptions opens a single request with the specified HIP options.
func NewQwen4RuntimeWithOptions(model *modelqwen4exp.Model, capacity int, opts core.Options, q4 Qwen4ExpOptions) (*Qwen4Runtime, error) {
	if model == nil {
		return nil, fmt.Errorf("gpu: invalid qwen4exp model or capacity %d", capacity)
	}
	blockSize, blocks, err := qwen4KVGeometry(model.Config, capacity)
	if err != nil {
		return nil, err
	}
	if opts.PrefillChunk <= 0 {
		opts.PrefillChunk = defaultPrefillChunk
	}
	opts.PrefillChunk = min(opts.PrefillChunk, capacity)
	opts.BlockSize = blockSize
	opts.Blocks = blocks
	m, err := OpenQwen4(model, opts, q4)
	if err != nil {
		return nil, err
	}
	table := memory.NewTable(m.Alloc)
	if err := table.Cover(capacity); err != nil {
		return nil, errors.Join(err, table.Release(), m.Close())
	}
	s, err := m.NewSession(table, 0, nil, core.SessionOptions{Capacity: capacity, Trace: true,
		TraceQSASelection: q4.Tuning.Attention.TraceQSASelection})
	if err != nil {
		return nil, errors.Join(err, table.Release(), m.Close())
	}
	return &Qwen4Runtime{RuntimeBase: core.RuntimeBase[*Qwen4Model, *Qwen4Session]{
		Model: m, Session: s, Table: table,
		ClosedMessage: "gpu: qwen4 runtime is closed",
	}}, nil
}

// Reset rewinds the request and returns any device reset failure directly.
func (r *Qwen4Runtime) Reset() error {
	if r == nil {
		return fmt.Errorf("gpu: qwen4 runtime is closed")
	}
	return r.RuntimeBase.Reset()
}

// Forward processes a prompt in chunks and returns logits for the last token.
func (r *Qwen4Runtime) Forward(tokens []int32) ([]float32, error) {
	if r == nil {
		return nil, fmt.Errorf("gpu: qwen4 runtime is closed")
	}
	return r.RuntimeBase.Forward(tokens)
}

// PrefillChunk returns the maximum number of prompt rows per submission.
func (r *Qwen4Runtime) PrefillChunk() int { return r.Model.PrefillChunk() }

// SetPrefillChunk resizes the prompt workspace within the context capacity.
func (r *Qwen4Runtime) SetPrefillChunk(rows int) error {
	return r.Model.SetPrefillChunk(min(rows, r.Capacity()))
}

// SetMoEVerifySelected toggles the small-batch selected-expert verify route for
// subsequent submissions. It invalidates cached prefill plans.
// Benchmark-only override; rejected while more than one session shares the model.
func (r *Qwen4Runtime) SetMoEVerifySelected(enabled bool) error {
	return r.Model.SetMoEVerifySelected(enabled)
}

// SetMTPAdaptiveDepth toggles the acceptance-adaptive MTP draft length.
// Benchmark-only override; rejected while more than one session shares the model.
func (r *Qwen4Runtime) SetMTPAdaptiveDepth(enabled bool) error {
	return r.Model.SetMTPAdaptiveDepth(enabled)
}

// DeviceArchitecture returns the device's architecture name.
func (r *Qwen4Runtime) DeviceArchitecture() string { return r.Model.DeviceArchitecture() }

// QSASelection returns one sparse layer's selected KV blocks for the last
// chunk. NewQwen4RuntimeWithOptions must set TraceQSASelection.
func (r *Qwen4Runtime) QSASelection(layer, rows int, budget int64) ([]float32, error) {
	return r.Session.QSASelection(layer, rows, budget)
}

// ProfileChunk processes one prompt chunk and reports per-operation timings.
func (r *Qwen4Runtime) ProfileChunk(tokens []int32, final bool) ([]hip.OpTime, error) {
	return r.Session.ProfileChunk(tokens, final)
}

// Step consumes one token and returns the session's logits.
func (r *Qwen4Runtime) Step(token int32) ([]float32, error) {
	if r == nil {
		return nil, fmt.Errorf("gpu: qwen4 runtime is closed")
	}
	return r.RuntimeBase.Step(token)
}

// ForwardTrace returns last-token logits and each layer's residual streams.
func (r *Qwen4Runtime) ForwardTrace(tokens []int32) ([]float32, [][]float32, error) {
	if r == nil {
		return nil, nil, fmt.Errorf("gpu: qwen4 runtime is closed")
	}
	return r.RuntimeBase.ForwardTrace(tokens)
}

// HasMTP reports whether the loaded qwen4exp model carries an MTP draft block.
func (r *Qwen4Runtime) HasMTP() bool {
	return r.Model != nil && r.Model.config.MTPCompressRatio != 0 &&
		r.Model.config.NextNPredictLayers != 0
}

// GenerateMTP runs the session's device-resident MTP speculative decode loop
// and delivers accepted tokens to emit. It resets the runtime before prefill.
func (r *Qwen4Runtime) GenerateMTP(ctx context.Context, prompt []int32, maxTokens, maxDraft int,
	emit func(int32) (bool, error)) (int, int, time.Duration, error) {
	drafted, accepted, prefill, _, err := r.Session.MTPDecodeEmit(ctx, prompt, maxTokens, maxDraft, emit)
	return drafted, accepted, prefill, err
}

// ProfileStep advances one token and reports per-operation device timings.
func (r *Qwen4Runtime) ProfileStep(token int32) ([]hip.OpTime, error) {
	if r == nil {
		return nil, fmt.Errorf("gpu: qwen4 runtime is closed")
	}
	return r.RuntimeBase.ProfileStep(token)
}

// PrefillLogits returns independent logit rows for every token.
func (r *Qwen4Runtime) PrefillLogits(tokens []int32) ([][]float32, error) {
	if r == nil {
		return nil, fmt.Errorf("gpu: qwen4 runtime is closed")
	}
	return r.RuntimeBase.PrefillLogits(tokens)
}

// SnapshotState returns the YQ4S payload and its position.
func (r *Qwen4Runtime) SnapshotState() ([]byte, int, error) {
	r.Model.StepMu.Lock()
	defer r.Model.StepMu.Unlock()
	data, err := r.Session.snapshot()
	if err != nil {
		return nil, 0, err
	}
	return data, r.Session.Pos, nil
}

// RestoreState restores non-paged state and rewinds to position.
func (r *Qwen4Runtime) RestoreState(data []byte, position int) error {
	return r.Session.RestoreAt(data, position)
}

// Capacity returns the logical context capacity.
func (r *Qwen4Runtime) Capacity() int {
	if r == nil {
		return 0
	}
	return r.RuntimeBase.Capacity()
}

// VocabSize returns the model vocabulary size.
func (r *Qwen4Runtime) VocabSize() int { return int(r.Model.config.VocabSize) }

// MemoryUsage returns the persistent model allocation budget.
func (r *Qwen4Runtime) MemoryUsage() Qwen4MemoryUsage { return r.Model.MemoryUsage() }

// Close releases session, pages, and model resources.
func (r *Qwen4Runtime) Close() error {
	if r == nil {
		return nil
	}
	return r.RuntimeBase.Close()
}
