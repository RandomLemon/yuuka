//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Qwen4Runtime runs a single request through the qwen4exp HIP decode plan.
// The caller keeps the GGUF reader open for the runtime's lifetime.
type Qwen4Runtime struct {
	model   *Qwen4Model
	session *Qwen4Session
	table   *memory.Table
	closed  bool
}

var _ engine.Runtime = (*Qwen4Runtime)(nil)
var _ engine.SpeculativeRuntime = (*Qwen4Runtime)(nil)

// NewQwen4Runtime opens a single request with the default F16 KV format.
func NewQwen4Runtime(reader *gguf.Reader, model *qwen4exp.Model, capacity int) (*Qwen4Runtime, error) {
	return NewQwen4RuntimeWithOptions(reader, model, capacity, Options{}, Qwen4ExpOptions{})
}

// NewQwen4RuntimeWithKVType opens a single request with explicit KV storage.
func NewQwen4RuntimeWithKVType(reader *gguf.Reader, model *qwen4exp.Model, capacity int, kvType tensor.DType) (*Qwen4Runtime, error) {
	return NewQwen4RuntimeWithOptions(reader, model, capacity, Options{KVType: kvType, KVTypeSet: true}, Qwen4ExpOptions{})
}

func qwen4KVGeometry(cfg *qwen4exp.Config, capacity int) (blockSize, blocks int, err error) {
	if cfg == nil || capacity <= 0 || capacity > math.MaxInt32 || int64(capacity) > cfg.ContextLength {
		return 0, 0, fmt.Errorf("gpu: invalid qwen4exp model or capacity %d", capacity)
	}
	alignment := int64(1)
	for _, ratio := range qwen4Ratios(cfg) {
		if ratio == 0 {
			continue
		}
		if ratio < 2 || ratio > math.MaxInt32 {
			return 0, 0, fmt.Errorf("gpu: invalid qwen4exp compression ratio %d", ratio)
		}
		a, b := alignment, ratio
		for b != 0 {
			a, b = b, a%b
		}
		alignment = alignment / a * ratio
		if alignment > math.MaxInt32 {
			return 0, 0, fmt.Errorf("gpu: qwen4exp page alignment exceeds the device plan range")
		}
	}
	blockSize = ((min(16, capacity)-1)/int(alignment) + 1) * int(alignment)
	blocks = (capacity-1)/blockSize + 1
	return blockSize, blocks, nil
}

// NewQwen4RuntimeWithOptions opens a single request with the specified HIP options.
func NewQwen4RuntimeWithOptions(reader *gguf.Reader, model *qwen4exp.Model, capacity int, opts Options, q4 Qwen4ExpOptions) (*Qwen4Runtime, error) {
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
	m, err := OpenQwen4(reader, model, opts, q4)
	if err != nil {
		return nil, err
	}
	table := memory.NewTable(m.alloc)
	if err := table.Cover(capacity); err != nil {
		table.Release()
		return nil, errors.Join(err, m.Close())
	}
	s, err := m.NewSession(table, 0, nil, SessionOptions{Capacity: capacity, Trace: true,
		TraceQSASelection: q4.TraceQSASelection})
	if err != nil {
		table.Release()
		return nil, errors.Join(err, m.Close())
	}
	return &Qwen4Runtime{model: m, session: s, table: table}, nil
}

// Reset rewinds the request. Device reset failures are retained by the session
// and reported on the next operation.
func (r *Qwen4Runtime) Reset() { _ = r.session.Reset() }

// Forward processes a prompt in chunks and returns logits for the last token.
func (r *Qwen4Runtime) Forward(tokens []int32) ([]float32, error) {
	return r.session.Prefill(tokens, true)
}

// PrefillChunk returns the maximum number of prompt rows per submission.
func (r *Qwen4Runtime) PrefillChunk() int { return r.model.PrefillChunk() }

// SetPrefillChunk resizes the prompt workspace within the context capacity.
func (r *Qwen4Runtime) SetPrefillChunk(rows int) error {
	return r.model.SetPrefillChunk(min(rows, r.Capacity()))
}

// SetMoEVerifySelected toggles the small-batch selected-expert verify route for
// subsequent submissions. It invalidates cached prefill plans.
func (r *Qwen4Runtime) SetMoEVerifySelected(enabled bool) error {
	return r.model.SetMoEVerifySelected(enabled)
}

// SetMTPAdaptiveDepth toggles the acceptance-adaptive MTP draft length.
func (r *Qwen4Runtime) SetMTPAdaptiveDepth(enabled bool) error {
	return r.model.SetMTPAdaptiveDepth(enabled)
}

// DeviceArchitecture returns the device's architecture name.
func (r *Qwen4Runtime) DeviceArchitecture() string { return r.model.DeviceArchitecture() }

// QSASelection returns one sparse layer's selected KV blocks for the last
// chunk. NewQwen4RuntimeWithOptions must set TraceQSASelection.
func (r *Qwen4Runtime) QSASelection(layer, rows int, budget int64) ([]float32, error) {
	return r.session.QSASelection(layer, rows, budget)
}

// ProfileChunk processes one prompt chunk and reports per-operation timings.
func (r *Qwen4Runtime) ProfileChunk(tokens []int32, final bool) ([]hip.OpTime, error) {
	return r.session.ProfileChunk(tokens, final)
}

// Step consumes one token and returns the session's logits.
func (r *Qwen4Runtime) Step(token int32) ([]float32, error) { return r.session.Decode(token) }

// ForwardTrace returns last-token logits and each layer's residual streams.
func (r *Qwen4Runtime) ForwardTrace(tokens []int32) ([]float32, [][]float32, error) {
	return r.session.ForwardTrace(tokens)
}

// ProfileStep advances one token and reports per-operation device timings.
func (r *Qwen4Runtime) ProfileStep(token int32) ([]hip.OpTime, error) {
	return r.session.ProfileStep(token)
}

// PrefillLogits returns independent logit rows for every token.
func (r *Qwen4Runtime) PrefillLogits(tokens []int32) ([][]float32, error) {
	return r.session.PrefillLogits(tokens)
}

// SnapshotState returns the YQ4S payload and its position.
func (r *Qwen4Runtime) SnapshotState() ([]byte, int, error) {
	r.model.stepMu.Lock()
	defer r.model.stepMu.Unlock()
	data, err := r.session.snapshot()
	if err != nil {
		return nil, 0, err
	}
	return data, r.session.position, nil
}

// RestoreState restores non-paged state and rewinds to position.
func (r *Qwen4Runtime) RestoreState(data []byte, position int) error {
	return r.session.RestoreAt(data, position)
}

// Capacity returns the logical context capacity.
func (r *Qwen4Runtime) Capacity() int { return r.session.Capacity() }

// VocabSize returns the model vocabulary size.
func (r *Qwen4Runtime) VocabSize() int { return int(r.model.config.VocabSize) }

// MemoryUsage returns the persistent model allocation budget.
func (r *Qwen4Runtime) MemoryUsage() Qwen4MemoryUsage { return r.model.MemoryUsage() }

// Close releases session, pages, and model resources.
func (r *Qwen4Runtime) Close() error {
	if r == nil || r.closed {
		return nil
	}
	r.closed = true
	err := r.session.Close()
	r.table.Release()
	return errors.Join(err, r.model.Close())
}
