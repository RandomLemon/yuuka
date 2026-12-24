// Package cpu adapts the loaded CPU reference models to the generation
// runtime surface. Stateless operators live in backend/cpu; per-request CPU
// reference State/KVPool types and forward functions live in model/<arch>/ref
// and are shared by this runtime and the CPU serving backends.
package cpu

import (
	"fmt"
	qwen35ref "github.com/yuuka-ai/yuuka/model/qwen35/ref"
	qwen4ref "github.com/yuuka-ai/yuuka/model/qwen4exp/ref"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
)

// Runtime executes one Qwen3.5 request against the CPU reference model.
type Runtime struct {
	model  *qwen35.Model
	state  *qwen35ref.State
	closed bool
}

// NewRuntime binds a loaded model to a fresh request state with the requested
// KV storage format. capacity must not exceed the model context length.
func NewRuntime(model *qwen35.Model, capacity int, format qwen35.KVFormat) (*Runtime, error) {
	if model == nil {
		return nil, fmt.Errorf("cpu: qwen35 model is required")
	}
	state, err := qwen35ref.NewStateWithFormat(model.Config, capacity, format)
	if err != nil {
		return nil, err
	}
	return &Runtime{model: model, state: state}, nil
}

// Reset restarts the request at position zero. It returns an error on a closed
// runtime.
func (r *Runtime) Reset() error {
	if r == nil || r.closed {
		return fmt.Errorf("cpu: runtime is closed")
	}
	r.state.Reset()
	return nil
}

// Forward processes prompt tokens and returns the final token's logits.
func (r *Runtime) Forward(tokens []int32) ([]float32, error) {
	return qwen35ref.Forward(r.model, tokens, r.state)
}

// Step feeds one token and returns logits for the next position.
func (r *Runtime) Step(token int32) ([]float32, error) {
	return qwen35ref.Step(r.model, token, r.state)
}

// Capacity returns the state's token capacity.
func (r *Runtime) Capacity() int { return r.state.Capacity }

// VocabSize returns the model vocabulary size.
func (r *Runtime) VocabSize() int { return r.model.Config.VocabSize }

// Close releases runtime-owned resources. The shared model stays open. It is
// idempotent.
func (r *Runtime) Close() error {
	if r != nil {
		r.closed = true
	}
	return nil
}

// PrefillLogits returns independent logits for every token.
func (r *Runtime) PrefillLogits(tokens []int32) ([][]float32, error) {
	return qwen35ref.PrefillLogits(r.model, tokens, r.state)
}

// SnapshotState returns the nonpaged state and its absolute position.
func (r *Runtime) SnapshotState() ([]byte, int, error) {
	return r.state.Snapshot(), r.state.Pos, nil
}

// RestoreState restores the nonpaged state and sets the absolute position.
func (r *Runtime) RestoreState(data []byte, position int) error {
	if err := r.state.Restore(data); err != nil {
		return err
	}
	return r.state.SetPos(position)
}

// DefaultStopTokens implements engine.DefaultStopTokenProvider for qwen4exp.
func (r *Qwen4Runtime) DefaultStopTokens() []int32 {
	if r == nil || r.model == nil || r.model.Config == nil {
		return nil
	}
	return r.model.Config.DefaultStopTokens()
}

// Qwen4Runtime executes one Qwen3.8-Flash-Next request against the CPU
// reference model.
type Qwen4Runtime struct {
	model  *qwen4exp.Model
	state  *qwen4ref.State
	closed bool
}

// NewQwen4Runtime binds a loaded model to a fresh request state with the
// requested main KV storage format.
func NewQwen4Runtime(model *qwen4exp.Model, capacity int, format memory.KVFormat) (*Qwen4Runtime, error) {
	if model == nil || model.Config == nil {
		return nil, fmt.Errorf("cpu: qwen4exp model is required")
	}
	state, err := qwen4ref.NewStateWithFormat(model.Config, capacity, format)
	if err != nil {
		return nil, err
	}
	return &Qwen4Runtime{model: model, state: state}, nil
}

// Reset restarts the request at position zero. It returns an error on a closed
// runtime.
func (r *Qwen4Runtime) Reset() error {
	if r == nil || r.closed {
		return fmt.Errorf("cpu: runtime is closed")
	}
	r.state.Reset()
	return nil
}

// Forward processes prompt tokens and returns the final token's logits.
func (r *Qwen4Runtime) Forward(tokens []int32) ([]float32, error) {
	return qwen4ref.Forward(r.model, tokens, r.state)
}

// Step feeds one token and returns logits for the next position.
func (r *Qwen4Runtime) Step(token int32) ([]float32, error) {
	return qwen4ref.Step(r.model, token, r.state)
}

// Capacity returns the state's token capacity.
func (r *Qwen4Runtime) Capacity() int { return r.state.Capacity }

// VocabSize returns the model vocabulary size.
func (r *Qwen4Runtime) VocabSize() int { return int(r.model.Config.VocabSize) }

// Close releases runtime-owned resources. The shared model stays open. It is
// idempotent.
func (r *Qwen4Runtime) Close() error {
	if r != nil {
		r.closed = true
	}
	return nil
}

// PrefillLogits returns independent logits for every token.
func (r *Qwen4Runtime) PrefillLogits(tokens []int32) ([][]float32, error) {
	return qwen4ref.PrefillLogits(r.model, tokens, r.state)
}

// SnapshotState returns the YQ4S payload and its absolute position.
func (r *Qwen4Runtime) SnapshotState() ([]byte, int, error) {
	return r.state.Snapshot(), r.state.Pos, nil
}

// RestoreState restores a YQ4S snapshot and its absolute position.
func (r *Qwen4Runtime) RestoreState(data []byte, position int) error {
	return r.state.RestoreAt(data, position)
}
