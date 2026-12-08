package serving

import "github.com/yuuka-ai/yuuka/memory"

// backendBase implements the model-derived Backend accessors that all four
// adapters return unchanged. Constructors capture the values once so the
// adapters do not restate the forwarding methods.
type backendBase struct {
	key       string
	vocabSize int
	blockSize int
	alloc     *memory.Allocator
}

// ModelKey returns the prefix-cache identity.
func (b *backendBase) ModelKey() string { return b.key }

// VocabSize returns the model vocabulary size.
func (b *backendBase) VocabSize() int { return b.vocabSize }

// BlockSize returns the KV block size.
func (b *backendBase) BlockSize() int { return b.blockSize }

// Allocator returns the shared KV block allocator.
func (b *backendBase) Allocator() *memory.Allocator { return b.alloc }

// sessionExecutor is the execution contract of a backend session. The HIP
// session types satisfy it directly, so the adapter only forwards calls.
type sessionExecutor interface {
	Prefill(tokens []int32, final bool) ([]float32, error)
	Decode(token int32) ([]float32, error)
	Snapshot() ([]byte, error)
	Close() error
}

// sessionSequence adapts a session that already implements the full execution
// contract. It keeps the adapter statically dispatched per session type.
type sessionSequence[S sessionExecutor] struct {
	session S
}

func (s *sessionSequence[S]) Prefill(tokens []int32, final bool) ([]float32, error) {
	return s.session.Prefill(tokens, final)
}

func (s *sessionSequence[S]) Decode(token int32) ([]float32, error) {
	return s.session.Decode(token)
}

func (s *sessionSequence[S]) Snapshot() ([]byte, error) { return s.session.Snapshot() }

func (s *sessionSequence[S]) Close() error { return s.session.Close() }

// snapshotter is the serializable half of a CPU reference model state.
type snapshotter interface {
	Snapshot() []byte
}

// stateModel is a CPU reference model that executes tokens against an explicit
// per-request state.
type stateModel[S any] interface {
	Prefill(tokens []int32, state S, wantLogits bool) ([]float32, error)
	Step(token int32, state S) ([]float32, error)
}

// stateSequence binds a CPU reference model to one request's state. The state
// type has no teardown, so Close only satisfies the Sequence contract.
type stateSequence[S snapshotter, M stateModel[S]] struct {
	model M
	state S
}

func (s *stateSequence[S, M]) Prefill(tokens []int32, final bool) ([]float32, error) {
	return s.model.Prefill(tokens, s.state, final)
}

func (s *stateSequence[S, M]) Decode(token int32) ([]float32, error) {
	return s.model.Step(token, s.state)
}

func (s *stateSequence[S, M]) Snapshot() ([]byte, error) { return s.state.Snapshot(), nil }

func (s *stateSequence[S, M]) Close() error { return nil }
