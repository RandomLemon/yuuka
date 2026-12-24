package cpu

// snapshotter is the serializable half of a CPU reference model state.
type snapshotter interface {
	Snapshot() []byte
}

// stateSequence binds CPU reference prefill and step functions to one
// request's state. The state type has no teardown, so Close only satisfies
// the Sequence contract.
type stateSequence[S snapshotter] struct {
	prefill func(tokens []int32, state S, wantLogits bool) ([]float32, error)
	step    func(token int32, state S) ([]float32, error)
	state   S
}

func (s *stateSequence[S]) Prefill(tokens []int32, final bool) ([]float32, error) {
	return s.prefill(tokens, s.state, final)
}

func (s *stateSequence[S]) Decode(token int32) ([]float32, error) {
	return s.step(token, s.state)
}

func (s *stateSequence[S]) Snapshot() ([]byte, error) { return s.state.Snapshot(), nil }

func (s *stateSequence[S]) Close() error { return nil }
