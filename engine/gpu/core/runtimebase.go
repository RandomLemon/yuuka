//go:build hip && linux

package core

import (
	"errors"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
)

// RuntimeModel is the model surface RuntimeBase closes.
type RuntimeModel interface {
	Close() error
}

// RuntimeSession is the session surface RuntimeBase delegates to.
type RuntimeSession interface {
	Reset() error
	Prefill(tokens []int32, final bool) ([]float32, error)
	Decode(token int32) ([]float32, error)
	PrefillLogits(tokens []int32) ([][]float32, error)
	ForwardTrace(tokens []int32) ([]float32, [][]float32, error)
	ProfileStep(token int32) ([]hip.OpTime, error)
	Capacity() int
	Close() error
}

// RuntimeBase owns the closed state, mutex, model/session handles, and block
// table shared by the single-request HIP runtimes.
type RuntimeBase[M RuntimeModel, S RuntimeSession] struct {
	// Mu guards Closed.
	Mu sync.Mutex
	// Closed reports whether Close has released the runtime.
	Closed bool
	// Model is the runtime-owned model.
	Model M
	// Session is the single-request session.
	Session S
	// Table is the runtime-owned KV block table.
	Table *memory.Table
	// ClosedMessage is returned by CheckOpen after Close.
	ClosedMessage string
}

// IsClosed reports whether the runtime is closed.
func (b *RuntimeBase[M, S]) IsClosed() bool {
	if b == nil {
		return true
	}
	b.Mu.Lock()
	defer b.Mu.Unlock()
	return b.Closed
}

// CheckOpen returns the runtime's closed error when it is closed or nil.
func (b *RuntimeBase[M, S]) CheckOpen() error {
	msg := "runtime is closed"
	if b != nil && b.ClosedMessage != "" {
		msg = b.ClosedMessage
	}
	if b.IsClosed() {
		return errors.New(msg)
	}
	return nil
}

// Reset delegates to the session after checking the closed state.
func (b *RuntimeBase[M, S]) Reset() error {
	if err := b.CheckOpen(); err != nil {
		return err
	}
	return b.Session.Reset()
}

// Forward delegates to the session after checking the closed state.
func (b *RuntimeBase[M, S]) Forward(tokens []int32) ([]float32, error) {
	if err := b.CheckOpen(); err != nil {
		return nil, err
	}
	return b.Session.Prefill(tokens, true)
}

// Step delegates to the session after checking the closed state.
func (b *RuntimeBase[M, S]) Step(token int32) ([]float32, error) {
	if err := b.CheckOpen(); err != nil {
		return nil, err
	}
	return b.Session.Decode(token)
}

// PrefillLogits delegates to the session after checking the closed state.
func (b *RuntimeBase[M, S]) PrefillLogits(tokens []int32) ([][]float32, error) {
	if err := b.CheckOpen(); err != nil {
		return nil, err
	}
	return b.Session.PrefillLogits(tokens)
}

// ForwardTrace delegates to the session after checking the closed state.
func (b *RuntimeBase[M, S]) ForwardTrace(tokens []int32) ([]float32, [][]float32, error) {
	if err := b.CheckOpen(); err != nil {
		return nil, nil, err
	}
	return b.Session.ForwardTrace(tokens)
}

// ProfileStep delegates to the session after checking the closed state.
func (b *RuntimeBase[M, S]) ProfileStep(token int32) ([]hip.OpTime, error) {
	if err := b.CheckOpen(); err != nil {
		return nil, err
	}
	return b.Session.ProfileStep(token)
}

// Capacity returns the session's logical capacity, or zero for a nil base.
func (b *RuntimeBase[M, S]) Capacity() int {
	if b == nil {
		return 0
	}
	return b.Session.Capacity()
}

// Close releases the session, block table, and model exactly once.
func (b *RuntimeBase[M, S]) Close() error {
	if b == nil {
		return nil
	}
	b.Mu.Lock()
	if b.Closed {
		b.Mu.Unlock()
		return nil
	}
	b.Closed = true
	b.Mu.Unlock()
	err := b.Session.Close()
	if b.Table != nil {
		err = errors.Join(err, b.Table.Release())
	}
	err = errors.Join(err, b.Model.Close())
	return err
}
