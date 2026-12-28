//go:build hip && linux

package core

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// AllocSpecs allocates every spec through alloc in order, stores each buffer in
// its Target, and returns the buffers in spec order.
//
// On the first failure it closes every buffer it allocated, clears the targets
// it wrote, and returns the joined error, so a partially allocated workspace
// neither leaks nor can be mistaken for a live one. A spec without a target, an
// allocator that returns neither a buffer nor an error, and an allocator that
// returns an error are all failures.
func AllocSpecs(specs []BufferSpec, alloc func(uint64) (*hip.Buffer, error)) ([]*hip.Buffer, error) {
	list := make([]*hip.Buffer, 0, len(specs))
	rollback := func(cause error) ([]*hip.Buffer, error) {
		for _, spec := range specs[:len(list)] {
			*spec.Target = nil
		}
		return nil, errors.Join(cause, CloseBuffers(list))
	}
	for i, spec := range specs {
		if spec.Target == nil {
			return rollback(fmt.Errorf("gpu: workspace buffer spec %d of %d has no target", i, len(specs)))
		}
		buf, err := alloc(spec.Bytes)
		if err != nil {
			return rollback(fmt.Errorf("gpu: allocate workspace buffer %d of %d: %w", i, len(specs), err))
		}
		if buf == nil {
			return rollback(fmt.Errorf("gpu: allocator returned no buffer and no error for workspace buffer %d of %d",
				i, len(specs)))
		}
		*spec.Target = buf
		list = append(list, buf)
	}
	return list, nil
}

// WorkspaceSwap completes an atomic workspace resize: allocate, synchronize,
// swap, bump the plan generation, and close the replaced set.
//
// The order is fixed because each step protects the one before it:
//
//  1. Sync runs before the old buffers are released, so in-flight device work on
//     the old workspace has finished before its memory is freed;
//  2. Install makes the new set live and advances the plan generation, so cached
//     plans are invalidated only once the new workspace exists;
//  3. the old set is closed only after the swap committed.
//
// A synchronization failure closes the new set and leaves the old workspace
// live and unchanged. A close failure after a successful swap is reported as a
// committed resize with a cleanup error, because the new workspace is already
// live and the caller must not retry.
type WorkspaceSwap struct {
	// Next is the freshly allocated set.
	Next []*hip.Buffer
	// Old is the live set the swap replaces.
	Old []*hip.Buffer
	// ExtraNext holds additional fresh buffers to close when the swap does not
	// commit.
	ExtraNext []*hip.Buffer
	// ExtraOld holds additional live buffers to close after the swap commits.
	ExtraOld []*hip.Buffer
	// Sync synchronizes every stream that may still hold work on Old.
	Sync func() error
	// Install makes Next live and advances the plan generation.
	Install func()
	// CommittedError is the message reported when the swap committed but
	// closing Old failed.
	CommittedError string
}

// Commit runs the swap sequence and returns its error.
func (s WorkspaceSwap) Commit() error {
	if s.Sync != nil {
		if err := s.Sync(); err != nil {
			return errors.Join(err, CloseBuffers(s.Next, s.ExtraNext...))
		}
	}
	if s.Install != nil {
		s.Install()
	}
	if err := CloseBuffers(s.Old, s.ExtraOld...); err != nil {
		msg := s.CommittedError
		if msg == "" {
			msg = "gpu: workspace swap committed but closing the old buffers failed"
		}
		return fmt.Errorf("%s: %w", msg, err)
	}
	return nil
}
