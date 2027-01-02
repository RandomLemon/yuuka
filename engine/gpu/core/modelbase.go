//go:build hip && linux

package core

import (
	"errors"
	"fmt"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
)

// ModelBase owns the device-handle, lock, allocator, allocation-list, and
// weight-table state shared by the GPU model implementations. Architecture
// models embed it and keep only their model-specific buffers and streams.
type ModelBase struct {
	// Device is the HIP device that owns the model allocations.
	Device *hip.Device
	// Stream is the main model execution stream.
	Stream *hip.Stream
	// Event is the model completion event used by plan submissions.
	Event *hip.Event
	// StepMu serializes model and session operations.
	StepMu sync.Mutex
	// Closed reports whether Close has released the model.
	Closed bool
	// Active is the number of live sessions on the model.
	Active int
	// Alloc is the KV block allocator.
	Alloc *memory.Allocator
	// All tracks model-lifetime device buffers closed by CloseBuffers.
	All []*hip.Buffer
	// Weights maps GGUF tensor names to packed device weights.
	Weights map[string]Weight
}

// AllocDevice allocates a model-lifetime buffer and records it for Close.
func (b *ModelBase) AllocDevice(bytes uint64) (*hip.Buffer, error) {
	if bytes == 0 {
		return nil, fmt.Errorf("gpu: zero-byte allocation")
	}
	buf, err := b.Device.Alloc(bytes)
	if err != nil {
		return nil, err
	}
	b.All = append(b.All, buf)
	return buf, nil
}

// AllocTransient allocates a session-owned buffer that is not tracked in the
// model lifetime list. The session is responsible for closing it.
func (b *ModelBase) AllocTransient(bytes uint64) (*hip.Buffer, error) {
	if bytes == 0 {
		return nil, fmt.Errorf("gpu: zero-byte allocation")
	}
	return b.Device.Alloc(bytes)
}

// Weight returns the named device weight or an explicit missing-weight error.
func (b *ModelBase) Weight(name string) (Weight, error) {
	w, ok := b.Weights[name]
	if !ok {
		return Weight{}, fmt.Errorf("gpu: missing device weight %q", name)
	}
	return w, nil
}

// CloseBuffers closes the recorded model-lifetime buffers in reverse order.
func (b *ModelBase) CloseBuffers() error {
	var err error
	for i := len(b.All) - 1; i >= 0; i-- {
		err = errors.Join(err, b.All[i].Close())
	}
	b.All = nil
	return err
}

// BlockCopy describes one KV pool whose blocks are copied as a unit.
type BlockCopy struct {
	Buf        *hip.Buffer
	BlockBytes uint64
}

// CopyKVBlocks copies every non-nil block span from src to dst and waits for
// the stream when at least one span was submitted.
func (b *ModelBase) CopyKVBlocks(dst, src int, copies []BlockCopy) error {
	copied := false
	for _, c := range copies {
		if c.Buf == nil || c.BlockBytes == 0 {
			continue
		}
		if err := b.Device.CopyBuffer(b.Stream, c.Buf, uint64(dst)*c.BlockBytes,
			c.Buf, uint64(src)*c.BlockBytes, c.BlockBytes, nil); err != nil {
			return errors.Join(err, b.Stream.Synchronize())
		}
		copied = true
	}
	if !copied {
		return nil
	}
	return b.Stream.Synchronize()
}
