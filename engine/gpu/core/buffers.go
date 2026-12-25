//go:build hip && linux

package core

import (
	"errors"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// BufferSpec names one transient allocation: target receives the buffer and
// bytes is the requested size. Model builders collect these lists so allocation
// and admission see the same table.
type BufferSpec struct {
	Target **hip.Buffer
	Bytes  uint64
}

// CloseBuffers closes every buffer in list in reverse order and then closes any
// non-nil extra buffers, joining all cleanup errors. It is used for partially
// allocated workspaces and for releasing a replaced workspace.
func CloseBuffers(list []*hip.Buffer, extra ...*hip.Buffer) error {
	var err error
	for i := len(list) - 1; i >= 0; i-- {
		err = errors.Join(err, list[i].Close())
	}
	for _, buf := range extra {
		if buf != nil {
			err = errors.Join(err, buf.Close())
		}
	}
	return err
}

// ClosePlans closes every plan in a cache map and joins all cleanup errors.
// Callers clear or replace the map after this returns.
func ClosePlans[K comparable](plans map[K]*hip.Plan) error {
	var err error
	for _, plan := range plans {
		if plan != nil {
			err = errors.Join(err, plan.Close())
		}
	}
	return err
}

// SyncStreams synchronizes every non-nil stream in argument order and joins
// all synchronization errors.
func SyncStreams(streams ...*hip.Stream) error {
	var err error
	for _, stream := range streams {
		if stream != nil {
			err = errors.Join(err, stream.Synchronize())
		}
	}
	return err
}
