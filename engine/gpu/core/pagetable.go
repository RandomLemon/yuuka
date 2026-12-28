//go:build hip && linux

package core

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
)

// PageBlocksForCapacity returns the number of pool pages a session of capacity
// positions needs when one page holds blockSize positions.
func PageBlocksForCapacity(capacity, blockSize int) int {
	if capacity <= 0 || blockSize <= 0 {
		return 0
	}
	return (capacity + blockSize - 1) / blockSize
}

// BindPageTable validates a session's block table against the model pool and
// uploads its page ids into a fresh device buffer.
//
// The checks are the ones a session must not skip:
//
//   - the table comes from the model's allocator, because a foreign table
//     indexes a different pool and its page ids would address unrelated KV
//     memory;
//   - the table maps at least the pages the requested capacity needs, so no
//     position the session admits is unmapped;
//   - every page id is inside the pool and appears once, because two logical
//     positions may not share one KV page.
//
// The id buffer is allocated through alloc, so a session can keep tracking its
// own buffers. Ownership: the helper owns the buffer it allocated until it
// returns without error; on any failure it closes that buffer and returns the
// error, so a caller never has to release a partial binding.
func BindPageTable(dev *hip.Device, table *memory.Table, want *memory.Allocator,
	poolBlocks, blockSize, capacity int, alloc func(uint64) (*hip.Buffer, error)) (*hip.Buffer, error) {
	if table == nil {
		return nil, fmt.Errorf("gpu: block table is required")
	}
	if want == nil || table.Allocator() != want {
		return nil, fmt.Errorf("gpu: block table must come from the model allocator")
	}
	nblocks := PageBlocksForCapacity(capacity, blockSize)
	if nblocks <= 0 {
		return nil, fmt.Errorf("gpu: capacity %d with block size %d maps no pages", capacity, blockSize)
	}
	blocks := table.Blocks()
	if len(blocks) < nblocks {
		return nil, fmt.Errorf("gpu: block table maps %d blocks, need %d", len(blocks), nblocks)
	}
	ids := make([]int32, nblocks)
	seen := make(map[int]bool, nblocks)
	for i := range ids {
		id := blocks[i]
		if id < 0 || id >= poolBlocks || seen[id] {
			return nil, fmt.Errorf("gpu: invalid or repeated page %d", id)
		}
		ids[i], seen[id] = int32(id), true
	}
	buf, err := alloc(uint64(nblocks) * 4)
	if err != nil {
		return nil, err
	}
	if err := dev.UploadInt32(buf, ids); err != nil {
		return nil, errors.Join(fmt.Errorf("gpu: upload page table: %w", err), buf.Close())
	}
	return buf, nil
}
