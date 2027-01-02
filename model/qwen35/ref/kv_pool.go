package ref

import (
	"fmt"

	qwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/refcommon"
)

// KVPool holds host KV blocks for every full-attention layer. Blocks are
// addressed by allocator block ID, so block IDs from a shared memory.Allocator
// have the same meaning for every request using the pool. Keys and values use
// one KVFormat selected at construction time.
type KVPool = refcommon.KVPool

// NewKVPoolWithFormat allocates a pool of fixed-size blocks in format.
func NewKVPoolWithFormat(cfg *qwen35.Config, blocks, blockSize int, format qwen35.KVFormat) (*KVPool, error) {
	if cfg == nil {
		return nil, fmt.Errorf("qwen35: config is required")
	}
	if blocks <= 0 || blockSize <= 0 {
		return nil, fmt.Errorf("qwen35: invalid KV pool geometry %d blocks of %d tokens", blocks, blockSize)
	}
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	if kvDim <= 0 {
		return nil, fmt.Errorf("qwen35: invalid KV dimension %d", kvDim)
	}
	active := make([]bool, cfg.BlockCount)
	for i := range cfg.BlockCount {
		active[i] = !cfg.IsRecurrent(i)
	}
	return refcommon.NewKVPool(cfg.BlockCount, kvDim, blocks, blockSize, format, active)
}
