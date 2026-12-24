package serving

import "github.com/yuuka-ai/yuuka/memory"

// BaseBackend implements the model-derived Backend accessors shared by the
// concrete CPU and HIP serving adapters. Constructor values are captured once.
type BaseBackend struct {
	key       string
	vocabSize int
	blockSize int
	alloc     *memory.Allocator
}

// NewBaseBackend builds a BaseBackend with a model key, vocabulary size, KV
// block size, and block allocator.
func NewBaseBackend(key string, vocabSize, blockSize int, alloc *memory.Allocator) BaseBackend {
	return BaseBackend{key: key, vocabSize: vocabSize, blockSize: blockSize, alloc: alloc}
}

// ModelKey returns the prefix-cache identity.
func (b *BaseBackend) ModelKey() string { return b.key }

// VocabSize returns the model vocabulary size.
func (b *BaseBackend) VocabSize() int { return b.vocabSize }

// BlockSize returns the KV block size.
func (b *BaseBackend) BlockSize() int { return b.blockSize }

// Allocator returns the shared KV block allocator.
func (b *BaseBackend) Allocator() *memory.Allocator { return b.alloc }
