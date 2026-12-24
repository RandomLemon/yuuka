// Package binding describes model-owned logical weight bindings shared by the
// model loaders and runtime backends. It has no GPU or cgo dependencies.
package binding

import "github.com/yuuka-ai/yuuka/tensor"

// Kind classifies a logical binding by its model-side representation.
type Kind uint8

const (
	// KindPacked is a packed matrix or fused row-view binding. Packed holds the
	// exact bytes to upload in DType.
	KindPacked Kind = iota + 1
	// KindVector is a small-vector binding. Packed and DType always describe
	// the original packed GGUF byte view, and Floats holds the CPU-decoded
	// values used by the CPU reference (and optionally by F32 GPU kernels).
	KindVector
)

// Binding is one logical weight owned by a loaded model. Every Packed slice is
// a view into the source GGUF mapping; callers must keep the source GGUF reader
// open while device uploads or host gathers may reference it.
type Binding struct {
	// Name is the logical key used by runtime weight maps (for example
	// "blk.0.attn_qkv.weight" even when its bytes are a view into a fused
	// "blk.0.attn_qkv_gate.weight" GGUF tensor).
	Name string
	// Kind selects whether the binding is a packed matrix/view or a vector.
	Kind Kind
	// DType is the packed GGUF dtype of Packed.
	DType tensor.DType
	// Packed is the packed GGUF byte view for this logical weight.
	Packed []byte
	// Rows and Cols describe the logical matrix shape (for vectors, the GGUF
	// tensor's row and column dimensions).
	Rows int64
	Cols int64
	// Floats holds decoded float32 values for KindVector bindings (and is nil
	// for KindPacked bindings).
	Floats []float32
}
