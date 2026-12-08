package qwen35

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/memory"
)

// KVFormat selects the packed storage format of full-attention keys and values.
type KVFormat = memory.KVFormat

const (
	// KVF32 stores keys and values in FP32.
	KVF32 = memory.KVF32
	// KVF16 stores keys and values in FP16.
	KVF16 = memory.KVF16
	// KVQ8_0 stores one FP16 scale and 32 signed values per block.
	KVQ8_0 = memory.KVQ8_0
	// DefaultKVFormat is the format used when no explicit format is selected.
	DefaultKVFormat = memory.DefaultKVFormat
)

// ParseKVFormat maps a configuration string to a KV format.
func ParseKVFormat(name string) (KVFormat, error) {
	format, err := memory.ParseKVFormat(name)
	if err != nil {
		return 0, fmt.Errorf("qwen35: %w", err)
	}
	return format, nil
}
