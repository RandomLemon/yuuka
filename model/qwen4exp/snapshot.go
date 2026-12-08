package qwen4exp

import (
	"encoding/binary"
	"fmt"
	"math"
)

// The YQ4S snapshot wire format is shared by the CPU reference state and the
// HIP session. Both encoders and decoders build from SnapshotCodec so the
// header, component order, and component sizes cannot drift.
const (
	snapshotMagic      = "YQ4S"
	snapshotVersion    = 1
	snapshotHeaderSize = 8
)

// SnapshotPartKind identifies one payload component of a snapshot.
type SnapshotPartKind uint8

const (
	// SnapshotPLEHistory is the per-layer PLE token history.
	SnapshotPLEHistory SnapshotPartKind = iota
	// SnapshotPLEConvolution is the per-layer PLE convolution history.
	SnapshotPLEConvolution
	// SnapshotRecurrentConvolution is a gated delta-net convolution history.
	SnapshotRecurrentConvolution
	// SnapshotRecurrentState is a gated delta-net recurrence matrix.
	SnapshotRecurrentState
	// SnapshotIndexerTail is one sparse-attention indexer tail. Its first word
	// is the live tail length and the payload follows in layer order.
	SnapshotIndexerTail
)

// SnapshotPart describes one fixed-size payload component in wire order.
type SnapshotPart struct {
	Kind SnapshotPartKind
	// Layer is the model layer that owns the component. The MTP draft block
	// uses the index one past the text trunk.
	Layer int
	// Ratio is the indexer compression ratio for SnapshotIndexerTail and zero
	// for every other kind.
	Ratio int
	// MTP reports whether an indexer tail belongs to the draft block instead of
	// the text trunk. Trunk tails are pinned to the restored position.
	MTP bool
	// Size is the payload size in bytes, excluding the shared header.
	Size int
}

// SnapshotCodec is the fixed YQ4S layout of one model configuration.
type SnapshotCodec struct {
	parts   []SnapshotPart
	offsets []int
	size    int
}

// NewSnapshotCodec derives the snapshot layout from the model geometry. The
// layout covers PLE history and convolution, recurrent convolution and state,
// and every indexer tail in layer order, matching the order in which the CPU
// reference state and the HIP session allocate their components.
func NewSnapshotCodec(c *Config) (*SnapshotCodec, error) {
	if c == nil {
		return nil, fmt.Errorf("qwen4exp: snapshot codec needs a configuration")
	}
	ratios := c.allRatios()
	pleLayers := make(map[int64]bool, len(c.PLE.Layers))
	for _, layer := range c.PLE.Layers {
		if layer < 0 || layer >= int64(len(ratios)) {
			return nil, fmt.Errorf("qwen4exp: PLE layer %d is outside the layer list", layer)
		}
		pleLayers[layer] = true
	}
	inner := c.SSMTimeStepRank * c.SSMStateSize
	convWidth := 2*c.SSMGroupCount*c.SSMStateSize + inner
	codec := &SnapshotCodec{size: snapshotHeaderSize}
	for i, ratio := range ratios {
		if pleLayers[int64(i)] {
			history, err := snapshotBytes(c.PLE.NGramSize - 1)
			if err != nil {
				return nil, err
			}
			conv, err := snapshotBytes(c.PLE.ConvKernel-1, c.PLE.NGramSize, c.hcWidth)
			if err != nil {
				return nil, err
			}
			if err := codec.add(SnapshotPart{Kind: SnapshotPLEHistory, Layer: i, Size: history}); err != nil {
				return nil, err
			}
			if err := codec.add(SnapshotPart{Kind: SnapshotPLEConvolution, Layer: i, Size: conv}); err != nil {
				return nil, err
			}
		}
		if ratio != 0 {
			raw, err := snapshotBytes(ratio-1, c.IndexerHeadDim)
			if err != nil {
				return nil, err
			}
			if raw > math.MaxInt-4 {
				return nil, fmt.Errorf("qwen4exp: snapshot geometry overflows")
			}
			part := SnapshotPart{
				Kind: SnapshotIndexerTail, Layer: i, Ratio: int(ratio),
				MTP: int64(i) >= c.BlockCount, Size: raw + 4,
			}
			if err := codec.add(part); err != nil {
				return nil, err
			}
			continue
		}
		conv, err := snapshotBytes(c.SSMConvKernel-1, convWidth)
		if err != nil {
			return nil, err
		}
		state, err := snapshotBytes(inner, c.SSMStateSize)
		if err != nil {
			return nil, err
		}
		if err := codec.add(SnapshotPart{Kind: SnapshotRecurrentConvolution, Layer: i, Size: conv}); err != nil {
			return nil, err
		}
		if err := codec.add(SnapshotPart{Kind: SnapshotRecurrentState, Layer: i, Size: state}); err != nil {
			return nil, err
		}
	}
	return codec, nil
}

// snapshotBytes returns the byte size of a component with the given element
// dimensions, rejecting overflow instead of truncating.
func snapshotBytes(dims ...int64) (int, error) {
	count := int64(1)
	for _, dim := range dims {
		if dim < 0 || (dim != 0 && count > math.MaxInt64/dim) {
			return 0, fmt.Errorf("qwen4exp: snapshot geometry overflows")
		}
		count *= dim
	}
	if count > math.MaxInt/4 {
		return 0, fmt.Errorf("qwen4exp: snapshot geometry overflows")
	}
	return int(4 * count), nil
}

func (c *SnapshotCodec) add(part SnapshotPart) error {
	if part.Size > math.MaxInt-c.size {
		return fmt.Errorf("qwen4exp: snapshot size overflows")
	}
	c.parts = append(c.parts, part)
	c.offsets = append(c.offsets, c.size)
	c.size += part.Size
	return nil
}

// Size returns the complete snapshot size, including the header.
func (c *SnapshotCodec) Size() int { return c.size }

// Parts returns the payload components in wire order. Callers must not modify
// the returned slice.
func (c *SnapshotCodec) Parts() []SnapshotPart { return c.parts }

// Offset returns the byte offset of part i in the snapshot buffer.
func (c *SnapshotCodec) Offset(i int) int { return c.offsets[i] }

// Buffer allocates a snapshot of Size bytes with the header already written.
// The payload starts zeroed.
func (c *SnapshotCodec) Buffer() []byte {
	data := make([]byte, c.size)
	copy(data, snapshotMagic)
	binary.LittleEndian.PutUint32(data[snapshotHeaderSize-4:], snapshotVersion)
	return data
}

// Validate checks the header, the exact payload size, and every indexer tail.
// A nonnegative position pins each text-trunk tail to position modulo its
// ratio; a negative position skips that check. Validation does not touch any
// state, so callers can reject a malformed snapshot before mutating.
func (c *SnapshotCodec) Validate(data []byte, position int) error {
	if len(data) != c.size {
		return fmt.Errorf("invalid snapshot header or length")
	}
	if string(data[:len(snapshotMagic)]) != snapshotMagic ||
		binary.LittleEndian.Uint32(data[snapshotHeaderSize-4:]) != snapshotVersion {
		return fmt.Errorf("invalid snapshot header or length")
	}
	for i, part := range c.parts {
		if part.Kind != SnapshotIndexerTail {
			continue
		}
		length := int(binary.LittleEndian.Uint32(data[c.offsets[i]:]))
		if length >= part.Ratio || (!part.MTP && position >= 0 && length != position%part.Ratio) {
			return fmt.Errorf("invalid snapshot indexer tail for layer %d", part.Layer)
		}
	}
	return nil
}

// PutIndexerTailLength stores the live tail length in the first word of an
// indexer component.
func PutIndexerTailLength(payload []byte, length int) {
	binary.LittleEndian.PutUint32(payload, uint32(length))
}

// IndexerTailLength returns the live tail length stored in an indexer
// component.
func IndexerTailLength(payload []byte) int {
	return int(binary.LittleEndian.Uint32(payload))
}
