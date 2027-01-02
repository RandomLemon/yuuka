package refcommon

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/memory"
)

// KVPool stores host key/value blocks for active layers, addressed by allocator
// block ID. Inactive layers keep nil storage.
type KVPool struct {
	blockSize int
	blocks    int
	kvDim     int
	format    memory.KVFormat
	rowBytes  int
	k         [][]byte
	v         [][]byte
}

// NewKVPool allocates one K and V byte array per active layer. active, when
// non-nil, selects which layers own storage.
func NewKVPool(layers, kvDim, blocks, blockSize int, format memory.KVFormat, active []bool) (*KVPool, error) {
	if layers <= 0 || kvDim <= 0 {
		return nil, fmt.Errorf("refcommon: invalid KV pool shape layers=%d width=%d", layers, kvDim)
	}
	if blocks <= 0 || blockSize <= 0 {
		return nil, fmt.Errorf("refcommon: invalid KV pool geometry %d blocks of %d tokens", blocks, blockSize)
	}
	rowBytes, err := format.RowBytes(kvDim)
	if err != nil {
		return nil, err
	}
	pool := &KVPool{
		blockSize: blockSize,
		blocks:    blocks,
		kvDim:     kvDim,
		format:    format,
		rowBytes:  rowBytes,
		k:         make([][]byte, layers),
		v:         make([][]byte, layers),
	}
	bytes := blocks * blockSize * rowBytes
	for i := range layers {
		if active != nil && !active[i] {
			continue
		}
		pool.k[i] = make([]byte, bytes)
		pool.v[i] = make([]byte, bytes)
	}
	return pool, nil
}

// BlockSize returns the number of token positions per block.
func (p *KVPool) BlockSize() int { return p.blockSize }

// Blocks returns the total block count.
func (p *KVPool) Blocks() int { return p.blocks }

// Format returns the storage format.
func (p *KVPool) Format() memory.KVFormat { return p.format }

// RowBytes returns the stored byte size of one key or value row.
func (p *KVPool) RowBytes() int { return p.rowBytes }

// LayerStorage returns the backing K and V byte arrays for a layer.
func (p *KVPool) LayerStorage(layer int) (k, v []byte, err error) {
	if layer < 0 || layer >= len(p.k) || p.k[layer] == nil {
		return nil, nil, fmt.Errorf("refcommon: layer %d has no KV storage", layer)
	}
	return p.k[layer], p.v[layer], nil
}

// CopyBlock copies a complete block for every active layer.
func (p *KVPool) CopyBlock(dst, src int) error {
	if dst < 0 || dst >= p.blocks || src < 0 || src >= p.blocks {
		return fmt.Errorf("refcommon: KV block copy %d <- %d is out of range", dst, src)
	}
	bytes := p.blockSize * p.rowBytes
	dstOff := dst * bytes
	srcOff := src * bytes
	for i := range p.k {
		if p.k[i] == nil {
			continue
		}
		copy(p.k[i][dstOff:dstOff+bytes], p.k[i][srcOff:srcOff+bytes])
		copy(p.v[i][dstOff:dstOff+bytes], p.v[i][srcOff:srcOff+bytes])
	}
	return nil
}

// ClearBlock zeros one block for every active layer.
func (p *KVPool) ClearBlock(id int) {
	if id < 0 || id >= p.blocks {
		return
	}
	bytes := p.blockSize * p.rowBytes
	start := id * bytes
	for i := range p.k {
		if p.k[i] == nil {
			continue
		}
		clear(p.k[i][start : start+bytes])
		clear(p.v[i][start : start+bytes])
	}
}

// rowOffset resolves a token position through a block table to the first byte
// of its KV row in the layer's K and V arrays.
func (p *KVPool) rowOffset(table *memory.Table, pos int) (int, error) {
	block, offset, err := table.Map(pos)
	if err != nil {
		return 0, err
	}
	if block < 0 || block >= p.blocks {
		return 0, fmt.Errorf("refcommon: block %d is outside the KV pool", block)
	}
	return (block*p.blockSize + offset) * p.rowBytes, nil
}

// WriteRow stores one key and value row for layer at pos.
func (p *KVPool) WriteRow(layer int, table *memory.Table, pos int, k, v []float32) error {
	if layer < 0 || layer >= len(p.k) || p.k[layer] == nil {
		return fmt.Errorf("refcommon: layer %d has no KV storage", layer)
	}
	if len(k) != p.kvDim || len(v) != p.kvDim {
		return fmt.Errorf("refcommon: KV row width %d/%d, want %d", len(k), len(v), p.kvDim)
	}
	offset, err := p.rowOffset(table, pos)
	if err != nil {
		return err
	}
	if err := p.format.EncodeRow(p.k[layer][offset:offset+p.rowBytes], k); err != nil {
		return err
	}
	return p.format.EncodeRow(p.v[layer][offset:offset+p.rowBytes], v)
}

// ReadK decodes one key row for layer at pos into dst.
func (p *KVPool) ReadK(layer int, table *memory.Table, pos int, dst []float32) error {
	return p.readRow(p.k, layer, table, pos, dst)
}

// ReadV decodes one value row for layer at pos into dst.
func (p *KVPool) ReadV(layer int, table *memory.Table, pos int, dst []float32) error {
	return p.readRow(p.v, layer, table, pos, dst)
}

func (p *KVPool) readRow(pool [][]byte, layer int, table *memory.Table, pos int, dst []float32) error {
	if layer < 0 || layer >= len(pool) || pool[layer] == nil {
		return fmt.Errorf("refcommon: layer %d has no KV storage", layer)
	}
	if len(dst) != p.kvDim {
		return fmt.Errorf("refcommon: KV destination width %d, want %d", len(dst), p.kvDim)
	}
	offset, err := p.rowOffset(table, pos)
	if err != nil {
		return err
	}
	return p.format.DecodeRow(dst, pool[layer][offset:offset+p.rowBytes])
}
