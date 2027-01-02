package ref

import (
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/memory"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/model/refcommon"
)

type kvLayer struct {
	index []byte
	ratio int
}

// KVPool stores main key/value rows and compressed indexer keys for each QSA
// layer. Both tracks are addressed by the same allocator block IDs; the main
// K/V track is the shared host pool storage.
type KVPool struct {
	config                  *qwen4exp.Config
	main                    *refcommon.KVPool
	blocks, blockSize       int
	format, indexFormat     memory.KVFormat
	rowBytes, indexRowBytes int
	layers                  []kvLayer
}

// NewKVPool allocates packed pages in format. Each page contains an integral
// number of compressed rows for each sparse-attention layer.
func NewKVPool(c *qwen4exp.Config, blocks, blockSize int, format memory.KVFormat) (*KVPool, error) {
	if c == nil || blocks <= 0 || blockSize <= 0 {
		return nil, fmt.Errorf("qwen4exp: invalid KV pool configuration")
	}
	indexFormat := memory.KVF16
	if format == memory.KVF32 {
		indexFormat = memory.KVF32
	}
	if c.KVWidth() > math.MaxInt/4 || c.IndexerHeadDim > math.MaxInt/4 {
		return nil, fmt.Errorf("qwen4exp: KV row width overflows")
	}
	rowBytes, err := format.RowBytes(int(c.KVWidth()))
	if err != nil {
		return nil, err
	}
	indexRowBytes, err := indexFormat.RowBytes(int(c.IndexerHeadDim))
	if err != nil {
		return nil, err
	}
	if blocks > math.MaxInt/blockSize/max(rowBytes, indexRowBytes) {
		return nil, fmt.Errorf("qwen4exp: KV pool size overflows")
	}
	ratios := c.AllRatios()
	active := make([]bool, len(ratios))
	for i, ratio := range ratios {
		if ratio > 0 && int64(blockSize)%ratio != 0 {
			return nil, fmt.Errorf("qwen4exp: page size %d must be divisible by compression ratio %d", blockSize, ratio)
		}
		active[i] = ratio > 0
	}
	main, err := refcommon.NewKVPool(len(ratios), int(c.KVWidth()), blocks, blockSize, format, active)
	if err != nil {
		return nil, fmt.Errorf("qwen4exp: %w", err)
	}
	p := &KVPool{
		config: c, main: main, blocks: blocks, blockSize: blockSize,
		format: format, indexFormat: indexFormat,
		rowBytes: rowBytes, indexRowBytes: indexRowBytes, layers: make([]kvLayer, len(ratios)),
	}
	for i, ratio := range ratios {
		if ratio == 0 {
			continue
		}
		rows := blocks * blockSize
		p.layers[i] = kvLayer{
			index: make([]byte, rows/int(ratio)*indexRowBytes), ratio: int(ratio),
		}
	}
	return p, nil
}

// BlockSize returns the number of token positions in a page.
func (p *KVPool) BlockSize() int { return p.main.BlockSize() }

// Blocks returns the total block count.
func (p *KVPool) Blocks() int { return p.main.Blocks() }

// Format returns the main KV storage format.
func (p *KVPool) Format() memory.KVFormat { return p.main.Format() }

// RowBytes returns the stored byte size of one main KV row.
func (p *KVPool) RowBytes() int { return p.main.RowBytes() }

// CopyBlock copies both cache tracks from src to dst across QSA layers.
func (p *KVPool) CopyBlock(dst, src int) error {
	if !p.hasBlock(dst) || !p.hasBlock(src) {
		return fmt.Errorf("qwen4exp: KV block copy %d <- %d is out of range", dst, src)
	}
	if err := p.main.CopyBlock(dst, src); err != nil {
		return err
	}
	for _, l := range p.layers {
		if l.ratio == 0 {
			continue
		}
		size := p.blockSize / l.ratio * p.indexRowBytes
		copy(page(l.index, dst, size), page(l.index, src, size))
	}
	return nil
}

// ClearBlock zeroes both cache tracks for a valid block ID.
func (p *KVPool) ClearBlock(id int) {
	if !p.hasBlock(id) {
		return
	}
	p.main.ClearBlock(id)
	for _, l := range p.layers {
		if l.ratio == 0 {
			continue
		}
		clear(page(l.index, id, p.blockSize/l.ratio*p.indexRowBytes))
	}
}

func (p *KVPool) hasBlock(id int) bool { return id >= 0 && id < p.blocks }

func page(data []byte, id, size int) []byte { return data[id*size : (id+1)*size] }

func (p *KVPool) rowIndex(table *memory.Table, pos, ratio int) (int, error) {
	id, slot, err := table.Map(pos)
	if err != nil {
		return 0, err
	}
	if !p.hasBlock(id) {
		return 0, fmt.Errorf("qwen4exp: block %d is outside the KV pool", id)
	}
	return id*(p.blockSize/ratio) + slot/ratio, nil
}

func (p *KVPool) writeKV(layer int, table *memory.Table, pos int, k, v []float32) error {
	return p.main.WriteRow(layer, table, pos, k, v)
}

func (p *KVPool) readKV(layer int, table *memory.Table, pos int, dst []float32, key bool) error {
	if key {
		return p.main.ReadK(layer, table, pos, dst)
	}
	return p.main.ReadV(layer, table, pos, dst)
}

func (p *KVPool) indexRow(layer int, table *memory.Table, block int) ([]byte, error) {
	l := p.layers[layer]
	row, err := p.rowIndex(table, block*l.ratio, l.ratio)
	if err != nil {
		return nil, err
	}
	return page(l.index, row, p.indexRowBytes), nil
}
