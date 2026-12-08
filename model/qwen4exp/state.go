package qwen4exp

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/memory"
)

type pleState struct {
	prev []int32
	conv []float32
}

type indexerState struct {
	length int
	raw    []float32
}

type layerState struct {
	ple     *pleState
	rec     *cpu.GDNState
	indexer *indexerState
	ratio   int
}

type scratch struct {
	residual, normalized, lowRank, gate, inject []float32
	in, out, logits                             []float32
	mtpConcat                                   []float32
	gdn                                         cpu.GDNScratchStep
	moe                                         cpu.MoEScratch
	ple                                         pleScratch
	qsa                                         qsaScratch
}

// State owns the recurrent history and workspace for one request. KV pages are
// addressed through its block table. It is intended for single-threaded use.
type State struct {
	Pos, Capacity int
	// mtpPos counts positions consumed by the MTP draft block. It runs ahead of
	// Pos while drafts are speculative and is rebuilt from verified rows.
	mtpPos   int
	config   *Config
	pool     *KVPool
	table    *memory.Table
	layers   []layerState
	work     scratch
	mtpNextn []float32
	codec    *SnapshotCodec
}

// NewState allocates a private KV pool with the default F16 storage format.
func NewState(c *Config, capacity int) (*State, error) {
	return NewStateWithFormat(c, capacity, memory.DefaultKVFormat)
}

// KVPageGeometry returns the page size and block count for capacity. Pages are
// aligned to the least common multiple of the nonzero compression ratios so
// every sparse layer starts a page on a ratio boundary.
func (c *Config) KVPageGeometry(capacity int) (blockSize, blocks int, err error) {
	if err := validateCapacity(c, capacity); err != nil {
		return 0, 0, err
	}
	alignment := int64(1)
	for _, ratio := range c.AllRatios() {
		if ratio == 0 {
			continue
		}
		if ratio < 1 {
			return 0, 0, fmt.Errorf("qwen4exp: invalid compression ratio %d", ratio)
		}
		gcd := alignment
		for b := ratio; b != 0; {
			gcd, b = b, gcd%b
		}
		if alignment/gcd > math.MaxInt64/ratio {
			return 0, 0, fmt.Errorf("qwen4exp: KV page alignment overflows")
		}
		alignment = alignment / gcd * ratio
		if alignment > math.MaxInt {
			return 0, 0, fmt.Errorf("qwen4exp: KV page alignment overflows")
		}
	}
	blockSize = ((min(16, capacity)-1)/int(alignment) + 1) * int(alignment)
	blocks = (capacity-1)/blockSize + 1
	return blockSize, blocks, nil
}

// NewStateWithFormat creates a request state with its own pool and block table
// for the requested context capacity.
func NewStateWithFormat(c *Config, capacity int, format memory.KVFormat) (*State, error) {
	blockSize, blocks, err := c.KVPageGeometry(capacity)
	if err != nil {
		return nil, err
	}
	pool, err := NewKVPool(c, blocks, blockSize, format)
	if err != nil {
		return nil, err
	}
	alloc, err := memory.NewAllocator(blocks, blockSize)
	if err != nil {
		return nil, err
	}
	table := memory.NewTable(alloc)
	if err := table.Cover(capacity); err != nil {
		return nil, err
	}
	return NewPagedState(c, pool, table, capacity)
}

// NewPagedState binds a request to a pool and a preallocated table. All tables
// sharing a pool must use the same allocator. The caller owns the table and
// supplies private writable pages for positions the request will overwrite.
func NewPagedState(c *Config, p *KVPool, table *memory.Table, capacity int) (*State, error) {
	if err := validateCapacity(c, capacity); err != nil {
		return nil, err
	}
	if p == nil || p.config != c || table == nil || table.Allocator().BlockSize() != p.blockSize ||
		table.Allocator().Blocks() > p.blocks || table.Bytes() < capacity {
		return nil, fmt.Errorf("qwen4exp: incompatible KV pool or block table")
	}
	if c.VocabSize > math.MaxInt32+1 || c.PLE.EOSTokenID > math.MaxInt32 {
		return nil, fmt.Errorf("qwen4exp: token IDs exceed int32")
	}
	codec, err := NewSnapshotCodec(c)
	if err != nil {
		return nil, err
	}
	ratios := c.AllRatios()
	s := &State{
		Capacity: capacity, config: c, pool: p, table: table, codec: codec,
		layers: make([]layerState, len(ratios)), mtpNextn: make([]float32, c.hcWidth),
	}
	for _, layer := range c.PLE.Layers {
		s.layers[layer].ple = &pleState{
			prev: make([]int32, c.PLE.NGramSize-1),
			conv: make([]float32, (c.PLE.ConvKernel-1)*c.PLE.NGramSize*c.hcWidth),
		}
	}
	for i, ratio := range ratios {
		l := &s.layers[i]
		l.ratio = int(ratio)
		if ratio == 0 {
			l.rec = cpu.NewGDNState(c.gdnConfig())
		} else {
			l.indexer = &indexerState{raw: make([]float32, (ratio-1)*c.IndexerHeadDim)}
		}
	}
	s.work = scratch{
		residual: make([]float32, c.hcWidth), normalized: make([]float32, c.hcWidth),
		lowRank: make([]float32, c.HCLowRank), gate: make([]float32, c.hcWidth), inject: make([]float32, c.HCCount),
		in: make([]float32, c.HiddenSize), out: make([]float32, c.HiddenSize), logits: make([]float32, c.VocabSize),
		mtpConcat: make([]float32, 2*c.HiddenSize),
		gdn:       cpu.NewGDNScratchStep(c.gdnConfig()), moe: cpu.NewMoEScratch(c.moeConfig()),
		ple: newPLEScratch(c), qsa: newQSAScratch(c, capacity),
	}
	s.Reset()
	return s, nil
}

func validateCapacity(c *Config, capacity int) error {
	if c == nil || capacity <= 0 || int64(capacity) > c.ContextLength {
		return fmt.Errorf("qwen4exp: invalid context capacity %d", capacity)
	}
	return nil
}

func (c *Config) gdnConfig() cpu.GDNConfig {
	return cpu.GDNConfig{
		SSMGroupCount: int(c.SSMGroupCount), SSMTimeStepRank: int(c.SSMTimeStepRank),
		SSMStateSize: int(c.SSMStateSize), SSMConvKernel: int(c.SSMConvKernel),
		RMSNormEps: float32(c.RMSNormEps), Gate: cpu.GateSigmoid,
	}
}

func (c *Config) moeConfig() cpu.MoEConfig {
	return cpu.MoEConfig{
		HiddenSize: int(c.HiddenSize), ExpertCount: int(c.ExpertCount), ExpertUsedCount: int(c.ExpertUsedCount),
		ExpertFFNSize: int(c.ExpertFFNSize), SharedFFNSize: int(c.SharedFFNSize),
	}
}

// Reset starts a new sequence. KV bytes are overwritten before they are read
// by the new sequence, so shared pages are not cleared here.
func (s *State) Reset() {
	s.Pos = 0
	s.mtpPos = 0
	clear(s.mtpNextn)
	for _, l := range s.layers {
		if l.ple != nil {
			for i := range l.ple.prev {
				l.ple.prev[i] = -1
			}
			clear(l.ple.conv)
		}
		if l.rec != nil {
			clear(l.rec.Conv)
			clear(l.rec.S)
		}
		if l.indexer != nil {
			l.indexer.length = 0
		}
	}
}

// Pool returns the paged KV and indexer storage.
func (s *State) Pool() *KVPool { return s.pool }

// Table returns the block mapping used by the request.
func (s *State) Table() *memory.Table { return s.table }

// SetPos sets the absolute position after reattaching a matching KV prefix.
func (s *State) SetPos(pos int) error {
	if pos < 0 || pos > s.Capacity {
		return fmt.Errorf("qwen4exp: position %d exceeds context %d", pos, s.Capacity)
	}
	s.Pos = pos
	return nil
}

// Snapshot serializes nonpaged state in the versioned YQ4S layout. The caller
// saves the absolute position and retains matching KV pages separately.
func (s *State) Snapshot() []byte {
	data := s.codec.Buffer()
	for i, part := range s.codec.Parts() {
		layer := &s.layers[part.Layer]
		payload := data[s.codec.Offset(i) : s.codec.Offset(i)+part.Size]
		switch part.Kind {
		case SnapshotPLEHistory:
			for j, id := range layer.ple.prev {
				binary.LittleEndian.PutUint32(payload[4*j:], uint32(id))
			}
		case SnapshotPLEConvolution:
			putSnapshotFloats(payload, layer.ple.conv)
		case SnapshotRecurrentConvolution:
			putSnapshotFloats(payload, layer.rec.Conv)
		case SnapshotRecurrentState:
			putSnapshotFloats(payload, layer.rec.S)
		case SnapshotIndexerTail:
			PutIndexerTailLength(payload, layer.indexer.length)
			used := layer.indexer.length * int(s.config.IndexerHeadDim)
			putSnapshotFloats(payload[4:], layer.indexer.raw[:used])
		}
	}
	return data
}

func putSnapshotFloats(dst []byte, values []float32) {
	for i, value := range values {
		binary.LittleEndian.PutUint32(dst[4*i:], math.Float32bits(value))
	}
}

func getSnapshotFloats(dst []float32, src []byte) {
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[4*i:]))
	}
}

// Restore validates the fixed-size snapshot before changing recurrent state.
// The caller sets the corresponding position and keeps matching KV pages.
func (s *State) Restore(data []byte) error {
	return s.restore(data, -1)
}

// RestoreAt applies a snapshot and its absolute position together. It rejects
// mismatched indexer tails and leaves the state intact on validation errors.
func (s *State) RestoreAt(data []byte, pos int) error {
	if pos < 0 || pos > s.Capacity {
		return fmt.Errorf("qwen4exp: position %d exceeds context %d", pos, s.Capacity)
	}
	return s.restore(data, pos)
}

func (s *State) restore(data []byte, pos int) error {
	if err := s.codec.Validate(data, pos); err != nil {
		return fmt.Errorf("qwen4exp: %w", err)
	}
	for i, part := range s.codec.Parts() {
		layer := &s.layers[part.Layer]
		payload := data[s.codec.Offset(i) : s.codec.Offset(i)+part.Size]
		switch part.Kind {
		case SnapshotPLEHistory:
			for j := range layer.ple.prev {
				layer.ple.prev[j] = int32(binary.LittleEndian.Uint32(payload[4*j:]))
			}
		case SnapshotPLEConvolution:
			getSnapshotFloats(layer.ple.conv, payload)
		case SnapshotRecurrentConvolution:
			getSnapshotFloats(layer.rec.Conv, payload)
		case SnapshotRecurrentState:
			getSnapshotFloats(layer.rec.S, payload)
		case SnapshotIndexerTail:
			layer.indexer.length = IndexerTailLength(payload)
			getSnapshotFloats(layer.indexer.raw, payload[4:])
		}
	}
	if pos >= 0 {
		s.Pos = pos
	}
	return nil
}
