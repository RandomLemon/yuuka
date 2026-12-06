package qwen4exp

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/memory"
)

const snapshotMagic = "YQ4S"
const snapshotVersion = 1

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

func (l layerState) snapshotSize() int {
	var size int
	if l.ple != nil {
		size += 4 * (len(l.ple.prev) + len(l.ple.conv))
	}
	if l.rec != nil {
		size += 4 * (len(l.rec.Conv) + len(l.rec.S))
	}
	if l.indexer != nil {
		size += 4 * (1 + len(l.indexer.raw))
	}
	return size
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
	mtpPos       int
	config       *Config
	pool         *KVPool
	table        *memory.Table
	layers       []layerState
	work         scratch
	mtpNextn     []float32
	snapshotSize int
}

// NewState allocates a private KV pool with the default F16 storage format.
func NewState(c *Config, capacity int) (*State, error) {
	return NewStateWithFormat(c, capacity, memory.DefaultKVFormat)
}

// NewStateWithFormat creates a request state with its own pool and block table
// for the requested context capacity.
func NewStateWithFormat(c *Config, capacity int, format memory.KVFormat) (*State, error) {
	if err := validateCapacity(c, capacity); err != nil {
		return nil, err
	}
	alignment := 1
	for _, ratio := range c.allRatios() {
		if ratio == 0 {
			continue
		}
		r := int(ratio)
		gcd := alignment
		for b := r; b != 0; {
			gcd, b = b, gcd%b
		}
		if alignment/gcd > math.MaxInt/r {
			return nil, fmt.Errorf("qwen4exp: KV page alignment overflows")
		}
		alignment = alignment / gcd * r
	}
	blockSize := ((min(16, capacity)-1)/alignment + 1) * alignment
	blocks := (capacity-1)/blockSize + 1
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
	ratios := c.allRatios()
	s := &State{
		Capacity: capacity, config: c, pool: p, table: table,
		layers: make([]layerState, len(ratios)), snapshotSize: 8,
		mtpNextn: make([]float32, c.hcWidth),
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
		s.snapshotSize += l.snapshotSize()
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
	data := make([]byte, 0, s.snapshotSize)
	data = append(data, snapshotMagic...)
	data = binary.LittleEndian.AppendUint32(data, snapshotVersion)
	put := func(values []float32) {
		for _, value := range values {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(value))
		}
	}
	for _, l := range s.layers {
		if l.ple != nil {
			for _, id := range l.ple.prev {
				data = binary.LittleEndian.AppendUint32(data, uint32(id))
			}
			put(l.ple.conv)
		}
		if l.rec != nil {
			put(l.rec.Conv)
			put(l.rec.S)
		}
		if l.indexer != nil {
			length := l.indexer.length
			data = binary.LittleEndian.AppendUint32(data, uint32(length))
			used := length * int(s.config.IndexerHeadDim)
			put(l.indexer.raw[:used])
			data = data[:len(data)+4*(len(l.indexer.raw)-used)]
		}
	}
	return data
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
	if len(data) != s.snapshotSize || string(data[:4]) != snapshotMagic ||
		binary.LittleEndian.Uint32(data[4:]) != snapshotVersion {
		return fmt.Errorf("qwen4exp: invalid snapshot header or length")
	}
	offset := 8
	for i, l := range s.layers {
		size := l.snapshotSize()
		if l.indexer != nil {
			start := offset + size - (len(l.indexer.raw)+1)*4
			length := int64(binary.LittleEndian.Uint32(data[start:]))
			trunk := int64(i) < s.config.BlockCount
			if length >= int64(l.ratio) || (trunk && pos >= 0 && length != int64(pos%l.ratio)) {
				return fmt.Errorf("qwen4exp: invalid snapshot indexer tail for layer %d", i)
			}
		}
		offset += size
	}
	offset = 8
	next := func() uint32 {
		v := binary.LittleEndian.Uint32(data[offset:])
		offset += 4
		return v
	}
	get := func(dst []float32) {
		for i := range dst {
			dst[i] = math.Float32frombits(next())
		}
	}
	for _, l := range s.layers {
		if l.ple != nil {
			for i := range l.ple.prev {
				l.ple.prev[i] = int32(next())
			}
			get(l.ple.conv)
		}
		if l.rec != nil {
			get(l.rec.Conv)
			get(l.rec.S)
		}
		if l.indexer != nil {
			l.indexer.length = int(next())
			get(l.indexer.raw)
		}
	}
	if pos >= 0 {
		s.Pos = pos
	}
	return nil
}
