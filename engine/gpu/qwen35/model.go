//go:build hip && linux

package qwen35

import (
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/binding"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
)

type weight struct {
	buf   *hip.Buffer
	dtype tensor.DType
}

type activations struct {
	x       *hip.Buffer
	norm    *hip.Buffer
	q       *hip.Buffer
	k       *hip.Buffer
	v       *hip.Buffer
	attn    *hip.Buffer
	tmp     *hip.Buffer
	qkv     *hip.Buffer
	z       *hip.Buffer
	beta    *hip.Buffer
	alpha   *hip.Buffer
	conv    *hip.Buffer
	gdn     *hip.Buffer
	gdnNorm *hip.Buffer
	ffnGate *hip.Buffer
	ffnUp   *hip.Buffer
	logits  *hip.Buffer
	scores  *hip.Buffer
	// MoE decode scratch. The routed experts write one slot per selected
	// expert, so every buffer is sized by the used-expert count.
	moeLogits        *hip.Buffer // router logits [experts]
	moeIDs           *hip.Buffer // int32 routing ids [used]
	moeWeights       *hip.Buffer // normalized routing weights [used]
	moeCounts        *hip.Buffer // int32 per-expert assignment counts [experts]
	moeAssignRows    *hip.Buffer // int32 binned assignment rows [experts*used]
	moeAssignSlots   *hip.Buffer // int32 binned assignment slots [experts*used]
	moeAssignWeights *hip.Buffer // binned assignment weights [experts*used]
	moeAct           *hip.Buffer // silu(gate)*up per slot [used*ExpertFFNSize]
	moeOut           *hip.Buffer // expert down outputs per slot [used*hidden]
}

// int8Activations holds the Q8_1 form of one decode activation row. The plan
// quantizes a row once per group of matvecs that read it, and the group's
// operations reuse the same digits, so one pair of buffers serves the whole
// decode graph.
type int8Activations struct {
	qs *hip.Buffer // int8 digits, one per activation value
	ds *hip.Buffer // float2 block scales the quantizer writes
}

type prefillActivations struct {
	attentionBlas  *hip.Buffer
	attentionSplit *hip.Buffer
	x              *hip.Buffer
	norm           *hip.Buffer
	q              *hip.Buffer
	k              *hip.Buffer
	v              *hip.Buffer
	attn           *hip.Buffer
	tmp            *hip.Buffer
	qkv            *hip.Buffer
	z              *hip.Buffer
	beta           *hip.Buffer
	alpha          *hip.Buffer
	conv           *hip.Buffer
	gdnNorm        *hip.Buffer
	ffnGate        *hip.Buffer
	ffnUp          *hip.Buffer
	xF16           *hip.Buffer
	yF16           *hip.Buffer
	xQ8            *hip.Buffer
	xDS            *hip.Buffer
	tokens         *hip.Buffer
	// MoE prefill scratch. The grouped kernels bin every token's selected
	// experts, so these are sized by rows*used. moeCounts and the three
	// assignment buffers are the routing bins that AddMoERoute fills.
	moeLogits        *hip.Buffer // router logits [rows,experts]
	moeIDs           *hip.Buffer // int32 routing ids [rows,used]
	moeWeights       *hip.Buffer // normalized routing weights [rows,used]
	moeCounts        *hip.Buffer // int32 per-expert counts [experts]
	moeAssignRows    *hip.Buffer // int32 binned rows [experts,rows*used]
	moeAssignSlots   *hip.Buffer // int32 binned slots [experts,rows*used]
	moeAssignWeights *hip.Buffer // binned weights [experts,rows*used]
	moeGate          *hip.Buffer // expert gate projections [rows*used,ffn]
	moeUp            *hip.Buffer // expert up projections [rows*used,ffn]
	moeOut           *hip.Buffer // weighted expert output [rows*used,hidden]
	moeQ8            *hip.Buffer // int8 silu(gate)*up per slot [rows*used,ffn]
	moeDS            *hip.Buffer // float2 Q8_1 scales for moeQ8
}

// Qwen35Options configures routes that only the qwen35 path reads. Passing a
// Qwen4ExpOptions value to Open is a compile error.
type Qwen35Options struct {
	// LegacyBlasAttention selects the rocBLAS prefill attention path for F16 KV
	// pools. It is off by default: the FP16 MMA kernel covers the shapes this
	// path can stage and is measured faster at every chunk length it accepts
	// (kernels.md section 5.3). The path stays available for A/B measurement.
	LegacyBlasAttention bool

	// ForceTiledAttention keeps the tiled paged prefill attention kernel where
	// the FP16 MMA kernel would be selected. It exists so a differential test
	// can compare the two kernels on identical plan inputs.
	ForceTiledAttention bool

	// Int8Matvec selects the int8 decode matvec instead of the FP32 streaming
	// kernel for the K-quants and Q8_0. It is off by default because the route
	// is measured slower end to end on gfx1151, and it exists so the two
	// arithmetics can be compared on identical plans (no default path changes).
	Int8Matvec bool

	// PrequantizedInt8 submits one Q8_1 quantization operation per activation
	// group instead of letting each int8 matvec block quantize the row itself.
	// It exists so the two activation sources can be measured against each other;
	// the fused form is the selected one (docs/benchmarks/qwen3.5_4b.md).
	PrequantizedInt8 bool

	// NoResidualFusion keeps the decode matvec that ends a sub-layer and the
	// separate residual ADD as two operations instead of letting the matvec add
	// the residual in its epilogue, which is the default.
	NoResidualFusion bool
}

const (
	// maxPrefillChunk is the largest prefill submission the generic model
	// admits. The qwen4exp fast route keeps its own cap and measurement ceiling
	// in qwen4MaxPrefillChunk.
	// maxPrefillChunk is the largest qwen35 prefill submission admitted before
	// clamping. qwen4exp keeps its own measurement ceiling.
	maxPrefillChunk     = 4096
	defaultPrefillChunk = core.DefaultPrefillChunk
	maxSpecDraft        = core.MaxSpecDraft
	// maxAttentionBlasScratch bounds the reusable per-model scratch allocated
	// for matrixized prefill attention. Pools whose requirement exceeds the
	// budget keep the tiled kernel instead of failing model open.
	maxAttentionBlasScratch = 4096 << 20
	// qwen35UploadChunk bounds the reusable host chunk a packed weight is
	// copied through, so a large file-backed tensor is never one unbounded
	// host copy or one unbounded pinned transfer.
	qwen35UploadChunk = 16 << 20
)

// Model owns device weights, shared decode/prefill activations, the KV block
// pools, and the block allocator. Sessions bind request block tables to the
// pool. Model execution is serialized by stepMu, so sessions must be stepped
// one at a time; the serving scheduler guarantees that ordering.
type Model struct {
	outputName string
	device     *hip.Device
	stream     *hip.Stream
	event      *hip.Event
	config     *modelqwen35.Config
	alloc      *memory.Allocator

	weights map[string]weight
	act     activations
	act8    int8Activations
	prefill prefillActivations

	poolK     []*hip.Buffer
	poolV     []*hip.Buffer
	blockSize int
	blocks    int
	capacity  int
	kvType    tensor.DType
	kvRow     uint64

	attentionBlasCapable bool
	attentionBlasEnabled bool
	forceTiledAttention  bool
	forceDecodeGemv      bool
	int8Matvec           bool
	forceMoEQ8           bool
	prequantizedInt8     bool
	legacyDeltaNet       bool
	noResidualFusion     bool
	noPairFusion         bool
	prefillRows          int
	prefillGen           uint64
	prefillAll           []*hip.Buffer
	// prefillAllocHook is a test-only fault-injection hook for configurePrefill
	// buffer allocations (nil uses allocTransient/device.Alloc).
	prefillAllocHook func(uint64) (*hip.Buffer, error)

	specLogits *hip.Buffer

	stepMu sync.Mutex
	all    []*hip.Buffer
	active int
	closed bool
}

// Open uploads weights and allocates the device pool shared by all sessions.
func Open(model *modelqwen35.Model, opts core.Options, route Qwen35Options) (*Model, error) {
	if model == nil {
		return nil, fmt.Errorf("gpu: model is required")
	}
	bindings := model.Bindings()
	if len(bindings) == 0 {
		return nil, fmt.Errorf("gpu: model has no weight bindings (must be loaded with modelqwen35.Load)")
	}
	if opts.Blocks <= 0 || opts.BlockSize <= 0 {
		return nil, fmt.Errorf("gpu: KV pool needs positive blocks and block size")
	}
	if err := validateModelSupport(model); err != nil {
		return nil, err
	}
	kvType := opts.KVType
	if !opts.KVTypeSet {
		kvType = core.DefaultKVType
	}
	kvRow, err := hip.KVRowBytes(kvType, int64(model.Config.KVHeadCount*model.Config.HeadDim))
	if err != nil {
		return nil, err
	}
	alloc, err := memory.NewAllocator(opts.Blocks, opts.BlockSize)
	if err != nil {
		return nil, err
	}
	device, err := hip.Open(0)
	if err != nil {
		return nil, err
	}
	stream, err := device.NewStream()
	if err != nil {
		_ = device.Close()
		return nil, err
	}
	event, err := device.NewEvent()
	if err != nil {
		_ = stream.Close()
		_ = device.Close()
		return nil, err
	}
	useBlasAttention := kvType == tensor.F16 && route.LegacyBlasAttention
	outputName := "output.weight"
	if model.OutputTied() {
		outputName = "token_embd.weight"
	}
	m := &Model{
		attentionBlasCapable: useBlasAttention,
		attentionBlasEnabled: useBlasAttention,
		forceTiledAttention:  route.ForceTiledAttention,
		forceDecodeGemv:      opts.ForceDecodeGemv,
		int8Matvec:           route.Int8Matvec,
		forceMoEQ8:           opts.ForceMoEQ8,
		prequantizedInt8:     route.PrequantizedInt8,
		legacyDeltaNet:       opts.LegacyDeltaNet,
		noResidualFusion:     route.NoResidualFusion,
		noPairFusion:         opts.NoPairFusion,
		device:               device,
		stream:               stream,
		event:                event,
		config:               model.Config,
		alloc:                alloc,
		weights:              make(map[string]weight, len(bindings)),
		outputName:           outputName,
		blockSize:            opts.BlockSize,
		blocks:               opts.Blocks,
		capacity:             opts.Blocks * opts.BlockSize,
		kvType:               kvType,
		kvRow:                kvRow,
		poolK:                make([]*hip.Buffer, model.Config.BlockCount),
		poolV:                make([]*hip.Buffer, model.Config.BlockCount),
	}
	chunk := opts.PrefillChunk
	if chunk <= 0 {
		chunk = defaultPrefillChunk
	}
	if chunk > maxPrefillChunk {
		chunk = maxPrefillChunk
	}
	if chunk > m.capacity {
		chunk = m.capacity
	}
	// Admit the resident footprint before any device allocation, so a model
	// that does not fit fails with its budget instead of an opaque allocation
	// error half way through the upload.
	if err := m.admit(bindings, chunk); err != nil {
		_ = m.Close()
		return nil, err
	}
	if err := m.setup(bindings); err != nil {
		_ = m.Close()
		return nil, err
	}
	if err := m.configurePrefill(chunk); err != nil {
		_ = m.Close()
		return nil, err
	}
	return m, nil
}

// qwen35Footprint is the device memory Open makes resident.
type qwen35Footprint struct {
	weights, activations, pools, logits, prefill uint64
}

func (f qwen35Footprint) total() uint64 {
	return f.weights + f.activations + f.pools + f.logits + f.prefill
}

// admit rejects a resident footprint that does not fit the device or the
// available host memory minus the reserve. It sums the same spec tables the
// allocation paths use, so the admitted budget is the allocated one.
func (m *Model) admit(bindings []binding.Binding, rows int) error {
	var footprint qwen35Footprint
	for _, b := range bindings {
		footprint.weights += uint64(len(b.Packed))
	}
	for _, spec := range m.activationSpecs() {
		footprint.activations += spec.Bytes
	}
	for _, spec := range m.poolSpecs() {
		footprint.pools += spec.Bytes
	}
	footprint.logits = uint64(maxSpecDraft) * uint64(m.config.VocabSize) * 4
	workspace := prefillActivations{}
	workspaceSpecs, _ := m.prefillSpecsInto(&workspace, rows)
	for _, spec := range workspaceSpecs {
		footprint.prefill += spec.Bytes
	}
	available, err := core.HostMemAvailable()
	if err != nil {
		return err
	}
	if f := core.CheckFootprint(footprint.total(), available, m.device.Info().TotalMemory); !f.Fits {
		return fmt.Errorf("gpu: qwen35 UMA admission denied: weights=%d activations=%d pools=%d logits=%d prefill=%d total=%d available=%d reserve=%d device_total=%d bytes",
			footprint.weights, footprint.activations, footprint.pools, footprint.logits, footprint.prefill,
			f.Total, f.Available, f.Reserve, f.DeviceTotal)
	}
	return nil
}

func (m *Model) setup(bindings []binding.Binding) (err error) {
	largest := 0
	for _, b := range bindings {
		largest = max(largest, len(b.Packed))
	}
	// Packed weights are copied through a bounded reusable host chunk, so a
	// large file-backed tensor is never one unbounded host copy or one
	// unbounded pinned transfer.
	uploader, err := core.NewUploader(m.device, m.stream, qwen35UploadChunk, largest)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, uploader.Close()) }()
	for _, b := range bindings {
		if b.Kind != binding.KindPacked || len(b.Packed) == 0 || b.Name == "" {
			return fmt.Errorf("gpu: invalid model weight binding %q", b.Name)
		}
		if _, dup := m.weights[b.Name]; dup {
			return fmt.Errorf("gpu: duplicate model weight binding %q", b.Name)
		}
		buf, err := m.allocDevice(uint64(len(b.Packed)))
		if err != nil {
			return fmt.Errorf("allocate %s: %w", b.Name, err)
		}
		if err := uploader.Upload(buf, b.Packed); err != nil {
			return fmt.Errorf("upload %s: %w", b.Name, err)
		}
		m.weights[b.Name] = weight{buf: buf, dtype: b.DType}
	}
	if err := m.allocActivations(); err != nil {
		return err
	}
	if err := m.allocPools(); err != nil {
		return err
	}
	spec, err := m.allocDevice(uint64(maxSpecDraft) * uint64(m.config.VocabSize) * 4)
	if err != nil {
		return fmt.Errorf("allocate speculative logits: %w", err)
	}
	m.specLogits = spec
	return m.stream.Synchronize()
}

func (m *Model) allocDevice(bytes uint64) (*hip.Buffer, error) {
	if bytes == 0 {
		return nil, fmt.Errorf("zero-byte allocation")
	}
	buf, err := m.device.Alloc(bytes)
	if err != nil {
		return nil, err
	}
	m.all = append(m.all, buf)
	return buf, nil
}

// allocTransient allocates a session-owned buffer that is not tracked in the
// model lifetime list. The session is responsible for closing it.
func (m *Model) allocTransient(bytes uint64) (*hip.Buffer, error) {
	if bytes == 0 {
		return nil, fmt.Errorf("zero-byte allocation")
	}
	return m.device.Alloc(bytes)
}

// Allocations returns the number of model-lifetime device allocations. Session
// buffers are not included; this is used by tests to detect growth.
func (m *Model) Allocations() int { return len(m.all) }

// decodeAttentionWideContext and decodeAttentionTile select the number of key
// positions one split-key decode attention block owns, and must match
// flash_tile in kernels/hip/attention/attention.hip: 32 positions below the
// threshold, 64 above it.
const (
	decodeAttentionWideContext = 1024
	decodeAttentionTile        = 32
	decodeAttentionWideTile    = 64
)

// decodeAttentionScratch returns the float count of the decode attention
// workspace. The tiled kernel writes one partial output vector per head and tile
// plus a running max and normalizer per head and tile, laid out as
// heads * ntiles * (headDim + 2) floats with ntiles = ceil(capacity / tile).
// The serial fallback needs heads * scoreStride floats, so the workspace is the
// larger of the two. scoreStride is the per-head score stride the plan passes
// (the model capacity), which bounds capacity.
func decodeAttentionScratch(heads, headDim, scoreStride, capacity int) uint64 {
	tile := decodeAttentionTile
	if capacity > decodeAttentionWideContext {
		tile = decodeAttentionWideTile
	}
	tiles := (capacity + tile - 1) / tile
	tiled := heads * tiles * (headDim + 2)
	serial := heads * scoreStride
	if tiled > serial {
		return uint64(tiled)
	}
	return uint64(serial)
}

// moeDecodeUsesSelectedRoute reports whether the one-token decode form can use
// AddMoERouteSelected. The selected router keeps the candidates of one row in
// one wave, so it serves at most 1024 experts and 32 selected slots; any other
// shape keeps the binned route and its assignment buffers.
func (m *Model) moeDecodeUsesSelectedRoute() bool {
	cfg := m.config
	return cfg.IsMoE() && cfg.ExpertCount > 0 && cfg.ExpertCount <= 1024 &&
		cfg.ExpertUsedCount > 0 && cfg.ExpertUsedCount <= cfg.ExpertCount &&
		cfg.ExpertUsedCount <= 32
}

// ffnWidth returns the widest feed-forward activation width a layer writes.
// A dense layer writes its single FFN width; an MoE layer writes the shared
// expert and the routed expert widths, so the shared activation buffers must
// hold the wider of the two.
func (m *Model) ffnWidth() int {
	cfg := m.config
	if cfg.IsMoE() {
		return max(cfg.ExpertFFNSize, cfg.SharedFFNSize)
	}
	return cfg.FFNSize
}

// activationSpecs returns the decode activation buffers with their sizes. It is
// a pure size table, so admission can sum it before any allocation.
func (m *Model) activationSpecs() []core.BufferSpec {
	cfg := m.config
	ffnWidth := m.ffnWidth()
	floats := func(dst **hip.Buffer, count uint64) core.BufferSpec {
		return core.BufferSpec{Target: dst, Bytes: count * 4}
	}
	specs := []core.BufferSpec{
		floats(&m.act.x, uint64(cfg.HiddenSize)),
		floats(&m.act.norm, uint64(cfg.HiddenSize)),
		floats(&m.act.q, uint64(cfg.HeadCount*cfg.HeadDim*2)),
		floats(&m.act.k, uint64(cfg.KVHeadCount*cfg.HeadDim)),
		floats(&m.act.v, uint64(cfg.KVHeadCount*cfg.HeadDim)),
		floats(&m.act.attn, uint64(cfg.HeadCount*cfg.HeadDim)),
		floats(&m.act.tmp, uint64(cfg.HiddenSize)),
		floats(&m.act.qkv, uint64(2*cfg.SSMGroupCount*cfg.SSMStateSize+cfg.SSMInnerSize)),
		floats(&m.act.z, uint64(cfg.SSMInnerSize)),
		floats(&m.act.beta, uint64(cfg.SSMTimeStepRank)),
		floats(&m.act.alpha, uint64(cfg.SSMTimeStepRank)),
		floats(&m.act.conv, uint64(2*cfg.SSMGroupCount*cfg.SSMStateSize+cfg.SSMInnerSize)),
		floats(&m.act.gdn, uint64(cfg.SSMInnerSize)),
		floats(&m.act.gdnNorm, uint64(cfg.SSMInnerSize)),
		floats(&m.act.ffnGate, uint64(ffnWidth)),
		floats(&m.act.ffnUp, uint64(ffnWidth)),
		floats(&m.act.logits, uint64(cfg.VocabSize)),
		floats(&m.act.scores, decodeAttentionScratch(cfg.HeadCount, int(cfg.HeadDim), m.capacity, m.capacity)),
	}
	if cfg.IsMoE() {
		experts := uint64(cfg.ExpertCount)
		used := uint64(cfg.ExpertUsedCount)
		specs = append(specs,
			floats(&m.act.moeLogits, experts),
			floats(&m.act.moeIDs, used),
			floats(&m.act.moeWeights, used),
			floats(&m.act.moeAct, used*uint64(cfg.ExpertFFNSize)),
			floats(&m.act.moeOut, used*uint64(cfg.HiddenSize)),
		)
		// The binned route's counts and assignment buckets are only needed by
		// a decode shape the one-wave selected form rejects.
		if !m.moeDecodeUsesSelectedRoute() {
			specs = append(specs,
				floats(&m.act.moeCounts, experts),
				floats(&m.act.moeAssignRows, experts*used),
				floats(&m.act.moeAssignSlots, experts*used),
				floats(&m.act.moeAssignWeights, experts*used),
			)
		}
	}
	// One Q8_1 row wide enough for the widest decode matvec input: hidden for
	// the attention and feed-forward projections, and each layer's own width for
	// its output projection and value path.
	widest := uint64(cfg.HiddenSize)
	for _, width := range []uint64{
		uint64(cfg.HeadCount * cfg.HeadDim),
		uint64(cfg.SSMInnerSize),
		uint64(ffnWidth),
	} {
		if width > widest {
			widest = width
		}
	}
	return append(specs,
		core.BufferSpec{Target: &m.act8.qs, Bytes: widest},
		core.BufferSpec{Target: &m.act8.ds, Bytes: (widest / 32) * 8})
}

func (m *Model) allocActivations() error {
	_, err := core.AllocSpecs(m.activationSpecs(), m.allocDevice)
	return err
}

// poolSpecs returns one K and V block pool per full-attention layer with its
// size. The pools use allocator block IDs directly.
func (m *Model) poolSpecs() []core.BufferSpec {
	cfg := m.config
	bytes := uint64(m.blocks) * uint64(m.blockSize) * m.kvRow
	var specs []core.BufferSpec
	for i := range cfg.BlockCount {
		if cfg.IsRecurrent(i) {
			continue
		}
		specs = append(specs,
			core.BufferSpec{Target: &m.poolK[i], Bytes: bytes},
			core.BufferSpec{Target: &m.poolV[i], Bytes: bytes})
	}
	return specs
}

func (m *Model) allocPools() error {
	specs := m.poolSpecs()
	if _, err := core.AllocSpecs(specs, m.allocDevice); err != nil {
		return err
	}
	for _, spec := range specs {
		if err := m.device.Memset(m.stream, *spec.Target, 0, spec.Bytes); err != nil {
			return err
		}
	}
	return nil
}

// PrefillChunk returns the model's current maximum prefill rows. It reads the
// field under the model lock, so a concurrent resize is never observed half
// applied.
func (m *Model) PrefillChunk() int {
	if m == nil {
		return 0
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	return m.prefillRows
}

// SetPrefillChunk selects the prompt chunk size. Existing sessions detect the
// generation change and rebuild their cached chunk plans.
func (m *Model) SetPrefillChunk(rows int) error {
	if m == nil || m.closed {
		return fmt.Errorf("gpu: model is closed")
	}
	if rows <= 0 {
		return fmt.Errorf("gpu: prefill chunk %d must be positive", rows)
	}
	if rows > maxPrefillChunk {
		rows = maxPrefillChunk
	}
	if rows > m.capacity {
		rows = m.capacity
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	return m.configurePrefill(rows)
}

func (m *Model) configurePrefill(rows int) error {
	if rows <= 0 {
		return fmt.Errorf("gpu: prefill chunk %d must be positive", rows)
	}
	if rows == m.prefillRows && m.prefill.x != nil {
		return nil
	}
	// Build into a fresh local struct and local buffer slice so a failure never
	// closes or partially overwrites the live prefill buffers or cached plans.
	next := prefillActivations{}
	entries, nextBlasEnabled := m.prefillSpecsInto(&next, rows)
	allocFn := m.allocTransient
	if m.prefillAllocHook != nil {
		allocFn = m.prefillAllocHook
	}
	nextAll, allocErr := core.AllocSpecs(entries, allocFn)
	if allocErr != nil {
		return fmt.Errorf("allocate prefill chunk buffer: %w", allocErr)
	}
	// The swap synchronizes the model stream before releasing the old buffers,
	// because old cached plans are invalidated by prefillGen only once the new
	// workspace is swapped in.
	return core.WorkspaceSwap{
		Next: nextAll,
		Old:  m.prefillAll,
		Sync: m.stream.Synchronize,
		Install: func() {
			m.prefill = next
			m.prefillAll = nextAll
			m.attentionBlasEnabled = nextBlasEnabled
			m.prefillRows = rows
			m.prefillGen++
		},
		CommittedError: "prefill resize committed but closing old prefill buffers failed",
	}.Commit()
}

// prefillSpecsInto builds the workspace specs for rows into p and reports
// whether the rocBLAS prefill attention route keeps its scratch. It is a pure
// size table, so admission can sum it before any allocation.
func (m *Model) prefillSpecsInto(p *prefillActivations, rows int) ([]core.BufferSpec, bool) {
	cfg := m.config
	ffnWidth := m.ffnWidth()
	maxWidth := cfg.HiddenSize
	for _, width := range []int{ffnWidth, cfg.HeadCount * cfg.HeadDim, cfg.SSMInnerSize} {
		if width > maxWidth {
			maxWidth = width
		}
	}
	// The rocBLAS routes write n_out*batch FP16 results per matmul, and their
	// widest n_out is either a projection width or the gated-delta-net QKV
	// width. The int8 route stages one Q8_1 activation tile pair for the widest
	// K-quant projection; token_embd and output are excluded because the first
	// is only gathered by the embedding op and the second only feeds the
	// single-row LM head, and their Q8_1 form would reserve memory no prefill
	// matmul reads.
	maxOutWidth := maxWidth
	if convDim := 2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize; convDim > maxOutWidth {
		maxOutWidth = convDim
	}
	// An MoE router writes one logit row per expert; the rocBLAS staging buffer
	// must hold that output when the router selects the FP16 route.
	if cfg.IsMoE() && cfg.ExpertCount > maxOutWidth {
		maxOutWidth = cfg.ExpertCount
	}
	rowElems := func(width int) uint64 { return uint64(rows) * uint64(width) * 4 }
	entries := []core.BufferSpec{
		{Target: &p.x, Bytes: rowElems(cfg.HiddenSize)},
		{Target: &p.norm, Bytes: rowElems(cfg.HiddenSize)},
		{Target: &p.q, Bytes: rowElems(cfg.HeadCount * cfg.HeadDim * 2)},
		{Target: &p.k, Bytes: rowElems(cfg.KVHeadCount * cfg.HeadDim)},
		{Target: &p.v, Bytes: rowElems(cfg.KVHeadCount * cfg.HeadDim)},
		{Target: &p.attn, Bytes: rowElems(cfg.HeadCount * cfg.HeadDim)},
		{Target: &p.tmp, Bytes: rowElems(cfg.HiddenSize)},
		{Target: &p.qkv, Bytes: rowElems(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)},
		{Target: &p.z, Bytes: rowElems(cfg.SSMInnerSize)},
		{Target: &p.beta, Bytes: rowElems(cfg.SSMTimeStepRank)},
		{Target: &p.alpha, Bytes: rowElems(cfg.SSMTimeStepRank)},
		{Target: &p.conv, Bytes: rowElems(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)},
		{Target: &p.gdnNorm, Bytes: rowElems(cfg.SSMInnerSize)},
		{Target: &p.ffnGate, Bytes: rowElems(ffnWidth)},
		{Target: &p.ffnUp, Bytes: rowElems(ffnWidth)},
		{Target: &p.xF16, Bytes: uint64(rows) * uint64(maxWidth) * 2},
		{Target: &p.yF16, Bytes: uint64(rows) * uint64(maxOutWidth) * 2},
		{Target: &p.tokens, Bytes: uint64(rows) * 4},
	}
	if cfg.IsMoE() {
		experts := uint64(cfg.ExpertCount)
		used := uint64(cfg.ExpertUsedCount)
		rowSlots := uint64(rows) * used
		expertWidth := uint64(cfg.ExpertFFNSize)
		hiddenWidth := uint64(cfg.HiddenSize)
		entries = append(entries,
			core.BufferSpec{Target: &p.moeLogits, Bytes: uint64(rows) * experts * 4},
			core.BufferSpec{Target: &p.moeIDs, Bytes: rowSlots * 4},
			core.BufferSpec{Target: &p.moeWeights, Bytes: rowSlots * 4},
			core.BufferSpec{Target: &p.moeCounts, Bytes: experts * 4},
			core.BufferSpec{Target: &p.moeAssignRows, Bytes: experts * rowSlots * 4},
			core.BufferSpec{Target: &p.moeAssignSlots, Bytes: experts * rowSlots * 4},
			core.BufferSpec{Target: &p.moeAssignWeights, Bytes: experts * rowSlots * 4},
			core.BufferSpec{Target: &p.moeGate, Bytes: rowSlots * expertWidth * 4},
			core.BufferSpec{Target: &p.moeUp, Bytes: rowSlots * expertWidth * 4},
			core.BufferSpec{Target: &p.moeOut, Bytes: rowSlots * hiddenWidth * 4},
		)
		// The Q8_1 expert tile only exists when an expert row holds a whole
		// 32-value quantization group; the tiny F32 fixture has a shorter
		// expert width and selects the FP32 grouped route.
		if expertWidth%32 == 0 {
			entries = append(entries,
				core.BufferSpec{Target: &p.moeQ8, Bytes: rowSlots * expertWidth},
				core.BufferSpec{Target: &p.moeDS, Bytes: rowSlots * (expertWidth / 32) * 8},
			)
		}
	}
	p.attentionBlas = nil
	p.attentionSplit = nil
	arch, _, _ := strings.Cut(m.device.Info().GCNArch, ":")
	measuredRows := rows == 512 || (m.kvType == tensor.F16 && (rows == 1024 || rows == 2048))
	splitMinPosition := 6144
	if m.kvType == tensor.Q8_0 {
		splitMinPosition = 8192
	}
	if arch == "gfx1151" && measuredRows && m.capacity >= splitMinPosition+512 &&
		cfg.HeadDim == 256 && cfg.HeadCount == 4*cfg.KVHeadCount &&
		!m.forceTiledAttention {
		values := 4*(cfg.HeadDim+2) + 1
		bytes := uint64(rows) * uint64(cfg.HeadCount) * uint64(values) * 4
		entries = append(entries, core.BufferSpec{Target: &p.attentionSplit, Bytes: bytes})
	}
	nextBlasEnabled := m.attentionBlasCapable
	if nextBlasEnabled {
		// Per-chunk reusable FP16 Q/K/V, attention-score, and PV matrices.
		// The bound keeps the default path from reserving an unbounded amount
		// of device memory for large KV pools.
		qElems := uint64(cfg.HeadCount) * uint64(rows) * uint64(cfg.HeadDim)
		kvElems := uint64(cfg.KVHeadCount) * uint64(m.capacity) * uint64(cfg.HeadDim)
		scoreElems := uint64(cfg.HeadCount) * uint64(rows) * uint64(m.capacity)
		bytes := 6*qElems + 4*kvElems + 6*scoreElems
		if bytes > maxAttentionBlasScratch {
			nextBlasEnabled = false
		} else {
			entries = append(entries, core.BufferSpec{Target: &p.attentionBlas, Bytes: bytes})
		}
	}
	// Q8_1 activations for the int8 prefill GEMM: one int8 value per element
	// and one float2 block scale pair per 32 values.
	entries = append(entries,
		core.BufferSpec{Target: &p.xQ8, Bytes: uint64(rows) * uint64(maxOutWidth)},
		core.BufferSpec{Target: &p.xDS, Bytes: uint64(rows) * ((uint64(maxOutWidth) + 31) / 32) * 8})
	return entries, nextBlasEnabled
}

// lmHeadWeightName returns the bound LM head key from model output metadata.
// The map fallback only serves tests that construct Model literals directly.
func (m *Model) lmHeadWeightName() string {
	if m.outputName != "" {
		return m.outputName
	}
	if _, ok := m.weights["output.weight"]; ok {
		return "output.weight"
	}
	return "token_embd.weight"
}

func (m *Model) weight(name string) (weight, error) {
	w, ok := m.weights[name]
	if !ok {
		return weight{}, fmt.Errorf("missing device weight %q", name)
	}
	return w, nil
}

// CopyBlock copies one complete KV block for every full-attention layer. It is
// synchronous with the model stream and is used for private prefix blocks.
func (m *Model) CopyBlock(dst, src int) error {
	if dst < 0 || dst >= m.blocks || src < 0 || src >= m.blocks {
		return fmt.Errorf("gpu: KV block copy %d <- %d is out of range", dst, src)
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	rowBytes := uint64(m.blockSize) * m.kvRow
	dstOff := uint64(dst) * rowBytes
	srcOff := uint64(src) * rowBytes
	copies := 0
	for i := range m.poolK {
		if m.poolK[i] == nil {
			continue
		}
		if err := m.device.CopyBuffer(m.stream, m.poolK[i], dstOff, m.poolK[i], srcOff, rowBytes, nil); err != nil {
			return err
		}
		if err := m.device.CopyBuffer(m.stream, m.poolV[i], dstOff, m.poolV[i], srcOff, rowBytes, nil); err != nil {
			return err
		}
		copies++
	}
	if copies == 0 {
		return nil
	}
	return m.stream.Synchronize()
}

// Allocator returns the shared KV block allocator.
func (m *Model) Allocator() *memory.Allocator { return m.alloc }

// BlockSize returns the KV block size.
func (m *Model) BlockSize() int { return m.blockSize }

// VocabSize returns the model vocabulary size.
func (m *Model) VocabSize() int { return m.config.VocabSize }

// Capacity returns the maximum number of positions in the pool.
func (m *Model) Capacity() int { return m.capacity }

// Close releases the stream, device, and every allocation. Sessions must be
// closed first; Close rejects the call while any session is open.
func (m *Model) Close() error {
	if m == nil {
		return nil
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return nil
	}
	if m.active != 0 {
		return fmt.Errorf("gpu: model still has %d open sessions", m.active)
	}
	m.closed = true
	var err error
	if m.stream != nil {
		err = m.stream.Synchronize()
	}
	for i := len(m.prefillAll) - 1; i >= 0; i-- {
		err = errors.Join(err, m.prefillAll[i].Close())
	}
	m.prefillAll = nil
	for i := len(m.all) - 1; i >= 0; i-- {
		err = errors.Join(err, m.all[i].Close())
	}
	m.all = nil
	if m.event != nil {
		err = errors.Join(err, m.event.Close())
	}
	if m.stream != nil {
		err = errors.Join(err, m.stream.Close())
	}
	if m.device != nil {
		err = errors.Join(err, m.device.Close())
	}
	return err
}
