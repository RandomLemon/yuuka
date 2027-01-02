//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/internal/config"
	"github.com/yuuka-ai/yuuka/memory"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// weight binds one packed device weight buffer to its tensor dtype.
type weight struct {
	buf   *hip.Buffer
	dtype tensor.DType
}

// qwen4ModelOptions is the merged shared and qwen4exp option pair stored on a
// Qwen4Model.
type qwen4ModelOptions struct {
	core.Options
	Qwen4ExpOptions
}

const (
	defaultPrefillChunk = core.DefaultPrefillChunk
	maxSpecDraft        = core.MaxSpecDraft
)

// Qwen4MemoryUsage records persistent model allocation sizes and the host
// mapping size. Session state and allocator overhead are separate.
type Qwen4MemoryUsage struct {
	BackboneDeviceBytes, PLEHostMmapBytes uint64
	PackedHCDownBytes                     uint64
	PrefillReencodeBytes                  uint64
	KVPoolBytes, IndexerPoolBytes         uint64
	ActivationBytes, PrefillBytes         uint64
	TotalDeviceBytes                      uint64
}

type qwen4Activations struct {
	residual, hcNorm, hcGate, hcLowRank, hcInject, subIn, subOut *hip.Buffer
	pleStaged, pleEmb, pleKey, pleValue, pleQuery                *hip.Buffer
	pleGated, pleNormConv                                        *hip.Buffer
	qkv, z, beta, alpha, conv, gdn, gdnNorm                      *hip.Buffer
	q, k, v, attn, idxQ, idxK, idxSel, idxScores, qsaSplit       *hip.Buffer
	moeLogits, moeIDs, moeWeights, moeAct, moeOut                *hip.Buffer
	sharedGate, sharedUp, sharedOut, logits                      *hip.Buffer
	mtpEmb, mtpENorm, mtpHNorm, mtpConcat, hNextn, hNextnOut     *hip.Buffer
}

// Keep the host-to-device transfer bounded even for a full expert matrix.
const qwen4UploadChunk = 16 << 20

const qwen4HCFusionMinRows = 32

// qwen4PrefillRowCap bounds one qwen4exp prefill submission. Above 16 rows the
// planner keeps the 16-row arithmetic: the dense projections take the
// weight-staged streaming form where it is measured faster and the row-blocked
// route otherwise, the shared expert stays on separate gate/up and down
// projections, and the routed experts take the typed grouped kernels, which are
// bitwise equal to the grouped kernels. The measured row sweep that selected
// 128 rows is in docs/benchmarks/qwen4_35b_a3b.md.
const qwen4PrefillRowCap = 128

// The fast prefill route submits up to 2048 rows and is the production route
// for plan rows of at least qwen4FastPrefillMinRows. Shorter plans keep the
// tier-1 arithmetic of the 16-row submission. The measured 1024-row chunk is
// below twice the 512-row wall and the 2048-row chunk is below four times it;
// the chunk sizes and their class attribution are recorded in
// docs/benchmarks/qwen4_35b_a3b.md.
const (
	// qwen4FastPrefillRowCap is the production qwen4exp prefill row cap. The
	// cap admits one 2048-row fast submission; the measured 4096, 8192, and
	// 14208-row submissions were slower per token on the GSQ-RCO checkpoint
	// (see docs/benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md), so the default
	// stays at 2048. qwen4MaxPrefillChunk is the wider ceiling admitted through
	// core.Qwen4ExpOptions.Tuning.Prefill.RowLimit for long-context measurement.
	qwen4FastPrefillRowCap  = 2048
	qwen4FastPrefillMinRows = 128
	// qwen4FastTailMinRows is the smallest final-tail row count that takes the
	// lower-row fast routes after a fast prefill chunk. It matches the
	// quantized grouped MoE row floor; shorter tails keep tier 1.
	qwen4FastTailMinRows = 16
	qwen4MaxPrefillChunk = 16384
)

// prefillRowLimit returns the largest prefill submission this model admits.
// It is the production row cap unless Qwen4ExpOptions.Tuning.Prefill.RowLimit overrides it.
func (m *Qwen4Model) prefillRowLimit() int { return m.rowLimit }

type qwen4Widths struct {
	hc, query, kv, indexer, conv, key int64
}

// Qwen4Model owns shared device weights, activations, and paged pools. Keep
// the GGUF reader open until Close so sessions can stage rows from the host
// PLE mapping. Close sessions before closing the model.
type Qwen4Model struct {
	config *modelqwen4exp.Config
	width  qwen4Widths
	usage  Qwen4MemoryUsage

	device     *hip.Device
	stream     *hip.Stream
	sideStream *hip.Stream
	event      *hip.Event
	stepMu     sync.Mutex
	closed     bool
	active     int

	plePoolMu      sync.Mutex
	plePoolCond    *sync.Cond
	plePool        *qwen4PLEPool
	plePoolUsers   int
	plePoolClosing bool

	alloc             *memory.Allocator
	blocks, blockSize int
	kvType, idxType   tensor.DType
	kvRow, idxRow     uint64
	poolK, poolV      []*hip.Buffer
	poolIdx           []*hip.Buffer

	weights        map[string]weight
	prefillWeights map[string]weight
	packedHCDown   map[string]*hip.Buffer
	outputName     string
	all            []*hip.Buffer
	act            qwen4Activations
	pleTable       tensor.Matrix
	pleRowBytes    uint64
	pleReadAdvice  func() error
	opts           qwen4ModelOptions
	runtimeEnv     config.RuntimeEnv

	prefill              qwen4PrefillBuffers
	prefillBufs          []*hip.Buffer
	prefillRows          int
	prefillGen           uint64
	prefillAllocHook     func(uint64) (*hip.Buffer, error) // test-only allocation failure injection
	specLogits           *hip.Buffer
	prefillBLAS          bool
	disableLastLayerCrop bool
	rowLimit             int
	moeDiag              *qwen4MoEDiag
	prefillEvents        [2]*hip.Event
}

// prefillTokens returns the token staging buffer of a prefill slot.
func (m *Qwen4Model) prefillTokens(slot int) *hip.Buffer {
	if slot == 1 {
		return m.prefill.tokensAlt
	}
	return m.prefill.tokens
}

// prefillPLE returns the PLE staging buffer of a prefill slot.
func (m *Qwen4Model) prefillPLE(slot int) *hip.Buffer {
	if slot == 1 {
		return m.prefill.pleStagedAlt
	}
	return m.prefill.pleStaged
}

// qwen4MoEDiag holds opt-in diagnostic hooks used exclusively by benchmark and
// snapshot tests. Production and standard benchmark plans leave moeDiag nil.
type qwen4MoEDiag struct {
	countsDst  *hip.Buffer
	dumpLayer  int
	dumpActive bool
}

func (d *qwen4MoEDiag) isDumpLayer(layer int) bool {
	return d != nil && d.dumpActive && d.dumpLayer == layer
}

// OpenQwen4 validates the loaded model and admits its device footprint before
// allocating. Weights come exclusively from the model-owned logical binding list.
func OpenQwen4(model *modelqwen4exp.Model, opts core.Options, q4 Qwen4ExpOptions) (_ *Qwen4Model, err error) {
	// Parse all Go runtime env overrides exactly once at model Open and merge
	// before any row-limit or validation decision. Invalid values fail Open.
	runtimeEnv, err := config.ParseRuntimeEnv(config.OSLookup)
	if err != nil {
		return nil, err
	}
	applyRuntimeEnv(&opts, &q4, runtimeEnv)
	if err := q4.Validate(opts); err != nil {
		return nil, err
	}
	if opts.Blocks <= 0 || opts.BlockSize <= 0 || opts.Blocks > math.MaxInt32/opts.BlockSize {
		return nil, fmt.Errorf("gpu: invalid qwen4exp paging geometry")
	}
	weights, err := qwen4Weights(model, opts.BlockSize)
	if err != nil {
		return nil, err
	}
	var reencodeBytes uint64
	if q4.ReencodePrefillQ8 {
		for i := range weights {
			if !qwen4ReencodeEligible(weights[i]) {
				continue
			}
			size, _, _, err := weights[i].q8ReencodeGeometry()
			if err != nil {
				return nil, err
			}
			if math.MaxUint64-reencodeBytes < size {
				return nil, fmt.Errorf("gpu: qwen4exp prefill re-encode budget overflows")
			}
			weights[i].reencode = true
			weights[i].reencodeBytes = size
			reencodeBytes += size
		}
	}
	m := &Qwen4Model{
		config: model.Config, blocks: opts.Blocks, blockSize: opts.BlockSize, opts: qwen4ModelOptions{Options: opts, Qwen4ExpOptions: q4},
		runtimeEnv: runtimeEnv,
		pleTable:   model.PLETable, weights: make(map[string]weight, len(weights)), outputName: tensorname.TokenEmbedding,
	}
	if !model.OutputTied() {
		m.outputName = tensorname.Output
	}
	m.pleReadAdvice = model.PLEAdviseRandom()
	m.pleRowBytes, err = model.PLETable.DType.RowBytes(model.Config.PLE.HeadDim)
	if err != nil {
		return nil, err
	}
	m.kvType = core.DefaultKVType
	if opts.KVTypeSet {
		m.kvType = opts.KVType
	}
	m.idxType = tensor.F16
	if m.kvType == tensor.F32 {
		m.idxType = tensor.F32
	}
	c := m.config
	m.width = qwen4Widths{
		hc: c.HCCount * c.HiddenSize, query: c.HeadCount * c.HeadDim,
		kv: c.KVHeadCount * c.HeadDim, indexer: c.IndexerHeadCount * c.IndexerHeadDim,
		key: c.SSMGroupCount * c.SSMStateSize,
	}
	m.width.conv = 2*m.width.key + c.SSMInnerSize
	if _, packedSupported := route.PackedHCDownSupported(c.HiddenSize, c.HCCount, c.HCLowRank); q4.PackedHCDown && !packedSupported {
		var supportedText string
		for i, cap := range route.PackedHCDownCapabilities() {
			if i > 0 {
				supportedText += ", "
			}
			supportedText += fmt.Sprintf("%d streams x %d hidden -> %d by %d weights at %d rows",
				cap.Streams, cap.Hidden, cap.Hidden*cap.Streams, cap.LowRank, cap.PackedInputRows)
		}
		return nil, fmt.Errorf("gpu: packed HC down capability unavailable for hidden=%d streams=%d low_rank=%d (supported: %s)",
			c.HiddenSize, c.HCCount, c.HCLowRank, supportedText)
	}
	for _, width := range []int64{m.width.hc, 2 * m.width.query, m.width.kv, m.width.indexer, m.width.conv,
		c.HCLowRank, c.VocabSize, c.ExpertFFNSize, c.SharedFFNSize, c.IndexerTopK} {
		if width <= 0 || width > math.MaxInt32 {
			return nil, fmt.Errorf("gpu: qwen4exp width %d exceeds the device plan range", width)
		}
	}
	if m.kvRow, err = hip.KVRowBytes(m.kvType, m.width.kv); err != nil {
		return nil, err
	}
	if m.idxRow, err = hip.KVRowBytes(m.idxType, c.IndexerHeadDim); err != nil {
		return nil, err
	}
	acts, pools := m.activationSpecs(), m.poolSpecs()
	var u = Qwen4MemoryUsage{PLEHostMmapBytes: uint64(len(m.pleTable.Data))}
	add := func(target *uint64, bytes uint64) error {
		if math.MaxUint64-*target < bytes || math.MaxUint64-u.TotalDeviceBytes < bytes {
			return fmt.Errorf("gpu: qwen4exp device memory budget overflows")
		}
		*target += bytes
		u.TotalDeviceBytes += bytes
		return nil
	}
	var largestPacked, largestReencoded int
	var packedHCDownBytes uint64
	for _, w := range weights {
		largestPacked = max(largestPacked, len(w.packed))
		if w.reencode {
			largestReencoded = max(largestReencoded, int(w.reencodeBytes))
		}
		if (w.dtype == tensor.F16 || w.dtype == tensor.BF16) && w.prefillMatrix {
			m.prefillBLAS = true
		}
		if err := add(&u.BackboneDeviceBytes, w.bytes()); err != nil {
			return nil, err
		}
		if w.packHCDown {
			// This is a subset of the checked backbone byte count; the weight
			// list only marks packHCDown when the capability check matched.
			packedHCDownBytes += w.bytes()
		}
	}
	if !m.prefillBLAS {
		packedHCDownBytes = 0
	}
	for _, spec := range acts {
		if err := add(&u.ActivationBytes, spec.Bytes); err != nil {
			return nil, err
		}
	}
	for i, spec := range pools {
		target := &u.KVPoolBytes
		if i%3 == 2 {
			target = &u.IndexerPoolBytes
		}
		if err := add(target, spec.Bytes); err != nil {
			return nil, err
		}
	}
	m.rowLimit = qwen4PrefillRowCap
	if q4.Tuning.Prefill.RowLimit > 0 {
		m.rowLimit = q4.Tuning.Prefill.RowLimit
	} else if q4.PrefillFastNumerics {
		m.rowLimit = qwen4FastPrefillRowCap
	}
	chunk := opts.PrefillChunk
	if chunk <= 0 {
		chunk = defaultPrefillChunk
	}
	chunk = min(chunk, m.prefillRowLimit(), qwen4MaxPrefillChunk, m.blocks*m.blockSize)
	if chunk <= 0 {
		return nil, fmt.Errorf("gpu: qwen4exp prefill chunk %d is not a row block", chunk)
	}
	m.device, err = hip.Open(0)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, m.Close())
		}
	}()
	prefill := m.prefillSpecs(chunk)
	if err := add(&u.PrefillBytes, m.prefillLogitBytes(chunk)); err != nil {
		return nil, err
	}
	for _, spec := range prefill {
		if err := add(&u.PrefillBytes, spec.Bytes); err != nil {
			return nil, err
		}
	}
	info := m.device.Info()
	packedHCDownBytes, err = selectQwen4PackedHCDown(q4, chunk, info.PackedHCDownBF16, packedHCDownBytes)
	if err != nil {
		return nil, err
	}
	available, err := core.HostMemAvailable()
	if err != nil {
		return nil, err
	}
	largestUpload := max(largestPacked, largestReencoded)
	var uploadBytes uint64
	if largestUpload > qwen4UploadChunk {
		uploadBytes = qwen4UploadChunk
	}
	m.usage, err = admitQwen4Load(u, packedHCDownBytes, reencodeBytes, uploadBytes, available,
		info.TotalMemory, q4.PackedHCDown, q4.ReencodePrefillQ8)
	if err != nil {
		return nil, err
	}
	m.opts.PackedHCDown = m.usage.PackedHCDownBytes != 0
	if q4.ReencodePrefillQ8 && m.usage.PrefillReencodeBytes != reencodeBytes {
		return nil, fmt.Errorf("gpu: qwen4exp prefill re-encode admission lost %d of %d bytes",
			m.usage.PrefillReencodeBytes, reencodeBytes)
	}
	m.alloc, err = memory.NewAllocator(m.blocks, m.blockSize)
	if err != nil {
		return nil, err
	}
	m.stream, err = m.device.NewStream()
	if err != nil {
		return nil, err
	}
	if !q4.Tuning.MoE.DisableSharedExpertOverlap {
		if core.IsMeasuredTarget(m.DeviceArchitecture()) {
			if m.sideStream, err = m.device.NewStream(); err != nil {
				return nil, err
			}
		}
	}
	m.event, err = m.device.NewEvent()
	if err != nil {
		return nil, err
	}
	for slot := range m.prefillEvents {
		if m.prefillEvents[slot], err = m.device.NewEvent(); err != nil {
			return nil, err
		}
	}
	if err := m.uploadWeights(weights, largestUpload); err != nil {
		return nil, err
	}
	for _, spec := range acts {
		if err := m.allocSpec(spec, false); err != nil {
			return nil, fmt.Errorf("gpu: allocate qwen4exp activations: %w", err)
		}
	}
	for _, spec := range pools {
		if err := m.allocSpec(spec, true); err != nil {
			return nil, fmt.Errorf("gpu: allocate qwen4exp pools: %w", err)
		}
	}
	if err := m.allocatePrefill(chunk, prefill); err != nil {
		return nil, err
	}
	if err := m.stream.Synchronize(); err != nil {
		return nil, err
	}
	return m, nil
}

// synchronizeStreams waits for the main stream and the optional side stream.
func (m *Qwen4Model) synchronizeStreams() error {
	return core.SyncStreams(m.stream, m.sideStream)
}

// Close releases model resources after all sessions have closed.
func (m *Qwen4Model) Close() error {
	if m == nil {
		return nil
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return nil
	}
	if m.active != 0 {
		return fmt.Errorf("gpu: qwen4exp model still has %d open sessions", m.active)
	}
	m.closed = true
	m.closePLEPool()
	var err error
	if m.stream != nil || m.sideStream != nil {
		err = m.synchronizeStreams()
	}
	err = errors.Join(err, m.releasePrefill(false))
	for i := len(m.all) - 1; i >= 0; i-- {
		err = errors.Join(err, m.all[i].Close())
	}
	m.all = nil
	m.packedHCDown = nil
	if m.event != nil {
		err = errors.Join(err, m.event.Close())
	}
	for slot := range m.prefillEvents {
		if m.prefillEvents[slot] != nil {
			err = errors.Join(err, m.prefillEvents[slot].Close())
			m.prefillEvents[slot] = nil
		}
	}
	if m.stream != nil {
		err = errors.Join(err, m.stream.Close())
		m.stream = nil
	}
	if m.sideStream != nil {
		err = errors.Join(err, m.sideStream.Close())
		m.sideStream = nil
	}
	if m.device != nil {
		err = errors.Join(err, m.device.Close())
	}
	m.pleTable = tensor.Matrix{}
	m.pleReadAdvice = nil
	return err
}
