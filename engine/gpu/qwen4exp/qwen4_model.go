//go:build hip && linux

package qwen4exp

import (
	"errors"
	"fmt"
	"github.com/yuuka-ai/yuuka/tensor/quant"
	"math"
	"os"
	"strings"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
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

const (
	packedHCDownInput    = 10240
	packedHCDownOutput   = 320
	qwen4HCFusionMinRows = 32
)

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
		pleTable:   model.PLETable, weights: make(map[string]weight, len(weights)), outputName: "token_embd.weight",
	}
	if !model.OutputTied() {
		m.outputName = "output.weight"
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
	packableShape := m.width.hc == packedHCDownInput && c.HCLowRank == packedHCDownOutput && c.HCCount == 4
	if q4.PackedHCDown && !packableShape {
		return nil, fmt.Errorf("gpu: packed HC down requires four streams and 10240 by 320 weights")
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
		if packableShape && w.packHCDown {
			// This is a subset of the checked backbone byte count.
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
	available, err := qwen4MemAvailable()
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
		arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
		if arch == "gfx1151" {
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

// uploadWeights copies packed bytes through bounded, reusable staging. Large
// file-backed hipMemcpy inputs can spend minutes pinning mapped pages on UMA.
// The synchronous host copy transfers only the reusable host chunk to HIP.
// When ReencodePrefillQ8 is enabled it also uploads the Q8_0 prefill copies
// and keeps the original packed weights resident for decode.
func (m *Qwen4Model) uploadWeights(weights []qwen4WeightSpec, largestUpload int) (err error) {
	host := make([]byte, min(largestUpload, qwen4UploadChunk))
	var stage *hip.Buffer
	if largestUpload > qwen4UploadChunk {
		stage, err = m.device.Alloc(qwen4UploadChunk)
		if err != nil {
			return fmt.Errorf("gpu: allocate qwen4exp upload staging: %w", err)
		}
		defer func() { err = errors.Join(err, stage.Close()) }()
	}
	for _, w := range weights {
		buf, err := m.device.Alloc(w.bytes())
		if err != nil {
			return fmt.Errorf("gpu: allocate %s: %w", w.name, err)
		}
		m.all = append(m.all, buf)
		if w.packed == nil {
			err = m.device.UploadFloats(buf, w.floats)
		} else if len(w.packed) <= len(host) {
			chunk := host[:len(w.packed)]
			copy(chunk, w.packed)
			err = m.device.Upload(buf, chunk)
		} else {
			err = m.uploadPackedChunks(buf, stage, host, w.packed)
		}
		if err != nil {
			return fmt.Errorf("gpu: upload %s: %w", w.name, err)
		}
		m.weights[w.name] = weight{buf: buf, dtype: w.dtype}
	}
	if m.opts.PackedHCDown {
		m.packedHCDown = make(map[string]*hip.Buffer)
		// Keep the original weight upload order and reuse its bounded host stage.
		for _, w := range weights {
			if !w.packHCDown {
				continue
			}
			dst := host[:len(w.packed)]
			packHCDownWeights(dst, w.packed)
			buf, err := m.device.Alloc(w.bytes())
			if err != nil {
				return fmt.Errorf("gpu: allocate packed HC down %s: %w", w.name, err)
			}
			m.all = append(m.all, buf)
			if err := m.device.Upload(buf, dst); err != nil {
				return fmt.Errorf("gpu: upload packed HC down %s: %w", w.name, err)
			}
			m.packedHCDown[w.name] = buf
		}
	}
	if m.opts.ReencodePrefillQ8 {
		m.prefillWeights = make(map[string]weight)
		for _, w := range weights {
			if !w.reencode {
				continue
			}
			buf, err := m.uploadReencodedQ8(w, stage, host)
			if err != nil {
				return fmt.Errorf("gpu: re-encode %s: %w", w.name, err)
			}
			m.prefillWeights[w.name] = weight{buf: buf, dtype: tensor.Q8_0}
		}
	}
	return nil
}

// packHCDownWeights interleaves the two 16-byte K spans of each fragment
// across 64 output channels. Both slices are disjoint and contain one BF16 tensor.
func packHCDownWeights(dst, src []byte) {
	const channels, spanBytes = 64, 16
	offset := 0
	for n0 := 0; n0 < packedHCDownOutput; n0 += channels {
		for k := 0; k < 2*packedHCDownInput; k += 2 * spanBytes {
			for half := 0; half < 2; half++ {
				for n := n0; n < n0+channels; n++ {
					pos := n*2*packedHCDownInput + k + half*spanBytes
					copy(dst[offset:offset+spanBytes], src[pos:pos+spanBytes])
					offset += spanBytes
				}
			}
		}
	}
}

func (m *Qwen4Model) uploadPackedChunks(dst, stage *hip.Buffer, host, packed []byte) error {
	for off := 0; off < len(packed); {
		n := min(len(host), len(packed)-off)
		chunk := host[:n]
		copy(chunk, packed[off:off+n])
		if err := m.device.Upload(stage, chunk); err != nil {
			return fmt.Errorf("stage at byte %d: %w", off, err)
		}
		if err := m.device.CopyBuffer(m.stream, dst, uint64(off), stage, 0, uint64(n), nil); err != nil {
			return fmt.Errorf("copy at byte %d: %w", off, errors.Join(err, m.stream.Synchronize()))
		}
		if err := m.stream.Synchronize(); err != nil {
			return fmt.Errorf("complete copy at byte %d: %w", off, err)
		}
		off += n
	}
	return nil
}

// uploadReencodedQ8 converts one packed matrix row by row through the CPU
// reference decoder and quantizer into a resident Q8_0 device buffer. Rows are
// bounded by the reusable upload host chunk so large tensors never create a
// second host copy of the whole matrix.
func (m *Qwen4Model) uploadReencodedQ8(w qwen4WeightSpec, stage *hip.Buffer, host []byte) (*hip.Buffer, error) {
	totalBytes, q8RowBytes, rows, err := w.q8ReencodeGeometry()
	if err != nil {
		return nil, err
	}
	srcRowBytes, err := w.dtype.RowBytes(w.cols)
	if err != nil {
		return nil, err
	}
	if uint64(len(w.packed)) != srcRowBytes*uint64(rows) {
		return nil, fmt.Errorf("packed bytes %d do not match %d rows of %d bytes",
			len(w.packed), rows, srcRowBytes)
	}
	buf, err := m.device.Alloc(totalBytes)
	if err != nil {
		return nil, err
	}
	m.all = append(m.all, buf)
	rowF32 := make([]float32, w.cols)
	chunkRows := len(host) / int(q8RowBytes)
	if chunkRows <= 0 {
		return nil, fmt.Errorf("upload staging of %d bytes cannot hold one %d-byte Q8_0 row",
			len(host), q8RowBytes)
	}
	if int64(chunkRows) > rows {
		chunkRows = int(rows)
	}
	for row := int64(0); row < rows; {
		n := min(int64(chunkRows), rows-row)
		dst := host[:int(n)*int(q8RowBytes)]
		for i := int64(0); i < n; i++ {
			srcOff := uint64(row+i) * srcRowBytes
			if err := quant.DequantizeRow(rowF32, w.dtype, w.packed[srcOff:srcOff+srcRowBytes]); err != nil {
				return nil, fmt.Errorf("row %d: %w", row+i, err)
			}
			rowDst := dst[int(i)*int(q8RowBytes) : int(i+1)*int(q8RowBytes)]
			if err := quant.QuantizeQ8_0Row(rowDst, rowF32); err != nil {
				return nil, fmt.Errorf("row %d: %w", row+i, err)
			}
		}
		if totalBytes <= uint64(len(host)) {
			if err := m.device.Upload(buf, dst); err != nil {
				return nil, err
			}
		} else {
			if stage == nil {
				return nil, errors.New("upload staging buffer is missing")
			}
			if err := m.device.Upload(stage, dst); err != nil {
				return nil, fmt.Errorf("stage row %d: %w", row, err)
			}
			off := uint64(row) * q8RowBytes
			if err := m.device.CopyBuffer(m.stream, buf, off, stage, 0, uint64(len(dst)), nil); err != nil {
				return nil, fmt.Errorf("copy row %d: %w", row, errors.Join(err, m.stream.Synchronize()))
			}
			if err := m.stream.Synchronize(); err != nil {
				return nil, fmt.Errorf("complete copy row %d: %w", row, err)
			}
		}
		row += n
	}
	return buf, nil
}

// prefillWeight returns the resident Q8_0 re-encoded weight for prefill when
// ReencodePrefillQ8 produced one, and the original weight otherwise.
func (m *Qwen4Model) prefillWeight(name string) weight {
	if w, ok := m.prefillWeights[name]; ok {
		return w
	}
	return m.weights[name]
}

func qwen4MemAvailable() (uint64, error) {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, fmt.Errorf("gpu: read UMA memory availability: %w", err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		value, ok := strings.CutPrefix(line, "MemAvailable:")
		if !ok {
			continue
		}
		var kib uint64
		if _, err := fmt.Sscanf(value, "%d kB", &kib); err != nil || kib > math.MaxUint64/1024 {
			break
		}
		return kib * 1024, nil
	}
	return 0, fmt.Errorf("gpu: invalid MemAvailable in /proc/meminfo")
}

func selectQwen4PackedHCDown(opts Qwen4ExpOptions, chunk int, native bool, packedBytes uint64) (uint64, error) {
	if opts.DisablePackedHCDown {
		return 0, nil
	}
	var requirement string
	switch {
	case packedBytes == 0:
		requirement = "eligible BF16 HC down and up weights and BF16 prefill scratch"
	case chunk < qwen4HCFusionMinRows:
		requirement = "a prefill capacity of at least 32 rows"
	case !native:
		requirement = "a native gfx1151 build and device"
	default:
		return packedBytes, nil
	}
	if opts.PackedHCDown {
		return 0, fmt.Errorf("gpu: packed HC down requires %s", requirement)
	}
	return 0, nil
}

// admitQwen4Load selects the resident footprint before any device allocations.
// The upload span contributes to admission and is released before model open
// returns. The packed HC-down copy is optional unless required; the prefill
// re-encode copy is required when requested so an opted-in model never opens
// without its declared prefill layout.
func admitQwen4Load(u Qwen4MemoryUsage, packedBytes, reencodeBytes, uploadBytes, available, deviceTotal uint64,
	requirePacked, requireReencode bool) (Qwen4MemoryUsage, error) {
	if uploadBytes > math.MaxUint64-u.TotalDeviceBytes {
		return Qwen4MemoryUsage{}, fmt.Errorf("gpu: qwen4exp upload memory budget overflows")
	}
	admission := u
	admission.TotalDeviceBytes += uploadBytes
	admission.ActivationBytes += uploadBytes
	budget := func(usePacked, useReencode bool) (Qwen4MemoryUsage, error) {
		candidate := admission
		if usePacked {
			if packedBytes > math.MaxUint64-candidate.TotalDeviceBytes {
				return Qwen4MemoryUsage{}, fmt.Errorf("gpu: qwen4exp packed HC down memory budget overflows")
			}
			candidate.PackedHCDownBytes = packedBytes
			candidate.TotalDeviceBytes += packedBytes
		}
		if useReencode {
			if reencodeBytes > math.MaxUint64-candidate.TotalDeviceBytes {
				return Qwen4MemoryUsage{}, fmt.Errorf("gpu: qwen4exp prefill re-encode memory budget overflows")
			}
			candidate.PrefillReencodeBytes = reencodeBytes
			candidate.TotalDeviceBytes += reencodeBytes
		}
		if err := admitQwen4Memory(candidate, available, deviceTotal); err != nil {
			return Qwen4MemoryUsage{}, err
		}
		return candidate, nil
	}
	accept := func(candidate Qwen4MemoryUsage) (Qwen4MemoryUsage, error) {
		u.PackedHCDownBytes = candidate.PackedHCDownBytes
		u.PrefillReencodeBytes = candidate.PrefillReencodeBytes
		u.TotalDeviceBytes += candidate.PackedHCDownBytes + candidate.PrefillReencodeBytes
		return u, nil
	}
	usePacked := packedBytes != 0
	useReencode := reencodeBytes != 0
	candidate, err := budget(usePacked, useReencode)
	if err == nil {
		return accept(candidate)
	}
	if useReencode && !requireReencode {
		useReencode = false
		if candidate, err = budget(usePacked, useReencode); err == nil {
			return accept(candidate)
		}
	}
	if usePacked && !requirePacked {
		usePacked = false
		if candidate, err = budget(usePacked, useReencode); err == nil {
			return accept(candidate)
		}
	}
	return Qwen4MemoryUsage{}, err
}

func admitQwen4Memory(u Qwen4MemoryUsage, available, deviceTotal uint64) error {
	reserve := min(uint64(2<<30), available/10)
	if u.TotalDeviceBytes > deviceTotal || u.TotalDeviceBytes > available-reserve {
		return fmt.Errorf("gpu: qwen4exp UMA admission denied: backbone=%d packed_hc_down=%d prefill_reencode=%d kv=%d indexer=%d act=%d prefill=%d total=%d available=%d reserve=%d device_total=%d bytes",
			u.BackboneDeviceBytes, u.PackedHCDownBytes, u.PrefillReencodeBytes, u.KVPoolBytes, u.IndexerPoolBytes, u.ActivationBytes,
			u.PrefillBytes, u.TotalDeviceBytes, available, reserve, deviceTotal)
	}
	return nil
}

func (m *Qwen4Model) activationSpecs() []core.BufferSpec {
	a, c, w := &m.act, m.config, m.width
	var out []core.BufferSpec
	floats := func(dst **hip.Buffer, count int64) {
		out = append(out, core.BufferSpec{Target: dst, Bytes: uint64(count) * 4})
	}
	for _, dst := range []**hip.Buffer{&a.residual, &a.hcNorm, &a.hcGate} {
		floats(dst, w.hc)
	}
	floats(&a.hcLowRank, c.HCLowRank)
	floats(&a.hcInject, c.HCCount)
	floats(&a.subIn, c.HiddenSize)
	floats(&a.subOut, c.HiddenSize)
	if len(c.PLE.Layers) != 0 {
		out = append(out, core.BufferSpec{Target: &a.pleStaged, Bytes: uint64(c.PLE.HeadCount) * m.pleRowBytes})
		floats(&a.pleEmb, c.HiddenSize)
		floats(&a.pleValue, c.HiddenSize)
		for _, dst := range []**hip.Buffer{&a.pleKey, &a.pleQuery, &a.pleGated, &a.pleNormConv} {
			floats(dst, w.hc)
		}
	}
	var hasGDN bool
	var maxBudget, maxBlocks int64
	for _, ratio := range c.AllRatios() {
		if ratio == 0 {
			hasGDN = true
		} else {
			maxBudget = max(maxBudget, c.IndexerTopK/ratio)
			maxBlocks = max(maxBlocks, int64(m.blocks*m.blockSize)/ratio)
		}
	}
	if hasGDN {
		floats(&a.qkv, w.conv)
		floats(&a.conv, w.conv)
		for _, dst := range []**hip.Buffer{&a.z, &a.gdn, &a.gdnNorm} {
			floats(dst, c.SSMInnerSize)
		}
		floats(&a.beta, c.SSMTimeStepRank)
		floats(&a.alpha, c.SSMTimeStepRank)
	}
	if maxBlocks > 0 {
		floats(&a.q, 2*w.query)
		floats(&a.k, w.kv)
		floats(&a.v, w.kv)
		floats(&a.attn, w.query)
		floats(&a.idxQ, w.indexer)
		floats(&a.idxK, c.IndexerHeadDim)
		floats(&a.idxSel, maxBudget)
		floats(&a.idxScores, maxBlocks)
		floats(&a.qsaSplit, int64(hip.QSADecodeSplits)*c.HeadCount*(c.HeadDim+2))
	}
	floats(&a.moeLogits, c.ExpertCount)
	floats(&a.moeIDs, c.ExpertUsedCount)
	floats(&a.moeWeights, c.ExpertUsedCount)
	floats(&a.moeAct, c.ExpertUsedCount*c.ExpertFFNSize)
	floats(&a.moeOut, c.ExpertUsedCount*c.HiddenSize)
	floats(&a.sharedGate, c.SharedFFNSize)
	floats(&a.sharedUp, c.SharedFFNSize)
	floats(&a.sharedOut, c.HiddenSize)
	floats(&a.logits, c.VocabSize)
	if c.MTPCompressRatio != 0 {
		floats(&a.mtpEmb, c.HiddenSize)
		floats(&a.mtpENorm, c.HiddenSize)
		floats(&a.mtpHNorm, w.hc)
		floats(&a.mtpConcat, 2*w.hc)
		floats(&a.hNextn, w.hc)
		floats(&a.hNextnOut, w.hc)
	}
	return out
}

func (m *Qwen4Model) poolSpecs() []core.BufferSpec {
	ratios := m.config.AllRatios()
	n := len(ratios)
	m.poolK, m.poolV, m.poolIdx = make([]*hip.Buffer, n), make([]*hip.Buffer, n), make([]*hip.Buffer, n)
	var out []core.BufferSpec
	rows := uint64(m.blocks * m.blockSize)
	for i, ratio := range ratios {
		if ratio > 0 {
			out = append(out,
				core.BufferSpec{Target: &m.poolK[i], Bytes: rows * m.kvRow},
				core.BufferSpec{Target: &m.poolV[i], Bytes: rows * m.kvRow},
				core.BufferSpec{Target: &m.poolIdx[i], Bytes: rows / uint64(ratio) * m.idxRow})
		}
	}
	return out
}

func (m *Qwen4Model) allocSpec(spec core.BufferSpec, zero bool) error {
	buf, err := m.device.Alloc(spec.Bytes)
	if err != nil {
		return err
	}
	*spec.Target = buf
	m.all = append(m.all, buf)
	if zero {
		return m.device.Memset(m.stream, buf, 0, buf.Bytes())
	}
	return nil
}

// MemoryUsage returns the persistent residency budget for the current chunk.
func (m *Qwen4Model) MemoryUsage() Qwen4MemoryUsage {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	return m.usage
}

// Allocations returns the number of live model-owned device buffers.
func (m *Qwen4Model) Allocations() int {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	count := len(m.all) + len(m.prefillBufs)
	if m.specLogits != nil {
		count++
	}
	return count
}

// HasMTP reports whether the loaded qwen4exp model carries a draft block.
func (m *Qwen4Model) HasMTP() bool {
	return m != nil && m.config != nil && m.config.MTPCompressRatio != 0 &&
		m.config.NextNPredictLayers != 0
}

// MTPSessionBytes returns the per-session device bytes that MTP decode adds
// over a plain decode session: the target checkpoint copy of the non-paged
// state, the draft indexer-tail checkpoint, and the draft argmax/token/hidden
// scratch. The session's paged draft KV uses the same block table and pool
// allocation already budgeted for the request.
func (m *Qwen4Model) MTPSessionBytes() uint64 {
	if !m.HasMTP() {
		return 0
	}
	codec, err := modelqwen4exp.NewSnapshotCodec(m.config)
	if err != nil {
		return 0
	}
	var state, tail uint64
	for _, part := range codec.Parts() {
		switch part.Kind {
		case modelqwen4exp.SnapshotPLEHistory:
			continue
		case modelqwen4exp.SnapshotIndexerTail:
			n := uint64(part.Size - 4)
			state += n
			if part.MTP {
				tail = n
			}
		default:
			state += uint64(part.Size)
		}
	}
	bytes := state + tail
	bytes += 3 * uint64(maxSpecDraft) * 4 // argmax, draft tokens, verify argmax
	bytes += 4                            // device draft token slot
	bytes += 4 * uint64(m.width.hc) * 4   // src, previous, pending, target hidden rows
	return bytes
}

// VocabSize returns the model vocabulary size.
func (m *Qwen4Model) VocabSize() int { return int(m.config.VocabSize) }

// DefaultStopTokens returns the model-specific stop tokens beyond tokenizer
// EOS (the PLE EOS token when configured).
func (m *Qwen4Model) DefaultStopTokens() []int32 {
	if m == nil || m.config == nil {
		return nil
	}
	return m.config.DefaultStopTokens()
}

// DeviceArchitecture returns the device's architecture name.
func (m *Qwen4Model) DeviceArchitecture() string { return m.device.Info().GCNArch }

// SetPackedHCDown selects the packed or original prefill route for subsequent
// submissions. Enabling it requires an open model with packed weights.
// It keeps both weight layouts resident and invalidates cached prefill plans.
func (m *Qwen4Model) SetPackedHCDown(enabled bool) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return fmt.Errorf("gpu: packed HC down requires an open model with packed weights")
	}
	if m.active > 1 {
		return fmt.Errorf("gpu: SetPackedHCDown is a benchmark-only route override and requires a single session (active sessions: %d); use Qwen4ExpOptions at Open for shared/serving models", m.active)
	}
	if enabled && len(m.packedHCDown) == 0 {
		return fmt.Errorf("gpu: packed HC down requires an open model with packed weights")
	}
	if m.opts.PackedHCDown != enabled {
		m.opts.PackedHCDown = enabled
		m.prefillGen++
	}
	return nil
}

// SetMoEVerifySelected selects the small-batch selected-expert verify route for
// subsequent submissions. Enabling it forces the selected route on the tier-1
// path too; disabling it lists the grouped work-tile route for A/B measurement
// even on the production fast route. It invalidates cached prefill plans.
func (m *Qwen4Model) SetMoEVerifySelected(enabled bool) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return fmt.Errorf("gpu: qwen4exp model is closed")
	}
	if m.active > 1 {
		return fmt.Errorf("gpu: SetMoEVerifySelected is a benchmark-only route override and requires a single session (active sessions: %d); use Qwen4ExpOptions at Open for shared/serving models", m.active)
	}
	moE, grouped := enabled, !enabled
	if m.opts.Tuning.MoE.VerifySelected != moE || m.opts.Tuning.MoE.DisableVerifySelected != grouped {
		m.opts.Tuning.MoE.VerifySelected = moE
		m.opts.Tuning.MoE.DisableVerifySelected = grouped
		m.prefillGen++
	}
	return nil
}

// SetMTPAdaptiveDepth toggles the acceptance-adaptive draft length for
// subsequent MTP decodes. It does not invalidate cached prefill plans.
func (m *Qwen4Model) SetMTPAdaptiveDepth(enabled bool) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return fmt.Errorf("gpu: qwen4exp model is closed")
	}
	if m.active > 1 {
		return fmt.Errorf("gpu: SetMTPAdaptiveDepth is a benchmark-only route override and requires a single session (active sessions: %d); use Qwen4ExpOptions at Open for shared/serving models", m.active)
	}
	m.opts.MTPAdaptiveDepth = enabled
	return nil
}

// Allocator returns the allocator shared by the model's KV and indexer pools.
func (m *Qwen4Model) Allocator() *memory.Allocator { return m.alloc }

// BlockSize returns the number of token positions in each page.
func (m *Qwen4Model) BlockSize() int { return m.blockSize }

// CopyBlock copies one physical page of main KV and compressed indexer keys.
// It returns only after all submitted copies have finished.
func (m *Qwen4Model) CopyBlock(dst, src int) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed || dst < 0 || src < 0 || dst >= m.blocks || src >= m.blocks {
		return fmt.Errorf("gpu: invalid qwen4exp page copy %d <- %d", dst, src)
	}
	if dst == src {
		return nil
	}
	for i, ratio := range m.config.AllRatios() {
		if ratio == 0 {
			continue
		}
		kvBytes := uint64(m.blockSize) * m.kvRow
		for _, page := range []struct {
			buf   *hip.Buffer
			bytes uint64
		}{{m.poolK[i], kvBytes}, {m.poolV[i], kvBytes}, {m.poolIdx[i], uint64(m.blockSize/int(ratio)) * m.idxRow}} {
			if err := m.device.CopyBuffer(m.stream, page.buf, uint64(dst)*page.bytes,
				page.buf, uint64(src)*page.bytes, page.bytes, nil); err != nil {
				return errors.Join(err, m.stream.Synchronize())
			}
		}
	}
	return m.stream.Synchronize()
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
