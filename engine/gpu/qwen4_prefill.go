//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

type qwen4PrefillBuffers struct {
	qwen4Activations
	tokens, gdnPrepared                *hip.Buffer
	tokensAlt                          *hip.Buffer
	moeCounts, moeOffsets, moeTiles    *hip.Buffer
	moeF16Tiles                        *hip.Buffer
	moeAssignRows, moeAssignSlots      *hip.Buffer
	moeAssignWeights, moeGate, moeUp   *hip.Buffer
	moeQ8, moeDS, xQ8, xDS, xF16, yF16 *hip.Buffer
	moeF16                             *hip.Buffer
	sharedQ8, sharedDS                 *hip.Buffer
	hcInjectAlt, hcLowRankBF16         *hip.Buffer
	hcNormScales                       *hip.Buffer
	mtpTailResidual                    *hip.Buffer
	mtpTailSubOut                      *hip.Buffer
	mtpTailInject                      *hip.Buffer
	pleStagedAlt                       *hip.Buffer
	hNextnBatch                        *hip.Buffer
	mtpSource, mtpConcat               *hip.Buffer
}

const (
	qwen4QSAFallbackStrip = 16
	qwen4QSAMidStrip      = 64
	qwen4QSAWideStrip     = 128
	// Bound the model-wide scratch growth, including for shared page pools.
	qwen4QSAExtraScoreBytes = 8 << 20
)

func qwen4QSAWideScoreShape(c *qwen4exp.Config, indexDType tensor.DType, gcnArch string) bool {
	arch, _, _ := strings.Cut(gcnArch, ":")
	return arch == "gfx1151" && indexDType == tensor.F16 &&
		c.IndexerHeadCount == 4 && c.IndexerHeadDim == 128
}

func (m *Qwen4Model) qsaWideScoreShape() bool {
	return m.device != nil && qwen4QSAWideScoreShape(m.config, m.idxType, m.DeviceArchitecture())
}

// qwen4QSAScoreStripLimit applies equally to allocation and plan creation.
// The capacity is measured in possible input tokens before rounding to pages.
func qwen4QSAScoreStripLimit(rows, capacity, ratio, topK int64, wideShape bool) int64 {
	if !wideShape || capacity/ratio <= topK/ratio {
		return min(rows, qwen4QSAFallbackStrip)
	}
	return min(rows, qwen4QSAWideStrip)
}

func qwen4QSAScoreAllocBytes(rows, capacity, ratio, topK int64, wideShape bool) uint64 {
	stride := uint64(capacity/ratio) * 4
	base := uint64(min(rows, qwen4QSAFallbackStrip)) * stride
	limit := qwen4QSAScoreStripLimit(rows, capacity, ratio, topK, wideShape)
	return min(uint64(limit)*stride, base+qwen4QSAExtraScoreBytes)
}

func qwen4QSAPrefillStripRows(rows, capacity, tableCapacity, ratio, topK int64, wideShape bool, scratchBytes uint64) int64 {
	limit := qwen4QSAScoreStripLimit(rows, capacity, ratio, topK, wideShape)
	stride := uint64(tableCapacity/ratio) * 4
	for _, width := range [...]int64{qwen4QSAWideStrip, qwen4QSAMidStrip} {
		strip := min(limit, width)
		if uint64(strip)*stride <= scratchBytes {
			return strip
		}
	}
	return min(limit, qwen4QSAFallbackStrip)
}

func (m *Qwen4Model) prefillSpecs(rows int) []bufferSpec {
	return m.prefillSpecsInto(&m.prefill, rows)
}

func (m *Qwen4Model) prefillSpecsInto(p *qwen4PrefillBuffers, rows int) []bufferSpec {
	if rows <= 1 {
		return nil
	}
	c, w := m.config, m.width
	r := int64(rows)
	var specs []bufferSpec
	add := func(dst **hip.Buffer, bytes uint64) {
		specs = append(specs, bufferSpec{dst, bytes})
	}
	floats := func(width int64, buffers ...**hip.Buffer) {
		for _, dst := range buffers {
			add(dst, uint64(r*width)*4)
		}
	}

	floats(1, &p.tokens, &p.tokensAlt)
	floats(w.hc, &p.residual, &p.hcNorm, &p.hcGate)
	floats(c.HCLowRank, &p.hcLowRank)
	floats(c.HCCount, &p.hcInject, &p.hcInjectAlt)
	floats(c.HCCount, &p.hcNormScales)
	if m.prefillBLAS {
		add(&p.hcLowRankBF16, uint64(r*c.HCLowRank)*2)
	}
	floats(c.HiddenSize, &p.subIn, &p.subOut)
	if c.MTPCompressRatio != 0 {
		floats(w.hc, &p.hNextnBatch)
		// The MTP prompt target plan runs the last layer's FFN for the whole
		// chunk for draft hidden states, then replays the final row through the
		// plain-prefill cropped path. These buffers hold the final row's
		// pre-FFN residual, attention output, and gates across that pass.
		add(&p.mtpTailResidual, uint64(w.hc)*4)
		add(&p.mtpTailSubOut, uint64(c.HiddenSize)*4)
		add(&p.mtpTailInject, uint64(c.HCCount)*4)
		mtpRows := min(r, qwen4MTPPrefillBlockRows)
		add(&p.mtpSource, uint64(mtpRows)*uint64(w.hc)*4)
		add(&p.mtpConcat, uint64(mtpRows)*uint64(c.HCCount)*uint64(2*c.HiddenSize)*4)
	}
	if len(c.PLE.Layers) > 0 {
		add(&p.pleStaged, uint64(r*c.PLE.HeadCount)*m.pleRowBytes)
		add(&p.pleStagedAlt, uint64(r*c.PLE.HeadCount)*m.pleRowBytes)
		floats(c.HiddenSize, &p.pleEmb, &p.pleValue)
		floats(w.hc, &p.pleKey, &p.pleQuery, &p.pleGated, &p.pleNormConv)
	}
	var hasGDN bool
	var minRatio int64
	for _, ratio := range c.CompressRatios {
		if ratio == 0 {
			hasGDN = true
		} else if minRatio == 0 || ratio < minRatio {
			minRatio = ratio
		}
	}
	if hasGDN {
		floats(w.conv, &p.qkv, &p.conv)
		floats(c.SSMInnerSize, &p.z, &p.gdnNorm)
		floats(c.SSMTimeStepRank, &p.beta, &p.alpha)
		prepared := w.conv - c.SSMInnerSize + 2*c.SSMTimeStepRank
		if c.SSMStateSize == 128 && (minRatio == 0 || 2*w.query < prepared) {
			floats(prepared, &p.gdnPrepared)
		}
	}
	if minRatio > 0 {
		floats(2*w.query, &p.q)
		floats(w.kv, &p.k, &p.v)
		floats(w.query, &p.attn)
		floats(w.indexer, &p.idxQ)
		floats(c.IndexerHeadDim, &p.idxK)
		floats(c.IndexerTopK/minRatio, &p.idxSel)
		capacity := int64(m.blocks * m.blockSize)
		add(&p.idxScores, qwen4QSAScoreAllocBytes(r, capacity, minRatio, c.IndexerTopK, m.qsaWideScoreShape()))
	}
	used, ffn := c.ExpertUsedCount, c.ExpertFFNSize
	floats(c.ExpertCount, &p.moeLogits)
	add(&p.moeCounts, uint64(c.ExpertCount)*4)
	add(&p.moeOffsets, uint64(c.ExpertCount)*4)
	if tilesBytes, err := hip.MoETilesBytes(r, c.ExpertCount, used); err == nil {
		add(&p.moeTiles, tilesBytes)
	}
	if tilesBytes, err := hip.MoEF16TilesBytes(r, c.ExpertCount, used); err == nil {
		add(&p.moeF16Tiles, tilesBytes)
	}
	floats(used, &p.moeIDs, &p.moeWeights)
	paddedRows, err := hip.MoEPaddedRows(r, c.ExpertCount, used)
	if err != nil {
		// Dimensions are validated before allocation; keep a conservative local
		// bound if the helper ever rejects them.
		paddedRows = r*used + 15*min(c.ExpertCount, r*used)
	}
	paddedEntryBytes := uint64(paddedRows) * 4
	add(&p.moeAssignRows, paddedEntryBytes)
	add(&p.moeAssignSlots, paddedEntryBytes)
	add(&p.moeAssignWeights, paddedEntryBytes)
	floats(used*ffn, &p.moeGate, &p.moeUp)
	floats(used*c.HiddenSize, &p.moeOut)
	if ffn%32 == 0 {
		add(&p.moeQ8, uint64(r*used*ffn))
		add(&p.moeDS, uint64(r*used*(ffn/32))*8)
	}
	if m.qwen4MoEF16Available() {
		add(&p.moeF16, uint64(paddedRows)*uint64(ffn)*2)
	}
	floats(c.SharedFFNSize, &p.sharedGate, &p.sharedUp)
	floats(c.HiddenSize, &p.sharedOut)
	// The shared down projection quantizes its own 512-wide input. Keep it
	// separate from xQ8 so the Q8_1 of subIn produced by the shared gate/up
	// pair survives for the routed experts.
	sharedQ8Bytes := uint64(r * c.SharedFFNSize)
	if tiled, err := hip.Q8TiledLayoutBytes(r, c.SharedFFNSize); err == nil && tiled > sharedQ8Bytes {
		sharedQ8Bytes = tiled
	}
	add(&p.sharedQ8, sharedQ8Bytes)
	add(&p.sharedDS, uint64(r*((c.SharedFFNSize+31)/32))*8)

	maxIn := max(w.hc, c.HiddenSize, w.query, c.SSMInnerSize, c.SharedFFNSize, c.HCLowRank)
	xQ8Bytes := uint64(r * maxIn)
	if tiled, err := hip.Q8TiledLayoutBytes(r, maxIn); err == nil && tiled > xQ8Bytes {
		xQ8Bytes = tiled
	}
	add(&p.xQ8, xQ8Bytes)
	add(&p.xDS, uint64(r*((maxIn+31)/32))*8)
	if m.prefillBLAS || m.qwen4MoEF16Available() || m.qwen4DenseF16Available() {
		maxOut := max(maxIn, w.conv, 2*w.query, w.indexer, c.ExpertCount)
		add(&p.xF16, uint64(r*maxIn)*2)
		if m.prefillBLAS {
			add(&p.yF16, uint64(r*maxOut)*2)
		}
	}
	return specs
}

func (m *Qwen4Model) prefillLogitBytes(rows int) uint64 {
	if rows <= 1 {
		return 0
	}
	return uint64(maxSpecDraft*m.config.VocabSize) * 4
}

// closePrefillBufferList closes a list of partially allocated prefill buffers
// and joins cleanup errors (used only for temporary pre-swap allocations).
func closePrefillBufferList(list []*hip.Buffer, extra ...*hip.Buffer) error {
	var err error
	for i := len(list) - 1; i >= 0; i-- {
		err = errors.Join(err, list[i].Close())
	}
	for _, buf := range extra {
		if buf != nil {
			err = errors.Join(err, buf.Close())
		}
	}
	return err
}

// allocPrefillInto allocates a complete new prefill buffer set into local
// temporaries without mutating any model field. On any allocation failure it
// closes every temporary buffer (and any new logits buffer) and returns the
// joined error, leaving existing model buffers and plans intact.
func (m *Qwen4Model) allocPrefillInto(rows int, allocLogits bool, specs []bufferSpec) (
	bufs qwen4PrefillBuffers, list []*hip.Buffer, newLogits *hip.Buffer, err error) {
	internal := m.prefillSpecsInto(&bufs, rows)
	if len(specs) != len(internal) {
		return bufs, nil, nil, fmt.Errorf("gpu: qwen4exp prefill spec count mismatch %d vs %d", len(specs), len(internal))
	}
	allocFn := m.device.Alloc
	if m.prefillAllocHook != nil {
		allocFn = m.prefillAllocHook
	}
	for _, spec := range internal {
		buf, aerr := allocFn(spec.bytes)
		if aerr != nil {
			return bufs, nil, nil, fmt.Errorf("gpu: allocate qwen4exp prefill: %w",
				errors.Join(aerr, closePrefillBufferList(list)))
		}
		*spec.target = buf
		list = append(list, buf)
	}
	// The grouped gate rows also hold the one-row selected expert output.
	bufs.moeAct = bufs.moeGate
	if allocLogits {
		newLogits, err = allocFn(m.prefillLogitBytes(rows))
		if err != nil {
			return bufs, nil, nil, fmt.Errorf("gpu: allocate qwen4exp prefill logits: %w",
				errors.Join(err, closePrefillBufferList(list)))
		}
	}
	return bufs, list, newLogits, nil
}

// allocatePrefill allocates a fresh workspace set and installs it into a model
// whose prefill workspace is empty (model Open). Failure leaves m unchanged.
func (m *Qwen4Model) allocatePrefill(rows int, specs []bufferSpec) (err error) {
	bufs, list, newLogits, err := m.allocPrefillInto(rows, rows > 1 && m.specLogits == nil, specs)
	if err != nil {
		return err
	}
	m.prefill = bufs
	m.prefillBufs = list
	if newLogits != nil {
		m.specLogits = newLogits
	}
	m.prefillRows = rows
	return nil
}

// releasePrefill closes the current prefill buffers on model teardown. SetPrefillChunk
// never calls this before a replacement is ready; it swaps atomically instead.
func (m *Qwen4Model) releasePrefill(keepLogits bool) error {
	var err error
	for _, buf := range m.prefillBufs {
		err = errors.Join(err, buf.Close())
	}
	m.prefillBufs = nil
	if !keepLogits && m.specLogits != nil {
		err = errors.Join(err, m.specLogits.Close())
		m.specLogits = nil
	}
	m.prefill = qwen4PrefillBuffers{}
	m.prefillRows = 1
	return err
}

// PrefillChunk returns the model's current maximum prefill rows.
func (m *Qwen4Model) PrefillChunk() int {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	return m.prefillRows
}

// SetPrefillChunk resizes the shared scratch atomically: new buffers are
// allocated into temporaries and old buffers are closed only after a successful
// swap and prefillGen increment. A failed resize leaves the old workspace, usage,
// and cached plans live and unchanged. Sessions rebuild plans at next submission.
func (m *Qwen4Model) SetPrefillChunk(rows int) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed || rows <= 0 {
		return fmt.Errorf("gpu: qwen4exp prefill resize requires a live model and positive rows")
	}
	rows = min(rows, m.prefillRowLimit(), qwen4MaxPrefillChunk, m.blocks*m.blockSize)
	if rows == m.prefillRows {
		return nil
	}
	specs := m.prefillSpecs(rows)
	next := m.usage
	next.TotalDeviceBytes -= next.PrefillBytes
	next.PrefillBytes = m.prefillLogitBytes(rows)
	if math.MaxUint64-next.TotalDeviceBytes < next.PrefillBytes {
		return fmt.Errorf("gpu: qwen4exp prefill memory budget overflows")
	}
	next.TotalDeviceBytes += next.PrefillBytes
	for _, spec := range specs {
		if math.MaxUint64-next.TotalDeviceBytes < spec.bytes {
			return fmt.Errorf("gpu: qwen4exp prefill memory budget overflows")
		}
		next.PrefillBytes += spec.bytes
		next.TotalDeviceBytes += spec.bytes
	}
	available, err := qwen4MemAvailable()
	if err != nil {
		return err
	}
	if err := checkQwen4PrefillResize(m.usage, next, available, m.device.Info().TotalMemory); err != nil {
		return err
	}
	// Allocate the new workspace into local temporaries BEFORE touching old
	// buffers, cached plans, usage, or prefillGen. On failure old plans and
	// buffers remain fully live and unchanged.
	nextBufs, nextList, nextLogits, err := m.allocPrefillInto(rows, rows > 1 && m.specLogits == nil, specs)
	if err != nil {
		return err
	}
	// Synchronize before releasing old buffers so in-flight GPU work on the old
	// workspace completes before its memory is freed or swapped out.
	if err := m.synchronizeStreams(); err != nil {
		return errors.Join(err, closePrefillBufferList(nextList, nextLogits))
	}
	oldBufs := m.prefillBufs
	oldLogits := m.specLogits
	m.prefill = nextBufs
	m.prefillBufs = nextList
	m.prefillRows = rows
	if nextLogits != nil {
		m.specLogits = nextLogits
	} else if rows <= 1 {
		m.specLogits = nil
	}
	m.usage = next
	m.prefillGen++

	// Old cached session plans are invalidated by prefillGen on their next use;
	// close old buffers only after the swap and generation advance.
	closeErr := closePrefillBufferList(oldBufs)
	if rows <= 1 && oldLogits != nil {
		closeErr = errors.Join(closeErr, oldLogits.Close())
	}
	if closeErr != nil {
		return fmt.Errorf("gpu: prefill resize committed but closing old buffers failed: %w", closeErr)
	}
	return nil
}

func checkQwen4PrefillResize(old, next Qwen4MemoryUsage, available, deviceTotal uint64) error {
	// MemAvailable is an incremental budget at resize: resident model
	// allocations remain in place and the previous workspace is reclaimable.
	reserve := min(uint64(2<<30), available/10)
	if next.TotalDeviceBytes > deviceTotal ||
		(next.PrefillBytes > old.PrefillBytes && next.PrefillBytes-old.PrefillBytes > available-reserve) {
		return fmt.Errorf("gpu: qwen4exp UMA prefill resize denied: prefill=%d old_prefill=%d total=%d available=%d reserve=%d device_total=%d bytes",
			next.PrefillBytes, old.PrefillBytes, next.TotalDeviceBytes, available, reserve, deviceTotal)
	}
	return nil
}
