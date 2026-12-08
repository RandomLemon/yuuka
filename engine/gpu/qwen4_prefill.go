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
	moeAssignRows, moeAssignSlots      *hip.Buffer
	moeAssignWeights, moeGate, moeUp   *hip.Buffer
	moeQ8, moeDS, xQ8, xDS, xF16, yF16 *hip.Buffer
	moeF16                             *hip.Buffer
	sharedQ8, sharedDS                 *hip.Buffer
	hcInjectAlt, hcLowRankBF16         *hip.Buffer
	hcNormScales                       *hip.Buffer
	pleStagedAlt                       *hip.Buffer
	hNextnBatch                        *hip.Buffer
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

func (m *Qwen4Model) prefillSpecs(rows int) []qwen4BufferSpec {
	if rows <= 1 {
		return nil
	}
	p, c, w := &m.prefill, m.config, m.width
	r := int64(rows)
	var specs []qwen4BufferSpec
	add := func(dst **hip.Buffer, bytes uint64) {
		specs = append(specs, qwen4BufferSpec{dst, bytes})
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
	floats(used, &p.moeIDs, &p.moeWeights, &p.moeAssignRows, &p.moeAssignSlots, &p.moeAssignWeights)
	floats(used*ffn, &p.moeGate, &p.moeUp)
	floats(used*c.HiddenSize, &p.moeOut)
	if ffn%32 == 0 {
		add(&p.moeQ8, uint64(r*used*ffn))
		add(&p.moeDS, uint64(r*used*(ffn/32))*8)
	}
	if m.qwen4MoEF16Available() {
		add(&p.moeF16, uint64(r)*uint64(used*ffn)*2)
	}
	floats(c.SharedFFNSize, &p.sharedGate, &p.sharedUp)
	floats(c.HiddenSize, &p.sharedOut)
	// The shared down projection quantizes its own 512-wide input. Keep it
	// separate from xQ8 so the Q8_1 of subIn produced by the shared gate/up
	// pair survives for the routed experts.
	add(&p.sharedQ8, uint64(r*c.SharedFFNSize))
	add(&p.sharedDS, uint64(r*((c.SharedFFNSize+31)/32))*8)

	maxIn := max(w.hc, c.HiddenSize, w.query, c.SSMInnerSize, c.SharedFFNSize, c.HCLowRank)
	add(&p.xQ8, uint64(r*maxIn))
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

func (m *Qwen4Model) allocatePrefill(rows int, specs []qwen4BufferSpec) (err error) {
	defer func() {
		if err != nil {
			err = errors.Join(err, m.releasePrefill(false))
		}
	}()
	for _, spec := range specs {
		buf, err := m.device.Alloc(spec.bytes)
		if err != nil {
			return fmt.Errorf("gpu: allocate qwen4exp prefill: %w", err)
		}
		*spec.target = buf
		m.prefillBufs = append(m.prefillBufs, buf)
	}
	if rows > 1 && m.specLogits == nil {
		m.specLogits, err = m.device.Alloc(m.prefillLogitBytes(rows))
		if err != nil {
			return fmt.Errorf("gpu: allocate qwen4exp prefill logits: %w", err)
		}
	}
	// The grouped gate rows also hold the one-row selected expert output.
	m.prefill.moeAct = m.prefill.moeGate
	m.prefillRows = rows
	return nil
}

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

// SetPrefillChunk resizes the shared scratch. Sessions rebuild their cached
// chunk plans at their next submission.
func (m *Qwen4Model) SetPrefillChunk(rows int) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed || rows <= 0 {
		return fmt.Errorf("gpu: qwen4exp prefill resize requires a live model and positive rows")
	}
	rows = min(rows, m.prefillRowLimit(), maxPrefillChunk, m.blocks*m.blockSize)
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
	if err := m.stream.Synchronize(); err != nil {
		return err
	}
	m.prefillGen++
	m.usage.TotalDeviceBytes -= m.usage.PrefillBytes
	m.usage.PrefillBytes = 0
	if err := m.releasePrefill(rows > 1); err != nil {
		return errors.Join(err, m.releasePrefill(false))
	}
	if err := m.allocatePrefill(rows, specs); err != nil {
		return err
	}
	m.usage = next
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
