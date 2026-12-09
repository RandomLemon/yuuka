//go:build hip && linux

package gpu

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

// usePrefillHCFusion reports whether the sublayer mix may run as one fused BF16
// kernel. The fusion stages its operands in BF16, so it is a tier-2 route:
// tier 1 keeps the row-blocked projections that reproduce the 16-row
// arithmetic.
func (m *Qwen4Model) usePrefillHCFusion(prefix string, rows int64) bool {
	c := m.config
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	return m.fastPrefill(rows) && m.prefillBLAS &&
		arch == "gfx1151" && c.HCCount == 4 && c.HiddenSize%64 == 0 && c.HCLowRank%64 == 0 &&
		m.weights[prefix+"down.weight"].dtype == tensor.BF16 &&
		m.weights[prefix+"up.weight"].dtype == tensor.BF16
}

// usePrefillHCFusionQ8 reports whether the Qwen4 fast prefill may run the Q8_0
// hyper-connection pair: the fused norm/inject/Q8_1 kernel for the int8 down,
// and the fused up projection plus read-mix that reconstructs each stream lane
// from the residual and the per-(row,stream) scales. The route is gfx1151-only
// and applies at 128 rows or more; tier-1 plans and DisablePrefillHCQ8 keep the
// split norm, quantize, up projection, and read-mix.
func (m *Qwen4Model) usePrefillHCFusionQ8(prefix string, rows int64) bool {
	c := m.config
	if m.opts.DisablePrefillHCQ8 || m.device == nil || !m.fastPrefill(rows) {
		return false
	}
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	if arch != "gfx1151" || c.HCCount != 4 || c.HiddenSize%32 != 0 || c.HCLowRank%64 != 0 {
		return false
	}
	down, up := m.weights[prefix+"down.weight"], m.weights[prefix+"up.weight"]
	inject := m.weights[prefix+"inject.weight"]
	if down.dtype != tensor.Q8_0 || inject.dtype != tensor.Q8_0 {
		return false
	}
	return up.dtype == tensor.Q8_0 || up.dtype == tensor.Q6_K
}

// addQwen4HCMixQ8 runs the prefill hyper-connection mix with the fused Q8_0
// pair. The norm/inject/Q8_1 kernel feeds the int8 down and records one scale
// per (row,stream); the fused up/read-mix rebuilds each stream lane from the
// residual, that scale, and the stream norm weights, so the FP32 normalized
// matrix and the up-projection gates are never materialized.
func (m *Qwen4Model) addQwen4HCMixQ8(p *hip.Plan, a *qwen4Activations, prefix string, rows int64,
	residualOff uint64, inject bool) error {
	if !inject {
		return fmt.Errorf("gpu: %s fused Q8 hyper-connection mix needs the injection gates", prefix)
	}
	if residualOff != 0 {
		return fmt.Errorf("gpu: %s fused Q8 hyper-connection mix needs a zero residual offset", prefix)
	}
	// The unpaired mix keeps one launch for the whole chunk. The paired updater
	// drives addQwen4HCMixQ8Rows per block.
	return m.addQwen4HCMixQ8Rows(p, a, prefix, 0, rows, false)
}

// addQwen4HCMixQ8Rows is addQwen4HCMixQ8 for rows rows starting at row0. It
// exists so a pending residual update and the norm/quant that consumes it can
// be submitted as one cache-resident block. normReady reports that the fused
// reduce/combine op already produced this mixer's norm scales, Q8_1 digits, and
// injection gates, so the norm/quant launch is skipped.
func (m *Qwen4Model) addQwen4HCMixQ8Rows(p *hip.Plan, a *qwen4Activations, prefix string,
	row0, rows int64, normReady bool) error {
	pf, c := &m.prefill, m.config
	width := m.width.hc
	down := m.weights[prefix+"down.weight"]
	injectW := m.weights[prefix+"inject.weight"]
	normW := m.weights[prefix+"norm.weight"].buf
	up := m.weights[prefix+"up.weight"]
	residualBytes := uint64(row0) * uint64(width) * 4
	streamBytes := uint64(row0) * uint64(c.HCCount) * 4
	q8Bytes := uint64(row0) * uint64(width)
	dsBytes := uint64(row0) * uint64(width/32) * 8
	lowBytes := uint64(row0) * uint64(c.HCLowRank) * 4
	subBytes := uint64(row0) * uint64(c.HiddenSize) * 4
	// The fused norm/quant writes the Q8_1 activation for the int8 down, the
	// per-stream scales for the up/mix, and the injection gates in one kernel,
	// so the FP32 normalized matrix is never materialized.
	if !normReady {
		if err := p.AddHCNormQuantQ8At(a.residual, normW, injectW.buf, a.hcInject, pf.hcNormScales,
			pf.xQ8, pf.xDS, [7]uint64{residualBytes, 0, 0, streamBytes, streamBytes, q8Bytes, dsBytes},
			c.HiddenSize, c.HCCount, rows, float32(c.RMSNormEps)); err != nil {
			return fmt.Errorf("gpu: %sQ8 norm/quant: %w", prefix, err)
		}
	}
	if err := p.AddGemmMmqOffAt(down.buf, 0, pf.xQ8, q8Bytes, pf.xDS, dsBytes,
		a.hcLowRank, lowBytes, width, c.HCLowRank, rows, down.dtype); err != nil {
		return fmt.Errorf("gpu: %sQ8 down: %w", prefix, err)
	}
	if err := p.AddHCScaleSiLUAt(a.hcLowRank, lowBytes, rows*c.HCLowRank, 1/float32(c.HCCount)); err != nil {
		return err
	}
	if err := p.AddHCUpReadMixQ8At(a.subIn, a.hcLowRank, up.buf, a.residual, pf.hcNormScales,
		normW, [6]uint64{subBytes, lowBytes, 0, residualBytes, streamBytes, 0},
		c.HCLowRank, c.HiddenSize, c.HCCount, rows, up.dtype); err != nil {
		return fmt.Errorf("gpu: %sQ8 up/mix: %w", prefix, err)
	}
	return nil
}

// qwen4HCMixTileMaxRows bounds one cache-resident hyper-connection block. The
// fused norm/quant and up/read-mix streams stop scaling with rows once the
// chunk residual no longer fits the shared MALL: at 2048 rows the norm/quant
// bin costs 9.8x its 512-row launch for 4x the rows. Submitting a pending
// residual update and the mix that consumes it as adjacent 512-row blocks keeps
// the residual block hot between producer and consumer. Every block stays at
// or above 128 rows, the floor of the fused Q8 kernels.
const qwen4HCMixTileMaxRows = 512

func qwen4HCMixTile(rows int64) (block int64, count int) {
	if rows <= qwen4HCMixTileMaxRows {
		return rows, 1
	}
	count = int((rows + qwen4HCMixTileMaxRows - 1) / qwen4HCMixTileMaxRows)
	return (rows + int64(count) - 1) / int64(count), count
}

// qwen4HCUpdate is a sublayer residual update waiting for the mix that consumes
// it. The offsets are byte offsets into the prefill residual, sublayer output,
// and injection buffers.
type qwen4HCUpdate struct {
	inject                         *hip.Buffer
	residualOff, subOff, injectOff uint64
	// mixDone reports that the fused reduce/combine op already applied the
	// update and submitted the consuming mix, so the next layer only adopts
	// inject as its active injection gate.
	mixDone bool
}

// usePrefillReduceCombine reports whether the routed-expert reduce, the
// hyper-connection residual update, and the next mixer's norm, Q8_1
// quantization, and injection may run as one fused pass. The route is
// prefill-only, gfx1151-only, and requires the fused Q8_0 hyper-connection
// kernels on both sides of the update; Options.DisablePrefillReduceCombine
// keeps the three separate passes for A/B measurement.
func (m *Qwen4Model) usePrefillReduceCombine(ffnPrefix, nextPrefix string, rows int64) bool {
	if m.opts.DisablePrefillReduceCombine || nextPrefix == "" || ffnPrefix == "" {
		return false
	}
	c := m.config
	if !m.usePrefillHCFusionQ8(ffnPrefix, rows) || !m.usePrefillHCFusionQ8(nextPrefix, rows) {
		return false
	}
	if m.weights[nextPrefix+"inject.weight"].dtype != tensor.Q8_0 {
		return false
	}
	hidden, streams := uint64(c.HiddenSize), uint64(c.HCCount)
	// The kernel stages the updated [streams, hidden] residual row in LDS.
	return hidden%4 == 0 && (hidden*streams)%128 == 0 &&
		hidden*streams*4 <= hip.MaxHCNormQuantStageBytes
}

// qwen4ReduceCombineTile returns the row block of the fused reduce/combine
// loop. It follows the hyper-connection block bound so the expert rows, the
// residual block, and the Q8_1 activation of one block stay resident between
// the producer and the mix that consumes them. The measurement-only
// YUUKA_QWEN4_REDUCE_COMBINE_BLOCK override selects a single whole-chunk launch
// for the A/B of section 6.3 of the Phase 7 plan.
func qwen4ReduceCombineTile(rows int64) (block int64, count int) {
	if text := os.Getenv("YUUKA_QWEN4_REDUCE_COMBINE_BLOCK"); text != "" {
		if limit, err := strconv.ParseInt(text, 10, 64); err == nil && limit > 0 {
			if rows <= limit {
				return rows, 1
			}
			count = int((rows + limit - 1) / limit)
			return (rows + int64(count) - 1) / int64(count), count
		}
	}
	return qwen4HCMixTile(rows)
}

// addQwen4ReduceCombineRows submits the fused reduce/combine pass for rows rows
// starting at row0: the weighted routed-expert sum with the gated shared
// expert, the residual update of the sublayer whose gates are in inject, and
// the next mixer's norm scales, Q8_1 digits, and injection gates.
func (m *Qwen4Model) addQwen4ReduceCombineRows(p *hip.Plan, layerPrefix, nextPrefix string,
	row0, rows int64, inject, nextInject *hip.Buffer, expertF16 bool) error {
	pf, c := &m.prefill, m.config
	width, h, u := m.width.hc, c.HiddenSize, c.ExpertUsedCount
	gateVec := m.weights[layerPrefix+"ffn_gate_inp_shexp.weight"]
	injectW := m.weights[nextPrefix+"inject.weight"]
	expertRowBytes := uint64(4)
	if expertF16 {
		expertRowBytes = 2
	}
	offsets := [13]uint64{
		uint64(row0) * uint64(width) * 4,
		uint64(row0) * uint64(u) * uint64(h) * expertRowBytes,
		uint64(row0) * uint64(u) * 4,
		uint64(row0) * uint64(h) * 4,
		0,
		uint64(row0) * uint64(h) * 4,
		uint64(row0) * uint64(c.HCCount) * 4,
		0,
		0,
		uint64(row0) * uint64(c.HCCount) * 4,
		uint64(row0) * uint64(c.HCCount) * 4,
		uint64(row0) * uint64(width),
		uint64(row0) * uint64(width/32) * 8,
	}
	// YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE=1 is the measurement-only A/B of the
	// norm operand: the norm pass re-reads the residual row instead of taking it
	// from the LDS stage.
	stageRow := os.Getenv("YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE") != "1"
	if err := p.AddMoEReduceHCCombineQ8Mode(pf.residual, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.buf, pf.subIn, inject, m.weights[nextPrefix+"norm.weight"].buf, injectW.buf,
		nextInject, pf.hcNormScales, pf.xQ8, pf.xDS, offsets, h, c.HCCount, rows, u,
		float32(c.RMSNormEps), gateVec.dtype, expertF16, stageRow); err != nil {
		return fmt.Errorf("gpu: %s fused reduce/combine: %w", layerPrefix, err)
	}
	return nil
}

// addQwen4PrefillReduceCombine submits the fused reduce/combine pass and the
// hyper-connection mix that consumes it as one row-block loop, and returns the
// next mixer's injection gates. It replaces the reduce, the deferred residual
// update, and the norm/quantize launch of the next layer.
func (m *Qwen4Model) addQwen4PrefillReduceCombine(p *hip.Plan, layerPrefix, nextPrefix string,
	rows int64, activeInject *hip.Buffer, expertF16 bool) (*hip.Buffer, error) {
	pf := &m.prefill
	nextInject := m.otherInject(activeInject)
	blockRows, blocks := qwen4ReduceCombineTile(rows)
	for i := range blocks {
		row := int64(i) * blockRows
		n := min(blockRows, rows-row)
		if n <= 0 {
			break
		}
		if err := m.addQwen4ReduceCombineRows(p, layerPrefix, nextPrefix, row, n,
			activeInject, nextInject, expertF16); err != nil {
			return nil, err
		}
		if err := m.addQwen4HCMixQ8Rows(p, &pf.qwen4Activations, nextPrefix, row, n, true); err != nil {
			return nil, err
		}
	}
	return nextInject, nil
}

// addQwen4PrefillHCMixAfterUpdate submits a pending residual update and the
// hyper-connection mix that reads the updated residual. Above the block bound
// the two operations run as adjacent 512-row blocks so the producer's residual
// block is still cache-resident for the norm, down, and up/mix that consume it;
// below the bound both keep their historical single launch.
func (m *Qwen4Model) addQwen4PrefillHCMixAfterUpdate(p *hip.Plan, prefix string, rows int64,
	update qwen4HCUpdate, normReady bool, readyInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	if rows <= qwen4HCMixTileMaxRows || normReady || update.inject == nil ||
		!m.usePrefillHCFusionQ8(prefix, rows) {
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, update.inject,
			update.residualOff, update.subOff, update.injectOff, c.HiddenSize, c.HCCount, rows); err != nil {
			return nil, err
		}
		return m.addPrefillHCMix(p, prefix, rows, normReady, readyInject, recon)
	}
	blockRows, blocks := qwen4HCMixTile(rows)
	for i := range blocks {
		row := int64(i) * blockRows
		n := min(blockRows, rows-row)
		if n <= 0 {
			break
		}
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, update.inject,
			update.residualOff+uint64(row)*uint64(m.width.hc)*4,
			update.subOff+uint64(row)*uint64(c.HiddenSize)*4,
			update.injectOff+uint64(row)*uint64(c.HCCount)*4,
			c.HiddenSize, c.HCCount, n); err != nil {
			return nil, err
		}
		if err := m.addQwen4HCMixQ8Rows(p, &pf.qwen4Activations, prefix, row, n, false); err != nil {
			return nil, err
		}
	}
	return pf.hcInject, nil
}

// reconPrefillHCNorm reports whether the sublayer norm can stay un-materialized:
// the producer writes one FP32 scale per (row,stream) and the mix consumer
// reconstructs each lane's normalized value from the residual, that scale and
// the stream norm weights. The reconstruction is bit-identical to the FP32
// norm matrix, so it is independent of the BF16-norm option and stays off when
// that option is requested. It also requires that nothing modifies the residual
// between the producer and the consumer.
func (m *Qwen4Model) reconPrefillHCNorm(prefix string, rows int64) bool {
	return !m.opts.HCNormBF16 && os.Getenv("YUUKA_QWEN4_HC_RECON") != "0" &&
		m.fusePrefillInject(prefix, rows) &&
		m.weights[prefix+"inject.weight"].dtype == tensor.BF16
}

// fusePrefillInject reports whether the sublayer injection can be accumulated
// inside the norm kernel. The fused prefill form is BF16-only: the qwen4
// checkpoint's Q8_0 injection stays on the standalone projection because the
// fused Q8_0 dot moved a greedy token in TestRealQwen4ExpGPUPrefill. Q8_0
// injection is fused for the one-row decode norm instead.
func (m *Qwen4Model) fusePrefillInject(prefix string, rows int64) bool {
	return m.usePrefillHCFusion(prefix, rows) &&
		m.weights[prefix+"inject.weight"].dtype == tensor.BF16
}

// otherInject returns the injection ping-pong buffer that is not active. The
// norm of a sublayer reads the active buffer and writes the next one, so the
// two spans can never alias.
func (m *Qwen4Model) otherInject(active *hip.Buffer) *hip.Buffer {
	if active == m.prefill.hcInject {
		return m.prefill.hcInjectAlt
	}
	return m.prefill.hcInject
}

// addPrefillHCMix projects the low-rank sublayer input and mixes the streams.
// It returns the buffer holding this sublayer's injection gates. normReady
// means the preceding residual update already wrote the norm; readyInject is
// the fused injection output of that update. recon is only valid when the
// residual is not modified between the producer and this mix.
func (m *Qwen4Model) addPrefillHCMix(p *hip.Plan, prefix string, rows int64,
	normReady bool, readyInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	if !m.usePrefillHCFusion(prefix, rows) {
		if err := m.addQwen4HCMix(p, &pf.qwen4Activations, prefix, rows, 0, true, m.fastPrefill(rows)); err != nil {
			return nil, err
		}
		return pf.hcInject, nil
	}
	width := m.width.hc
	fused := m.fusePrefillInject(prefix, rows)
	recon = recon && m.reconPrefillHCNorm(prefix, rows)

	inject := pf.hcInject
	injectReady := false
	if !normReady {
		norm := pf.hcNorm
		if fused && m.opts.HCNormBF16 {
			norm = nil
		}
		var injectW, injectOut *hip.Buffer
		if fused {
			injectW, injectOut = m.weights[prefix+"inject.weight"].buf, pf.hcInject
		}
		normW := m.weights[prefix+"norm.weight"].buf
		var err error
		if recon {
			err = p.AddHCNormScalesAt(pf.residual, normW, pf.xF16, pf.hcNormScales, injectW,
				injectOut, [9]uint64{}, c.HiddenSize, c.HCCount, rows, float32(c.RMSNormEps), false)
		} else {
			err = p.AddHCNormBF16At(pf.residual, normW, norm, pf.xF16, injectW, injectOut,
				[6]uint64{}, c.HiddenSize, c.HCCount, rows, float32(c.RMSNormEps), false)
		}
		if err != nil {
			return nil, err
		}
		injectReady = fused
	} else if fused && readyInject != nil {
		inject, injectReady = readyInject, true
	} else if fused && m.opts.HCNormBF16 {
		return nil, fmt.Errorf("gpu: %s missing fused hyper-connection injection", prefix)
	}
	downName := prefix + "down.weight"
	var downErr error
	if packed := m.packedHCDown[downName]; m.opts.PackedHCDown && packed != nil {
		// The packed input belongs only to this down projection. An unfused
		// injection or the BF16 up/mix mode keeps the row-major norm.
		if rows == 512 && injectReady && !m.opts.HCNormBF16 {
			downErr = p.AddPackedHCDownBF16FromNorm(packed, pf.xF16, pf.yF16, pf.hcLowRank)
		} else {
			downErr = p.AddPackedHCDownBF16(packed, pf.xF16, pf.yF16, pf.hcLowRank, rows)
		}
	} else {
		downErr = p.AddGemmBF16At(m.weights[downName].buf, 0, pf.xF16, pf.yF16,
			pf.hcLowRank, 0, width, c.HCLowRank, rows)
	}
	if downErr != nil {
		return nil, fmt.Errorf("gpu: prefill projection %q: %w", downName, downErr)
	}
	// Injection gates keep FP32 activations unless the norm kernel fused them.
	if !injectReady {
		if err := m.addQwen4Projections(p, pf.hcNorm, 0, width, rows, false,
			qwen4Projection{name: prefix + "inject.weight", out: pf.hcInject, width: c.HCCount}); err != nil {
			return nil, err
		}
		inject = pf.hcInject
	}
	if err := p.AddHCScaleSiLUAt(pf.hcLowRank, 0, rows*c.HCLowRank, 1/float32(c.HCCount)); err != nil {
		return nil, err
	}
	if err := p.AddCastBF16At(pf.hcLowRank, 0, pf.hcLowRankBF16, 0, rows*c.HCLowRank); err != nil {
		return nil, err
	}
	if recon {
		return inject, p.AddHCUpReadMixReconAt(m.weights[prefix+"up.weight"].buf, pf.hcLowRankBF16,
			pf.residual, pf.hcNormScales, m.weights[prefix+"norm.weight"].buf, pf.subIn,
			pf.hcGate, [8]uint64{}, c.HCLowRank, c.HiddenSize, c.HCCount, rows)
	}
	normBF16 := fused && m.opts.HCNormBF16
	norm := pf.hcNorm
	if normBF16 {
		norm = pf.xF16
	}
	return inject, p.AddHCUpReadMixAt(m.weights[prefix+"up.weight"].buf, pf.hcLowRankBF16, norm,
		pf.subIn, pf.hcGate, [5]uint64{}, c.HCLowRank, c.HiddenSize, c.HCCount, rows, normBF16)
}

// addPrefillHCWriteNorm updates the residual with the finished sublayer and
// writes the next sublayer norm. When the next injection is fused, it also
// accumulates that injection into the inactive ping-pong buffer and returns it.
// recon is only valid when nothing modifies the residual before the norm is
// consumed.
func (m *Qwen4Model) addPrefillHCWriteNorm(p *hip.Plan, prefix string, rows int64,
	activeInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	fused := m.fusePrefillInject(prefix, rows)
	recon = recon && m.reconPrefillHCNorm(prefix, rows)
	norm := pf.hcNorm
	var injectW, injectOut *hip.Buffer
	next := activeInject
	if fused {
		injectW = m.weights[prefix+"inject.weight"].buf
		injectOut = m.otherInject(activeInject)
		next = injectOut
		if m.opts.HCNormBF16 {
			norm = nil
		}
	}
	normW := m.weights[prefix+"norm.weight"].buf
	var err error
	if recon {
		err = p.AddHCWriteNormScalesAt(pf.residual, pf.subOut, activeInject, normW, pf.xF16,
			pf.hcNormScales, injectW, injectOut, [9]uint64{}, c.HiddenSize, c.HCCount, rows,
			float32(c.RMSNormEps), false)
	} else {
		err = p.AddHCWriteNormAt(pf.residual, pf.subOut, activeInject, normW, norm, pf.xF16,
			injectW, injectOut, [8]uint64{}, c.HiddenSize, c.HCCount, rows,
			float32(c.RMSNormEps), false)
	}
	return next, err
}
