//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// usePrefillHCFusion reports whether the sublayer mix may run as one fused BF16
// kernel. The fusion stages its operands in BF16, so it is a tier-2 route:
// tier 1 keeps the row-blocked projections that reproduce the 16-row
// arithmetic.
func (m *Qwen4Model) usePrefillHCFusion(prefix string, rows int64) bool {
	c := m.config
	return m.fastPrefill(rows) && m.prefillBLAS &&
		core.IsMeasuredTarget(m.DeviceArchitecture()) && c.HCCount == 4 && c.HiddenSize%64 == 0 && c.HCLowRank%64 == 0 &&
		m.weights[prefix+tensorname.DownWeight].dtype == tensor.BF16 &&
		m.weights[prefix+tensorname.UpWeight].dtype == tensor.BF16
}

// usePrefillHCFusionQ8 reports whether the Qwen4 fast prefill may run the
// hyper-connection pair: the fused norm/inject/Q8_1 kernel for the int8 down,
// and the fused up projection plus read-mix that reconstructs each stream lane
// from the residual and the per-(row,stream) scales. The route is gfx1151-only
// and applies at 128 rows or more; tier-1 plans and DisablePrefillHCQ8 keep the
// split norm, quantize, up projection, and read-mix. A mixed checkpoint's
// non-Q8_0 K-quant down/inject/up layer takes the same fused route with its
// own block width and decode kind.
func (m *Qwen4Model) usePrefillHCFusionQ8(prefix string, rows int64) bool {
	c := m.config
	if m.opts.Tuning.HC.DisableQ8 || m.device == nil || !m.fastPrefill(rows) ||
		rows < qwen4FastPrefillMinRows {
		return false
	}
	if !core.IsMeasuredTarget(m.DeviceArchitecture()) || c.HCCount != 4 {
		return false
	}
	allowed := func(dtype tensor.DType) bool {
		return dtype == tensor.Q8_0 || dtype == tensor.Q4_K ||
			dtype == tensor.Q5_K || dtype == tensor.Q6_K
	}
	down, up := m.weights[prefix+tensorname.DownWeight], m.weights[prefix+tensorname.UpWeight]
	inject := m.weights[prefix+tensorname.InjectWeight]
	if !allowed(down.dtype) || !allowed(inject.dtype) || !allowed(up.dtype) {
		return false
	}
	width := int64(c.HiddenSize) * int64(c.HCCount)
	if down.dtype == tensor.Q8_0 && inject.dtype == tensor.Q8_0 && up.dtype == tensor.Q8_0 {
		return c.HiddenSize%32 == 0 && c.HCLowRank%64 == 0 && width%128 == 0
	}
	// The K-quant outlier layer needs 256-value blocks on the normalized row,
	// the injection rows, and the low-rank up weight.
	return width%256 == 0 && c.HCLowRank%256 == 0
}

// qwen4HCMixVariant selects the hyper-connection up/read-mix epilogue. The
// production route stages the four-stream gates and residual rows for the
// vectorized P5.2 epilogue; DisablePrefillHCMixRetile keeps the pre-P5.2
// lane-shuffle form for A/B measurement.
func (m *Qwen4Model) qwen4HCMixVariant() hip.HCMixVariant {
	if m.opts.Tuning.HC.DisableMixRetile {
		return hip.HCMixLegacy
	}
	return hip.HCMixDefault
}

// usePrefillHCWriteNormQuant reports whether the residual update and the next
// mixer's norm/quant/inject may run as one fused op. It needs the fused Q8
// hyper-connection route on the consuming mixer (so the injection layout and
// width alignment are admitted), the 4-stream LDS stage to fit the 56 KiB
// budget, and the explicit A/B opt-out to be off.
func (m *Qwen4Model) usePrefillHCWriteNormQuant(prefix string, rows int64) bool {
	if m.opts.Tuning.HC.DisableCombineNorm || m.usePrefillHCFusion(prefix, rows) {
		return false
	}
	if !m.usePrefillHCFusionQ8(prefix, rows) {
		return false
	}
	c := m.config
	if c.HiddenSize <= 0 || c.HiddenSize%4 != 0 || c.HCCount != 4 {
		return false
	}
	return uint64(c.HiddenSize)*uint64(c.HCCount)*4 <= hip.MaxHCNormQuantStageBytes
}

// qwen4PrefillW8A8Available reports whether the fast gfx1151 prefill route may
// use the P3 W8A8 tiled Q8 kernels. DisablePrefillW8A8 keeps the P2.4
// row-major/direct route for A/B measurement.
func (m *Qwen4Model) qwen4PrefillW8A8Available(bc *qwen4PlanBuildContext, rows int64) bool {
	if m.opts.Tuning.Prefill.DisableW8A8 || m.device == nil || !m.fastPrefillOrTail(bc, rows) {
		return false
	}
	return core.IsMeasuredTarget(m.DeviceArchitecture())
}

// qwen4PrefillHCW8A8Eligible reports whether one HC mixer row block can use
// the tiled Q8 producer, the fused F16 scaled-SiLU down projection, and the
// F16-input up/read-mix. Every Q8 hyper-connection projection must be Q8_0,
// the row block must be at least the fused Q8 floor, and the scratch must hold
// the tiled activation span at this block's offset.
func (m *Qwen4Model) qwen4PrefillHCW8A8Eligible(bc *qwen4PlanBuildContext, prefix string, row0, rows, width, rank int64) bool {
	if !m.qwen4PrefillW8A8Available(bc, rows) || rows < 96 || row0 < 0 ||
		width <= 0 || rank <= 0 || width%128 != 0 || rank%128 != 0 {
		return false
	}
	down := m.weights[prefix+tensorname.DownWeight]
	up := m.weights[prefix+tensorname.UpWeight]
	inject := m.weights[prefix+tensorname.InjectWeight]
	if down.dtype != tensor.Q8_0 || up.dtype != tensor.Q8_0 || inject.dtype != tensor.Q8_0 {
		return false
	}
	if !m.usePrefillHCFusionQ8(prefix, rows) {
		return false
	}
	pf := &m.prefill
	if pf.xQ8 == nil || pf.xDS == nil || pf.hcLowRank == nil {
		return false
	}
	tiled, err := hip.Q8TiledLayoutBytes(rows, width)
	if err != nil {
		return false
	}
	qsOff := uint64(row0) * uint64(width)
	if qsOff > pf.xQ8.Bytes() || tiled > pf.xQ8.Bytes()-qsOff {
		return false
	}
	if uint64(row0+rows)*uint64(width/32)*8 > pf.xDS.Bytes() ||
		uint64(row0+rows)*uint64(rank)*2 > pf.hcLowRank.Bytes() {
		return false
	}
	return true
}

// addQwen4HCMixQ8 runs the prefill hyper-connection mix with the fused Q8_0
// pair. The norm/inject/Q8_1 kernel feeds the int8 down and records one scale
// per (row,stream); the fused up/read-mix rebuilds each stream lane from the
// residual, that scale, and the stream norm weights, so the FP32 normalized
// matrix and the up-projection gates are never materialized.
func (m *Qwen4Model) addQwen4HCMixQ8(bc *qwen4PlanBuildContext, p *hip.Plan, a *qwen4Activations, prefix string, rows int64,
	residualOff uint64, inject bool) error {
	if !inject {
		return fmt.Errorf("gpu: %s fused Q8 hyper-connection mix needs the injection gates", prefix)
	}
	if residualOff != 0 {
		return fmt.Errorf("gpu: %s fused Q8 hyper-connection mix needs a zero residual offset", prefix)
	}
	// The unpaired mix keeps one launch for the whole chunk. The paired updater
	// drives addQwen4HCMixQ8Rows per block.
	return m.addQwen4HCMixQ8Rows(bc, p, a, prefix, 0, rows, false)
}

// addQwen4HCMixQ8Rows is addQwen4HCMixQ8 for rows rows starting at row0. It
// exists so a pending residual update and the norm/quant that consumes it can
// be submitted as one cache-resident block. normReady reports that the fused
// reduce/combine op already produced this mixer's norm scales, Q8_1 digits, and
// injection gates, so the norm/quant launch is skipped.
func (m *Qwen4Model) addQwen4HCMixQ8Rows(bc *qwen4PlanBuildContext, p *hip.Plan, a *qwen4Activations, prefix string,
	row0, rows int64, normReady bool) error {
	return m.addQwen4HCMixQ8RowsUpdate(bc, p, a, prefix, row0, rows, normReady, nil)
}

// addQwen4HCMixQ8RowsUpdate is addQwen4HCMixQ8Rows with an optional pending
// residual update. With update non-nil and normReady false, the update and the
// following norm/quant/inject run as the fused HC_WRITE_NORM_QUANT_Q8 op when
// the route is admitted; the split write-combine and norm/quant remain the
// fallback and the A/B arm.
func (m *Qwen4Model) addQwen4HCMixQ8RowsUpdate(bc *qwen4PlanBuildContext, p *hip.Plan, a *qwen4Activations, prefix string,
	row0, rows int64, normReady bool, update *qwen4HCUpdate) error {
	pf, c := &m.prefill, m.config
	width := m.width.hc
	down := m.weights[prefix+tensorname.DownWeight]
	injectW := m.weights[prefix+tensorname.InjectWeight]
	normW := m.weights[prefix+tensorname.NormWeight].buf
	up := m.weights[prefix+tensorname.UpWeight]
	residualBytes := uint64(row0) * uint64(width) * 4
	streamBytes := uint64(row0) * uint64(c.HCCount) * 4
	q8Bytes := uint64(row0) * uint64(width)
	dsBytes := uint64(row0) * uint64(width/32) * 8
	lowBytes := uint64(row0) * uint64(c.HCLowRank) * 4
	lowF16Bytes := uint64(row0) * uint64(c.HCLowRank) * 2
	subBytes := uint64(row0) * uint64(c.HiddenSize) * 4
	tiledHC := m.qwen4PrefillHCW8A8Eligible(bc, prefix, row0, rows, width, c.HCLowRank)
	if update != nil && normReady {
		return fmt.Errorf("gpu: %s hyper-connection update cannot combine with a ready norm", prefix)
	}
	// The fused norm/quant writes the Q8_1 activation for the int8 down, the
	// per-stream scales for the up/mix, and the injection gates in one kernel,
	// so the FP32 normalized matrix is never materialized.
	if !normReady {
		updateResidual := uint64(0)
		updateSub := uint64(0)
		updateInject := uint64(0)
		if update != nil {
			updateResidual = update.residualOff + uint64(row0)*uint64(width)*4
			updateSub = update.subOff + uint64(row0)*uint64(c.HiddenSize)*4
			updateInject = update.injectOff + uint64(row0)*uint64(c.HCCount)*4
		}
		if update != nil && m.usePrefillHCWriteNormQuant(prefix, rows) {
			stageRow := !m.opts.Tuning.HC.CombineNormReRead
			var err error
			layout := hip.Q8RowMajorLayout
			if tiledHC {
				layout = hip.Q8TiledLayout
			}
			stageMode := hip.HCStageRowLDS
			if !stageRow {
				stageMode = hip.HCReReadRow
			}
			err = p.AddHCWriteNormQuantQ8(hip.HCWriteNormQuantArgs{
				Residual:    hip.BufferSlot{Buf: a.residual, Off: updateResidual},
				SubOut:      hip.BufferSlot{Buf: pf.subOut, Off: updateSub},
				Inject:      hip.BufferSlot{Buf: update.inject, Off: updateInject},
				NormWeight:  hip.BufferSlot{Buf: normW},
				InjectW:     hip.BufferSlot{Buf: injectW.buf},
				InjectOut:   hip.BufferSlot{Buf: a.hcInject, Off: streamBytes},
				Scales:      hip.BufferSlot{Buf: pf.hcNormScales, Off: streamBytes},
				QS:          hip.BufferSlot{Buf: pf.xQ8, Off: q8Bytes},
				DS:          hip.BufferSlot{Buf: pf.xDS, Off: dsBytes},
				Hidden:      c.HiddenSize,
				Streams:     c.HCCount,
				Rows:        rows,
				Eps:         float32(c.RMSNormEps),
				InjectDType: injectW.dtype,
				Layout:      layout,
				Stage:       stageMode,
			})
			if err != nil {
				return fmt.Errorf("gpu: %s fused write+norm/quant: %w", prefix, err)
			}
		} else {
			if update != nil {
				if err := p.AddHCWriteCombineAt(a.residual, pf.subOut, update.inject,
					updateResidual, updateSub, updateInject, c.HiddenSize, c.HCCount,
					rows); err != nil {
					return err
				}
			}
			normOffsets := [7]uint64{residualBytes, 0, 0, streamBytes, streamBytes, q8Bytes, dsBytes}
			var err error
			if tiledHC {
				err = p.AddHCNormQuantQ8TiledAt(a.residual, normW, injectW.buf, a.hcInject,
					pf.hcNormScales, pf.xQ8, pf.xDS, normOffsets, c.HiddenSize,
					c.HCCount, rows, float32(c.RMSNormEps), injectW.dtype)
			} else {
				err = p.AddHCNormQuantQ8TypedAt(a.residual, normW, injectW.buf, a.hcInject,
					pf.hcNormScales, pf.xQ8, pf.xDS, normOffsets, c.HiddenSize,
					c.HCCount, rows, float32(c.RMSNormEps), injectW.dtype)
			}
			if err != nil {
				return fmt.Errorf("gpu: %sQ8 norm/quant: %w", prefix, err)
			}
		}
	}
	variant := m.qwen4HCMixVariant()
	scaleSilu := 1 / float32(c.HCCount)
	if tiledHC {
		decision, err := qwen4MMQDecision(tensor.Q8_0, width, c.HCLowRank, rows, 0, 0)
		if err != nil {
			return fmt.Errorf("gpu: %sQ8 down: %w", prefix, err)
		}
		if err := p.AddGemmMmqHcSiluF16At(down.buf, 0, pf.xQ8, q8Bytes,
			a.hcLowRank, lowF16Bytes, width, c.HCLowRank, rows,
			scaleSilu, decision); err != nil {
			return fmt.Errorf("gpu: %sQ8 down: %w", prefix, err)
		}
		if err := p.AddHCUpReadMixQ8(hip.HCUpReadMixArgs{
			Out:        hip.BufferSlot{Buf: a.subIn, Off: subBytes},
			X:          hip.BufferSlot{Buf: a.hcLowRank, Off: lowF16Bytes},
			Weight:     hip.BufferSlot{Buf: up.buf},
			Residual:   hip.BufferSlot{Buf: a.residual, Off: residualBytes},
			Scales:     hip.BufferSlot{Buf: pf.hcNormScales, Off: streamBytes},
			NormWeight: hip.BufferSlot{Buf: normW},
			Rank:       c.HCLowRank, Hidden: c.HiddenSize, Streams: c.HCCount, Rows: rows,
			DType: up.dtype, Variant: variant, Input: hip.HCUpMixInputF16,
		}); err != nil {
			return fmt.Errorf("gpu: %sQ8 up/mix: %w", prefix, err)
		}
		return nil
	}
	decision, err := qwen4MMQDecision(down.dtype, width, c.HCLowRank, rows,
		uint32(m.opts.Tuning.Prefill.MMQDirectTileJ), uint32(m.opts.Tuning.Prefill.MMQDirectSwizzle))
	if err != nil {
		return fmt.Errorf("gpu: %sQ8 down: %w", prefix, err)
	}
	if err := p.AddGemmMmqDecisionAt(down.buf, 0, pf.xQ8, q8Bytes, pf.xDS, dsBytes,
		a.hcLowRank, lowBytes, width, c.HCLowRank, rows, down.dtype, decision); err != nil {
		return fmt.Errorf("gpu: %sQ8 down: %w", prefix, err)
	}
	if variant == hip.HCMixLegacy {
		if err := p.AddHCScaleSiLUAt(a.hcLowRank, lowBytes, rows*c.HCLowRank, scaleSilu); err != nil {
			return err
		}
		if err := p.AddHCUpReadMixQ8(hip.HCUpReadMixArgs{
			Out:        hip.BufferSlot{Buf: a.subIn, Off: subBytes},
			X:          hip.BufferSlot{Buf: a.hcLowRank, Off: lowBytes},
			Weight:     hip.BufferSlot{Buf: up.buf},
			Residual:   hip.BufferSlot{Buf: a.residual, Off: residualBytes},
			Scales:     hip.BufferSlot{Buf: pf.hcNormScales, Off: streamBytes},
			NormWeight: hip.BufferSlot{Buf: normW},
			Rank:       c.HCLowRank, Hidden: c.HiddenSize, Streams: c.HCCount, Rows: rows,
			DType: up.dtype, Variant: variant, Input: hip.HCUpMixInputFP32,
		}); err != nil {
			return fmt.Errorf("gpu: %sQ8 up/mix: %w", prefix, err)
		}
		return nil
	}
	if err := p.AddHCUpReadMixQ8(hip.HCUpReadMixArgs{
		Out:        hip.BufferSlot{Buf: a.subIn, Off: subBytes},
		X:          hip.BufferSlot{Buf: a.hcLowRank, Off: lowBytes},
		Weight:     hip.BufferSlot{Buf: up.buf},
		Residual:   hip.BufferSlot{Buf: a.residual, Off: residualBytes},
		Scales:     hip.BufferSlot{Buf: pf.hcNormScales, Off: streamBytes},
		NormWeight: hip.BufferSlot{Buf: normW},
		Rank:       c.HCLowRank, Hidden: c.HiddenSize, Streams: c.HCCount, Rows: rows,
		DType: up.dtype, Variant: variant,
		Input: hip.HCUpMixInputFP32ScaledSilu, Scale: scaleSilu,
	}); err != nil {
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
	return qwen4HCMixTileRows(rows, qwen4HCMixTileMaxRows)
}

// qwen4HCMixTileRows splits rows into at most `limit`-row blocks, balancing the
// block size so the last block is not a small remainder.
func qwen4HCMixTileRows(rows, limit int64) (block int64, count int) {
	if rows <= limit {
		return rows, 1
	}
	count = int((rows + limit - 1) / limit)
	return (rows + int64(count) - 1) / int64(count), count
}

// qwen4MixTile returns the mix row block for this model, honouring the
// measurement-only override.
func (m *Qwen4Model) qwen4MixTile(rows int64) (block int64, count int) {
	if limit := int64(m.opts.Tuning.HC.MixTileRows); limit > 0 {
		return qwen4HCMixTileRows(rows, limit)
	}
	return qwen4HCMixTile(rows)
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
// prefill-only, gfx1151-only, and requires the fused hyper-connection kernels on
// both sides of the update; the next mixer's injection weights may be Q8_0 or
// a K-quant. Qwen4ExpOptions.Tuning.HC.DisableReduceCombine keeps the three separate passes
// for A/B measurement.
func (m *Qwen4Model) usePrefillReduceCombine(ffnPrefix, nextPrefix string, rows int64) bool {
	if m.opts.Tuning.HC.DisableReduceCombine || nextPrefix == "" || ffnPrefix == "" {
		return false
	}
	c := m.config
	if !m.usePrefillHCFusionQ8(ffnPrefix, rows) || !m.usePrefillHCFusionQ8(nextPrefix, rows) {
		return false
	}
	switch m.weights[nextPrefix+tensorname.InjectWeight].dtype {
	case tensor.Q8_0, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K:
	default:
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
// the producer and the mix that consumes them. The parsed-once override
// (YUUKA_QWEN4_REDUCE_COMBINE_BLOCK in m.runtimeEnv) caps block rows for A/B
// measurement; invalid values fail OpenQwen4 rather than being ignored.
func (m *Qwen4Model) qwen4ReduceCombineTile(rows int64) (block int64, count int) {
	if limit := int64(m.opts.Tuning.HC.ReduceBlock); limit > 0 {
		if rows <= limit {
			return rows, 1
		}
		count = int((rows + limit - 1) / limit)
		return (rows + int64(count) - 1) / int64(count), count
	}
	return m.qwen4MixTile(rows)
}

// addQwen4ReduceCombineRows submits the fused reduce/combine pass for rows rows
// starting at row0: the weighted routed-expert sum with the gated shared
// expert, the residual update of the sublayer whose gates are in inject, and
// the next mixer's norm scales, Q8_1 digits, and injection gates.
func (m *Qwen4Model) addQwen4ReduceCombineRows(bc *qwen4PlanBuildContext, p *hip.Plan, layerPrefix, nextPrefix string,
	row0, rows int64, inject, nextInject *hip.Buffer, expertF16 bool) error {
	pf, c := &m.prefill, m.config
	width, h, u := m.width.hc, c.HiddenSize, c.ExpertUsedCount
	gateVec := m.weights[layerPrefix+tensorname.FFNGateInpSHEXP]
	injectW := m.weights[nextPrefix+tensorname.InjectWeight]
	expertRowBytes := uint64(4)
	if expertF16 {
		expertRowBytes = 2
	}
	// YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE=1 is the measurement-only A/B of the
	// norm operand: the norm pass re-reads the residual row instead of taking it
	// from the LDS stage.
	stageRow := !m.opts.Tuning.HC.ReduceRestage
	tiledHC := m.qwen4PrefillHCW8A8Eligible(bc, nextPrefix, row0, rows, width, c.HCLowRank)
	layout := hip.Q8RowMajorLayout
	if tiledHC {
		layout = hip.Q8TiledLayout
	}
	stageMode := hip.HCStageRowLDS
	if !stageRow {
		stageMode = hip.HCReReadRow
	}
	expertFormat := hip.MoEExpertRowF32
	if expertF16 {
		expertFormat = hip.MoEExpertRowF16
	}
	err := p.AddMoEReduceHCCombineQ8(hip.MoEReduceHCCombineArgs{
		Residual:   hip.BufferSlot{Buf: pf.residual, Off: uint64(row0) * uint64(width) * 4},
		ExpertOut:  hip.BufferSlot{Buf: pf.moeOut, Off: uint64(row0) * uint64(u) * uint64(h) * expertRowBytes},
		Weights:    hip.BufferSlot{Buf: pf.moeWeights, Off: uint64(row0) * uint64(u) * 4},
		SharedOut:  hip.BufferSlot{Buf: pf.sharedOut, Off: uint64(row0) * uint64(h) * 4},
		SharedGate: hip.BufferSlot{Buf: gateVec.buf},
		SharedNorm: hip.BufferSlot{Buf: pf.subIn, Off: uint64(row0) * uint64(h) * 4},
		Inject:     hip.BufferSlot{Buf: inject, Off: uint64(row0) * uint64(c.HCCount) * 4},
		NormWeight: hip.BufferSlot{Buf: m.weights[nextPrefix+tensorname.NormWeight].buf},
		InjectW:    hip.BufferSlot{Buf: injectW.buf},
		InjectOut:  hip.BufferSlot{Buf: nextInject, Off: uint64(row0) * uint64(c.HCCount) * 4},
		Scales:     hip.BufferSlot{Buf: pf.hcNormScales, Off: uint64(row0) * uint64(c.HCCount) * 4},
		QS:         hip.BufferSlot{Buf: pf.xQ8, Off: uint64(row0) * uint64(width)},
		DS:         hip.BufferSlot{Buf: pf.xDS, Off: uint64(row0) * uint64(width/32) * 8},
		Hidden:     h, Streams: c.HCCount, Rows: rows, Used: u,
		Eps:             float32(c.RMSNormEps),
		SharedGateDType: gateVec.dtype, InjectDType: injectW.dtype,
		ExpertFormat: expertFormat, Layout: layout, Stage: stageMode,
	})
	if err != nil {
		return fmt.Errorf("gpu: %s fused reduce/combine: %w", layerPrefix, err)
	}
	return nil
}

// addQwen4PrefillReduceCombine submits the fused reduce/combine pass and the
// hyper-connection mix that consumes it as one row-block loop, and returns the
// next mixer's injection gates. It replaces the reduce, the deferred residual
// update, and the norm/quantize launch of the next layer.
func (m *Qwen4Model) addQwen4PrefillReduceCombine(bc *qwen4PlanBuildContext, p *hip.Plan, layerPrefix, nextPrefix string,
	rows int64, activeInject *hip.Buffer, expertF16 bool) (*hip.Buffer, error) {
	pf := &m.prefill
	nextInject := m.otherInject(activeInject)
	blockRows, blocks := m.qwen4ReduceCombineTile(rows)
	for i := range blocks {
		row := int64(i) * blockRows
		n := min(blockRows, rows-row)
		if n <= 0 {
			break
		}
		if err := m.addQwen4ReduceCombineRows(bc, p, layerPrefix, nextPrefix, row, n,
			activeInject, nextInject, expertF16); err != nil {
			return nil, err
		}
		if err := m.addQwen4HCMixQ8Rows(bc, p, &pf.qwen4Activations, nextPrefix, row, n, true); err != nil {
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
func (m *Qwen4Model) addQwen4PrefillHCMixAfterUpdate(bc *qwen4PlanBuildContext, p *hip.Plan, prefix string, rows int64,
	update qwen4HCUpdate, normReady bool, readyInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	if rows <= qwen4HCMixTileMaxRows || normReady || update.inject == nil ||
		!m.usePrefillHCFusionQ8(prefix, rows) {
		if !normReady && update.inject != nil && m.usePrefillHCFusionQ8(prefix, rows) &&
			!m.usePrefillHCFusion(prefix, rows) {
			if err := m.addQwen4HCMixQ8RowsUpdate(bc, p, &pf.qwen4Activations, prefix, 0, rows,
				false, &update); err != nil {
				return nil, err
			}
			return pf.hcInject, nil
		}
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, update.inject,
			update.residualOff, update.subOff, update.injectOff, c.HiddenSize, c.HCCount, rows); err != nil {
			return nil, err
		}
		return m.addPrefillHCMix(bc, p, prefix, rows, normReady, readyInject, recon)
	}
	blockRows, blocks := m.qwen4MixTile(rows)
	for i := range blocks {
		row := int64(i) * blockRows
		n := min(blockRows, rows-row)
		if n <= 0 {
			break
		}
		if err := m.addQwen4HCMixQ8RowsUpdate(bc, p, &pf.qwen4Activations, prefix, row, n, false,
			&update); err != nil {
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
	return !m.opts.Tuning.HC.NormBF16 && !m.opts.Tuning.HC.DisableRecon &&
		m.fusePrefillInject(prefix, rows) &&
		m.weights[prefix+tensorname.InjectWeight].dtype == tensor.BF16
}

// fusePrefillInject reports whether the sublayer injection can be accumulated
// inside the norm kernel. The fused prefill form is BF16-only: the qwen4
// checkpoint's Q8_0 injection stays on the standalone projection because the
// fused Q8_0 dot moved a greedy token in TestRealQwen4ExpGPUPrefill. Q8_0
// injection is fused for the one-row decode norm instead.
func (m *Qwen4Model) fusePrefillInject(prefix string, rows int64) bool {
	return m.usePrefillHCFusion(prefix, rows) &&
		m.weights[prefix+tensorname.InjectWeight].dtype == tensor.BF16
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
func (m *Qwen4Model) addPrefillHCMix(bc *qwen4PlanBuildContext, p *hip.Plan, prefix string, rows int64,
	normReady bool, readyInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	if !m.usePrefillHCFusion(prefix, rows) {
		fuseInject := m.fastPrefillOrTail(bc, rows) || m.verifyStreamingRows(bc, rows)
		if err := m.addQwen4HCMix(bc, p, &pf.qwen4Activations, prefix, rows, 0, true, fuseInject); err != nil {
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
		if fused && m.opts.Tuning.HC.NormBF16 {
			norm = nil
		}
		var injectW, injectOut *hip.Buffer
		if fused {
			injectW, injectOut = m.weights[prefix+tensorname.InjectWeight].buf, pf.hcInject
		}
		normW := m.weights[prefix+tensorname.NormWeight].buf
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
	} else if fused && m.opts.Tuning.HC.NormBF16 {
		return nil, fmt.Errorf("gpu: %s missing fused hyper-connection injection", prefix)
	}
	downName := prefix + tensorname.DownWeight
	var downErr error
	if packed := m.packedHCDown[downName]; m.opts.PackedHCDown && packed != nil {
		cap, ok := route.PackedHCDownSupported(c.HiddenSize, c.HCCount, c.HCLowRank)
		if !ok {
			return nil, fmt.Errorf("gpu: packed HC down capability unavailable for hidden=%d streams=%d low_rank=%d",
				c.HiddenSize, c.HCCount, c.HCLowRank)
		}
		// The packed input belongs only to this down projection. An unfused
		// injection or the BF16 up/mix mode keeps the row-major norm.
		if rows == cap.PackedInputRows && injectReady && !m.opts.Tuning.HC.NormBF16 {
			downErr = p.AddPackedHCDownBF16FromNorm(packed, pf.xF16, pf.yF16, pf.hcLowRank,
				width, c.HCLowRank, rows)
		} else {
			downErr = p.AddPackedHCDownBF16(packed, pf.xF16, pf.yF16, pf.hcLowRank,
				width, c.HCLowRank, rows)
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
		if err := m.addQwen4Projections(bc, p, pf.hcNorm, 0, width, rows, false,
			qwen4Projection{name: prefix + tensorname.InjectWeight, out: pf.hcInject, width: c.HCCount}); err != nil {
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
		return inject, p.AddHCUpReadMixReconAt(m.weights[prefix+tensorname.UpWeight].buf, pf.hcLowRankBF16,
			pf.residual, pf.hcNormScales, m.weights[prefix+tensorname.NormWeight].buf, pf.subIn,
			pf.hcGate, [8]uint64{}, c.HCLowRank, c.HiddenSize, c.HCCount, rows)
	}
	normBF16 := fused && m.opts.Tuning.HC.NormBF16
	norm := pf.hcNorm
	if normBF16 {
		norm = pf.xF16
	}
	return inject, p.AddHCUpReadMixAt(m.weights[prefix+tensorname.UpWeight].buf, pf.hcLowRankBF16, norm,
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
		injectW = m.weights[prefix+tensorname.InjectWeight].buf
		injectOut = m.otherInject(activeInject)
		next = injectOut
		if m.opts.Tuning.HC.NormBF16 {
			norm = nil
		}
	}
	normW := m.weights[prefix+tensorname.NormWeight].buf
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
