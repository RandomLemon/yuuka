//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	hiproute "github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

type qwen4SharedExpertPlan struct {
	subInQ8Ready bool
	parallel     bool
	begin, end   int
}

// addQwen4PrefillSharedExpert submits the shared-expert gate/up pair and its
// down projection. It returns whether the gate/up pair quantized subIn into the
// default xQ8 staging the routed experts reuse, and skips the layer when the
// diagnostic MoE dump owns this layer.
func (m *Qwen4Model) addQwen4PrefillSharedExpert(bc *qwen4PlanBuildContext, p *hip.Plan, prefix string, rows int64, dumpThis bool) (bool, error) {
	plan, err := m.addQwen4PrefillSharedExpertPlan(bc, p, prefix, rows, dumpThis, false)
	return plan.subInQ8Ready, err
}

// addQwen4PrefillSharedExpertPlan is addQwen4PrefillSharedExpert with an
// optional side-stream range over the Q8_0 pair's gate/up and down operations.
// The subIn quantization stays on the main stream so routed-expert plans can
// reuse the staging without a cross-stream write hazard, and the range covers
// only the shared gate/up and down operations between begin and end.
func (m *Qwen4Model) addQwen4PrefillSharedExpertPlan(bc *qwen4PlanBuildContext, p *hip.Plan, prefix string, rows int64,
	dumpThis, overlap bool) (qwen4SharedExpertPlan, error) {
	var result qwen4SharedExpertPlan
	if dumpThis {
		return result, nil
	}
	pf, c, h := &m.prefill, m.config, m.config.HiddenSize
	var err error
	subInQ8Ready := false
	shared := c.SharedFFNSize
	shGate := m.prefillWeight(prefix + tensorname.FFNGateSHEXP)
	shUp := m.prefillWeight(prefix + tensorname.FFNUpSHEXP)
	shDown := m.prefillWeight(prefix + tensorname.FFNDownSHEXP)
	sharedQ8Pair := m.qwen4PrefillSharedQ8PairEligible(bc, rows, h, shared, shGate.DType, shUp.DType, shDown.DType)
	if overlap && !sharedQ8Pair {
		return result, fmt.Errorf("gpu: %s shared expert overlap requires the Q8_0 shared pair", prefix)
	}
	sharedF16Out := !sharedQ8Pair && m.qwen4PrefillSharedF16Eligible(bc, rows, h, shared, shDown.DType)
	sharedF16Ready := false
	if sharedQ8Pair {
		if err = p.AddQuantizeQ8_1At(pf.subIn, 0, pf.xQ8, pf.xDS, h, rows); err != nil {
			return result, err
		}
		subInQ8Ready = true
		if overlap {
			result.begin = p.OpCount()
		}
		err = p.AddGemmSwigluQ8TiledAt(shGate.Buf, 0, shUp.Buf, 0,
			pf.xQ8, 0, pf.xDS, 0, pf.sharedQ8, 0, h, shared, rows, shGate.DType)
	} else if m.fastPrefillOrTail(bc, rows) && !m.opts.NoPairFusion && shGate.DType == shUp.DType &&
		m.selectQwen4PrefillPath(bc, shGate.DType, rows, h, shared) == hiproute.PrefillWMMA {
		if sharedF16Out {
			err = p.AddGemmSwigluF16At(shGate.Buf, 0, shUp.Buf, 0, pf.subIn, 0, pf.xF16, 0, h, shared, rows, shGate.DType)
			sharedF16Ready = true
		} else {
			err = p.AddGemmSwigluAt(shGate.Buf, 0, shUp.Buf, 0, pf.subIn, 0, pf.sharedGate, 0, h, shared, rows, shGate.DType)
		}
	} else if m.verifyStreamingRows(bc, rows) && !m.opts.NoPairFusion &&
		shGate.DType == shUp.DType &&
		hiproute.SelectVerifyStreamingPath(shGate.DType, rows, h, shared) {
		err = p.AddGemvPairRowsAt(shGate.Buf, 0, shUp.Buf, 0, pf.subIn, 0,
			pf.sharedGate, 0, nil, 0, h, shared, shared, rows,
			shGate.DType, shUp.DType, hip.PairSwiglu)
	} else {
		subInQ8Ready = m.qwen4SharedQuantizesSubIn(bc, rows, h, shared, shGate.DType, shUp.DType)
		if err = m.addQwen4Projections(bc, p, pf.subIn, 0, h, rows, false,
			qwen4Projection{name: prefix + tensorname.FFNGateSHEXP, out: pf.sharedGate, width: shared},
			qwen4Projection{name: prefix + tensorname.FFNUpSHEXP, out: pf.sharedUp, width: shared}); err != nil {
			return result, err
		}
		if sharedF16Out {
			err = p.AddSiluMulF16At(pf.sharedGate, 0, pf.sharedUp, 0, pf.xF16, 0, rows*shared)
			sharedF16Ready = true
		} else {
			err = p.AddSiluMul(pf.sharedGate, pf.sharedUp, pf.sharedGate, rows*shared)
		}
	}
	if err != nil {
		return result, err
	}
	switch {
	case sharedQ8Pair:
		// The shared down output is FP32 write-bound at 2048 rows; the direct
		// Q8_0 tile measured faster than the W8A8 blocked kernel there, so the
		// P2.4 fused pair keeps the legacy tiled consumer.
		decision, derr := qwen4MMQDecision(shDown.DType, shared, h, rows, 0, 0)
		if derr != nil {
			return result, derr
		}
		err = p.AddGemmMmqTiledLegacyAt(shDown.Buf, 0, pf.sharedQ8, 0, pf.sharedOut, 0,
			shared, h, rows, shDown.DType, decision)
	case sharedF16Ready:
		tile, threads := m.qwen4ResolvedDenseTileThreads(h)
		err = p.AddGemmF16ActRasterAt(shDown.Buf, 0, pf.xF16, 0, pf.sharedOut, 0,
			shared, h, rows, shDown.DType, tile, threads,
			m.qwen4DenseVariant(), m.opts.Tuning.Prefill.DisableDenseLargeRaster)
	default:
		err = m.addQwen4ProjectionsQ8(bc, p, pf.sharedGate, 0, shared, rows, pf.sharedQ8, pf.sharedDS, false,
			qwen4Projection{name: prefix + tensorname.FFNDownSHEXP, out: pf.sharedOut, width: h})
	}
	if err != nil {
		return result, err
	}
	result.subInQ8Ready = subInQ8Ready
	if overlap {
		result.parallel = true
		result.end = p.OpCount()
	}
	return result, nil
}

func (m *Qwen4Model) addQwen4PrefillFFN(bc *qwen4PlanBuildContext, p *hip.Plan, layer int, prefix string, rows int64,
	row uint64, nextNorm, nextAttn string, activeInject *hip.Buffer, mode prefillOutput,
	deferUpdate bool) (*hip.Buffer, *qwen4HCUpdate, error) {
	pf, c := &m.prefill, m.config
	off, inj := row*uint64(m.width.hc)*4, row*uint64(c.HCCount)*4
	// The mixer writes its output for the whole row block; a single-row FFN
	// consumes the row it owns instead of the first one.
	mixer := row * uint64(c.HiddenSize) * 4
	a := pf.qwen4Activations
	ffnPrefix := prefix + tensorname.HCFFNPrefix
	if m.usePrefillHCFusion(ffnPrefix, rows) {
		next, err := m.addPrefillHCWriteNorm(p, ffnPrefix, rows, activeInject, true)
		if err != nil {
			return nil, nil, err
		}
		if activeInject, err = m.addPrefillHCMix(bc, p, ffnPrefix, rows, true, next, true); err != nil {
			return nil, nil, err
		}
	} else if rows == 1 {
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, activeInject, off, mixer, inj,
			c.HiddenSize, c.HCCount, rows); err != nil {
			return nil, nil, err
		}
		a.hcInject = m.act.hcInject
		a.subIn = m.act.subIn
		if err := m.addQwen4HCMix(bc, p, &a, ffnPrefix, rows, off, true, m.fastPrefillOrTail(bc, rows)); err != nil {
			return nil, nil, err
		}
		activeInject = m.act.hcInject
	} else {
		var err error
		update := qwen4HCUpdate{inject: activeInject, residualOff: off, subOff: mixer, injectOff: inj}
		if activeInject, err = m.addQwen4PrefillHCMixAfterUpdate(bc, p, ffnPrefix, rows, update,
			false, nil, m.fastPrefillOrTail(bc, rows)); err != nil {
			return nil, nil, err
		}
	}
	// The fused route consumes the expert rows in the same pass that updates
	// the residual, so the reduce is not submitted on its own.
	fused := nextNorm == "" && !bc.Diag.isDumpLayer(layer) && rows > 1 &&
		m.usePrefillReduceCombine(ffnPrefix, nextAttn, rows)
	var side qwen4MoESideSpan
	expertF16, err := m.addQwen4PrefillMoE(bc, p, &a, layer, prefix, rows, mode, fused, &side)
	if err != nil {
		return nil, nil, fmt.Errorf("gpu: %sMoE: %w", prefix, err)
	}
	if bc.Diag.isDumpLayer(layer) {
		return activeInject, nil, nil
	}
	if nextNorm != "" {
		next, err := m.addPrefillHCWriteNorm(p, nextNorm, rows, activeInject, false)
		return next, nil, err
	}
	if fused {
		// The reduce, the residual update, the next mixer's norm/quantize, and
		// the mix that consumes them run as one block loop, so the next layer
		// only adopts the new injection gates. The first reduce operation is the
		// join point for the shared-expert side range.
		join := p.OpCount()
		next, err := m.addQwen4PrefillReduceCombine(bc, p, prefix, nextAttn, rows, activeInject, expertF16)
		if err == nil && side.active {
			err = p.AddParallel(side.begin, side.end, join)
		}
		if err != nil {
			return nil, nil, err
		}
		return next, &qwen4HCUpdate{inject: next, residualOff: off, mixDone: true}, nil
	}
	// The caller consumes the MoE residual update together with the next
	// layer's attention mix so both touch one cache-resident block.
	if deferUpdate && rows > qwen4HCMixTileMaxRows && m.usePrefillHCFusionQ8(ffnPrefix, rows) {
		return activeInject, &qwen4HCUpdate{inject: activeInject, residualOff: off}, nil
	}
	return activeInject, nil, p.AddHCWriteCombineAt(pf.residual, pf.subOut, activeInject, off, 0, 0,
		c.HiddenSize, c.HCCount, rows)
}

// qwen4MoEVerifySelectedMaxRows bounds the row count where the small-batch
// speculative verify takes the selected-expert kernels instead of the grouped
// work-tile route. The selected route reads rows*used expert slices, so it is
// only measured up to the verify row block.
const qwen4MoEVerifySelectedMaxRows = 8

// verifyMoESelected reports whether an all-logits verify block uses the
// selected-expert multi-row routers and expert kernels. The selected route is
// the production default on the fast route for two-to-eight-row verify blocks
// because it removes the empty-expert work-tile grid; MoEVerifySelected forces
// it on the tier-1 route and DisableMoEVerifySelected restores the grouped
// route for A/B measurement.
func (m *Qwen4Model) verifyMoESelected(bc *qwen4PlanBuildContext, rows int64) bool {
	if rows < 2 || rows > qwen4MoEVerifySelectedMaxRows || m.opts.Tuning.MoE.DisableVerifySelected {
		return false
	}
	return m.opts.Tuning.MoE.VerifySelected ||
		(m.opts.PrefillFastNumerics && bc.Mode == prefillAllLogits)
}

// qwen4SharedQuantizesSubIn reports whether the shared expert gate/up pair
// quantizes subIn into the default xQ8 scratch. The routed experts can then
// reuse that staging instead of running a second quantization pass.
func (m *Qwen4Model) qwen4SharedQuantizesSubIn(bc *qwen4PlanBuildContext, rows, hidden, shared int64, gate, up tensor.DType) bool {
	return m.selectQwen4PrefillPath(bc, gate, rows, hidden, shared) == hiproute.PrefillMMQ ||
		m.selectQwen4PrefillPath(bc, up, rows, hidden, shared) == hiproute.PrefillMMQ
}

// qwen4PrefillSharedQ8PairEligible reports whether the shared-expert Q8_0
// gate/up pair takes the fused MMQ tile writing the tiled Q8 layout consumed
// directly by the shared down projection. It needs the gfx1151 fast route, the
// three Q8_0 MMQ projections, and enough scratch for the tiled activation span;
// DisablePrefillSharedExpertFusion and NoPairFusion keep the split route.
func (m *Qwen4Model) qwen4PrefillSharedQ8PairEligible(bc *qwen4PlanBuildContext, rows, hidden, shared int64,
	gate, up, down tensor.DType) bool {
	if m.opts.Tuning.MoE.DisableSharedExpertFusion || m.opts.NoPairFusion || m.Device == nil ||
		!m.fastPrefillOrTail(bc, rows) || rows < 64 || hidden <= 0 || shared <= 0 ||
		hidden%128 != 0 || shared%128 != 0 {
		return false
	}
	if gate != tensor.Q8_0 || up != tensor.Q8_0 || down != tensor.Q8_0 {
		return false
	}
	if !core.IsMeasuredTarget(m.DeviceArchitecture()) {
		return false
	}
	pf := &m.prefill
	if pf.xQ8 == nil || pf.xDS == nil || pf.sharedQ8 == nil ||
		uint64(rows*hidden) > pf.xQ8.Bytes() ||
		uint64(rows*(hidden/32))*8 > pf.xDS.Bytes() {
		return false
	}
	tiled, err := hip.Q8TiledLayoutBytes(rows, shared)
	if err != nil || tiled > pf.sharedQ8.Bytes() {
		return false
	}
	return m.selectQwen4PrefillPath(bc, gate, rows, hidden, shared) == hiproute.PrefillMMQ &&
		m.selectQwen4PrefillPath(bc, up, rows, hidden, shared) == hiproute.PrefillMMQ &&
		m.selectQwen4PrefillPath(bc, down, rows, shared, hidden) == hiproute.PrefillMMQ
}

// qwen4PrefillSharedOverlapEligible reports whether the shared Q8_0 expert may
// run on the model side stream alongside the routed experts of the same layer.
// The range writes only sharedQ8/sharedDS/sharedOut and reads the hoisted xQ8
// staging, so the routed F16 cast or int8-reusing kernels touch disjoint
// buffers. The route is gfx1151-only and needs an open side stream.
func (m *Qwen4Model) qwen4PrefillSharedOverlapEligible(bc *qwen4PlanBuildContext, rows, hidden, shared int64,
	gate, up, down tensor.DType) bool {
	if m.opts.Tuning.MoE.DisableSharedExpertOverlap || m.sideStream == nil || m.Device == nil ||
		!m.fastPrefill(rows) || rows < qwen4FastPrefillMinRows {
		return false
	}
	return m.qwen4PrefillSharedQ8PairEligible(bc, rows, hidden, shared, gate, up, down)
}

// qwen4MoESideSpan carries one layer's shared-expert side range to a fused
// reduce/combine consumer that is appended after the routed experts.
type qwen4MoESideSpan struct {
	active     bool
	begin, end int
}

// qwen4PrefillSharedF16Eligible reports whether the shared-expert down
// projection takes the wide F16 route, so the SwiGLU producer can write the
// down projection's F16 activation directly instead of the FP32 intermediate
// plus a separate CAST_F16 pass.
func (m *Qwen4Model) qwen4PrefillSharedF16Eligible(bc *qwen4PlanBuildContext, rows, hidden, shared int64, down tensor.DType) bool {
	if m.opts.Tuning.MoE.DisableSharedExpertFusion || m.Device == nil || !m.fastPrefill(rows) ||
		hidden <= 0 || shared <= 0 || m.prefill.xF16 == nil {
		return false
	}
	if uint64(rows*shared)*2 > m.prefill.xF16.Bytes() {
		return false
	}
	return m.selectQwen4PrefillPath(bc, down, rows, shared, hidden) == hiproute.PrefillF16
}

// qwen4MoEF16Available reports whether this model may use the F16 routed-expert
// prefill route at all: the route is gfx1151-only and has an explicit opt-out.
func (m *Qwen4Model) qwen4MoEF16Available() bool {
	return !m.opts.Tuning.MoE.DisablePrefillF16 && core.IsMeasuredTarget(m.DeviceArchitecture())
}

// qwen4MoEF16Eligible reports whether one layer's routed experts take the F16
// WMMA route. Both the gate/up and down matrices must be dtypes the route
// decodes, because the gate/up kernel writes the F16 SwiGLU tile the down
// kernel consumes; a layer with an IQ codebook on either side keeps the int8
// route end to end.
func (m *Qwen4Model) qwen4MoEF16Eligible(gate, down tensor.DType, rows, used, experts, hidden, ffn int64) bool {
	if !m.qwen4MoEF16Available() || rows < hiproute.MoEF16MinRows ||
		used <= 0 || used > experts || hidden <= 0 || ffn <= 0 {
		return false
	}
	return hiproute.MoEF16AutoEligible(gate, down, rows) &&
		hidden%hiproute.MoEF16MinK() == 0 && ffn%hiproute.MoEF16MinK() == 0
}

// selectQwen4MoEPaths returns the routed-expert gate/up and down paths for one
// chunk. The benchmark-only route override is explicit: an unsupported dtype
// or shape is an error, not a fallback. When Auto is selected the measured
// dispatch keeps ForceMoEQ8/ForceMoEF32Grouped available, and the qwen4
// planner passes its measured qwen4 assignment tile explicitly into path
// selection rather than overriding a backend-returned tile afterwards.
func (m *Qwen4Model) selectQwen4MoEPaths(gate, down tensor.DType, rows, used, experts, hidden, ffn int64) (hiproute.MoEPrefillPath, int64, hiproute.MoEPrefillPath, int64, error) {
	var gatePath, downPath hiproute.MoEPrefillPath
	var gateTile, downTile int64
	qwenTile := qwen4MoEPrefillTile(rows)
	if route := m.opts.Tuning.MoE.ExpertRoute; route != hiproute.MoEPrefillRouteAuto {
		var err error
		gatePath, gateTile, err = hiproute.SelectMoEPrefillPathForcedTile(route, gate, rows, used, experts, hidden, ffn, qwenTile)
		if err != nil {
			return 0, 0, 0, 0, fmt.Errorf("gate expert route: %w", err)
		}
		downPath, downTile, err = hiproute.SelectMoEPrefillPathForcedTile(route, down, rows, used, experts, ffn, hidden, qwenTile)
		if err != nil {
			return 0, 0, 0, 0, fmt.Errorf("down expert route: %w", err)
		}
	} else if m.qwen4MoEF16Eligible(gate, down, rows, used, experts, hidden, ffn) {
		gatePath, gateTile = hiproute.MoEPrefillF16, hiproute.MoEF16Tile
		downPath, downTile = hiproute.MoEPrefillF16, hiproute.MoEF16Tile
	} else {
		gatePath, gateTile = hiproute.SelectMoEPrefillPathTile(gate, rows, used, experts, hidden, ffn, m.opts.ForceMoEQ8, qwenTile)
		downPath, downTile = hiproute.SelectMoEPrefillPathTile(down, rows, used, experts, ffn, hidden, m.opts.ForceMoEQ8, qwenTile)
	}
	return gatePath, gateTile, downPath, downTile, nil
}

// qwen4PrefillMoEOutF16 reports whether routed-expert down rows take the F16
// output form consumed by the vectorized half-read fused reduce. The F16 form
// is the gfx1151 fast-route default when the caller fuses the reduce;
// DisablePrefillMoEOutF16 keeps FP32 rows for A/B measurement.
func (m *Qwen4Model) qwen4PrefillMoEOutF16(fusedCombine bool) bool {
	return fusedCombine && !m.opts.Tuning.MoE.DisableMoEOutF16
}

// addQwen4PrefillMoE submits one layer's routed and shared experts. fusedCombine
// reports that the caller fuses the weighted reduce into the hyper-connection
// combine, so this function leaves the expert rows in pf.moeOut and returns
// whether they were written as F16; when pending is non-nil and the shared
// expert runs as a side range, the fused caller receives the range to register
// at its reduce/combine join.
func (m *Qwen4Model) addQwen4PrefillMoE(bc *qwen4PlanBuildContext, p *hip.Plan, a *qwen4Activations, layer int, prefix string, rows int64, mode prefillOutput, fusedCombine bool, pending *qwen4MoESideSpan) (bool, error) {
	pf, c := &m.prefill, m.config
	verifySelected := mode == prefillAllLogits && m.verifyMoESelected(bc, rows)
	// The fused route replaces this function's reduce, so every early return
	// that does not produce the grouped expert rows in pf.moeOut has to fail
	// instead of dropping the residual update.
	if fusedCombine && (rows == 1 || bc.Diag.isDumpLayer(layer) || verifySelected) {
		return false, fmt.Errorf("gpu: %s fused reduce/combine needs the grouped expert route", prefix)
	}
	if rows == 1 {
		return false, m.addQwen4MoE(p, a, prefix)
	}
	if verifySelected {
		return false, m.addQwen4VerifyMoESelected(bc, p, prefix, rows)
	}
	h, f, e, u := c.HiddenSize, c.ExpertFFNSize, c.ExpertCount, c.ExpertUsedCount
	router := m.Weights[prefix+tensorname.FFNGateInp]
	gate := m.prefillWeight(prefix + tensorname.FFNGateExps)
	up := m.prefillWeight(prefix + tensorname.FFNUpExps)
	down := m.prefillWeight(prefix + tensorname.FFNDownExps)
	gatePath, gateTile, downPath, downTile, err := m.selectQwen4MoEPaths(
		gate.DType, down.DType, rows, u, e, h, f)
	if err != nil {
		return false, fmt.Errorf("gpu: %s expert route: %w", prefix, err)
	}
	// qwen4exp concentrates most of its 8-of-256 assignments in a few experts:
	// at 512 rows 168 experts are empty, 22 hold at least 64 assignments, and
	// the largest holds 460. The 256-expert table inherited from qwen3.6 uses
	// J=32 there, which re-decodes the hot experts' weights. Use the measured
	// qwen4 rows per tile instead.
	counts, rr, ss, offsets, tiles := pf.moeCounts, pf.moeAssignRows, pf.moeAssignSlots, pf.moeOffsets, pf.moeTiles
	if m.opts.Tuning.MoE.DisableTiles {
		tiles = nil
	}
	fastMoE := m.fastPrefillOrTail(bc, rows) && mode != prefillAllLogits && !m.opts.Tuning.MoE.ForceF32Grouped
	if !fastMoE {
		gatePath = hiproute.MoEPrefillF32Grouped
		downPath = hiproute.MoEPrefillF32Grouped
	}
	// The typed grouped kernels decode the same digits as the grouped kernels
	// and are bitwise equal to them at every row count, so tier 1 takes them
	// wherever the grouped route is selected. Qwen4ExpOptions.Tuning.MoE.ForceF32Grouped keeps
	// the untyped kernels for A/B measurement.
	useWS := !m.opts.Tuning.MoE.ForceF32Grouped && !m.fastPrefillOrTail(bc, rows)
	dumpThis := bc.Diag.isDumpLayer(layer)
	if dumpThis && (gatePath == hiproute.MoEPrefillF16 || downPath == hiproute.MoEPrefillF16) {
		// The diagnostic dump records the FP32 gate/up and Q8_1 SwiGLU tensors,
		// which the F16 route does not materialize. Keep the measured int8 route
		// for the dump layer so the snapshot stays complete.
		gatePath = hiproute.MoEPrefillMMQ
		downPath = hiproute.MoEPrefillMMQ
		gateTile = qwen4MoEPrefillTile(rows)
		downTile = qwen4MoEPrefillTile(rows)
	}
	// The F16 tile schedule needs 16-row-padded buckets and an occupied
	// (expert, token-tile) descriptor list. It stays off for the LDS reference
	// oracle, the legacy A/B arm, and plans without the scratch buffer.
	useF16Tiles := gatePath == hiproute.MoEPrefillF16 && downPath == hiproute.MoEPrefillF16 &&
		!m.opts.Tuning.MoE.DisableTiles && !m.opts.Tuning.MoE.F16ReferenceRoute &&
		pf.moeF16Tiles != nil && offsets != nil
	var routeFlags uint32
	if m.opts.Tuning.MoE.DisableTiles {
		routeFlags |= hip.MoEFlagLegacyScatter
	}
	// An FP16-staged GEMM tile can flip near-tie expert selections, but the
	// measured router kernel is FP32 and keeps one ascending-K accumulator
	// per output. Submissions of at least 64 rows take the tiled kernel: the
	// wide 104x256 tile from 256 rows and the legacy 64x64 tile below it; the
	// final partial row block is padded and not stored, so a chunk does not
	// need a multiple of 64 or 104 rows. Shorter tails keep the row-blocked
	// FP32 GEMV. On a verify row block the packed-span streaming matvec shares
	// the router weight across the rows without changing the FP32 accumulation
	// order. DisableRouterTile requests the legacy tile through the op flag.
	if m.verifyStreamingRows(bc, rows) && hiproute.SelectVerifyStreamingPath(router.DType, rows, h, e) {
		err = p.AddLMHeadAt(router.Buf, 0, pf.subIn, 0, pf.moeLogits, 0, h, e, rows, router.DType)
	} else if m.fastPrefillOrTail(bc, rows) && rows >= 64 && rows <= int64(qwen4MaxPrefillChunk) {
		var routerFlags uint32
		if m.opts.Tuning.MoE.DisableRouterTile && router.DType == tensor.F32 {
			routerFlags |= hip.GemmFlagRouterLegacy
		}
		routerOrder := uint32(0)
		if router.DType == tensor.F32 {
			routerOrder = uint32(m.opts.Tuning.MoE.RouterOrder)
		}
		err = m.addGemmResolvedAt(p, router.Buf, 0, pf.subIn, 0, pf.moeLogits, 0,
			h, e, rows, router.DType, routerFlags, int(routerOrder))
	} else {
		for i := int64(0); i < rows; i += hiproute.MaxLMHeadRows {
			n := min(int64(hiproute.MaxLMHeadRows), rows-i)
			if err := p.AddGemvBatchAt(router.Buf, 0, pf.subIn, uint64(i*h)*4, pf.moeLogits, uint64(i*e)*4,
				h, e, n, router.DType); err != nil {
				return false, err
			}
		}
	}
	if err != nil {
		return false, err
	}
	switch {
	case useF16Tiles:
		err = p.AddMoERouteCompactF16Tiles(pf.moeLogits, pf.moeIDs, pf.moeWeights,
			pf.moeCounts, pf.moeAssignRows, pf.moeAssignSlots, pf.moeAssignWeights,
			offsets, pf.moeF16Tiles, routeFlags, rows, e, u)
	case tiles != nil:
		err = p.AddMoERouteCompactTilesFlags(pf.moeLogits, pf.moeIDs, pf.moeWeights,
			pf.moeCounts, pf.moeAssignRows, pf.moeAssignSlots, pf.moeAssignWeights,
			offsets, tiles, routeFlags, rows, e, u)
	default:
		err = p.AddMoERouteCompactFlags(pf.moeLogits, pf.moeIDs, pf.moeWeights,
			pf.moeCounts, pf.moeAssignRows, pf.moeAssignSlots, pf.moeAssignWeights,
			offsets, routeFlags, rows, e, u)
	}
	if err != nil {
		return false, err
	}
	if bc.Diag != nil && bc.Diag.countsDst != nil {
		if err := p.AddCopyAt(bc.Diag.countsDst, uint64(layer)*uint64(e)*4, pf.moeCounts, 0, e); err != nil {
			return false, err
		}
	}
	gateQ8 := gatePath == hiproute.MoEPrefillMMQ || gatePath == hiproute.MoEPrefillQ8
	downQ8 := downPath == hiproute.MoEPrefillMMQ || downPath == hiproute.MoEPrefillQ8
	expertF16 := false
	// Gate-tested on all 10 fixed prompt lengths: BF16 moeOut regresses L=73
	// greedy parity (27/64 vs 64/64), so production retains coalesced FP32
	// moeOut while keeping the tested YUUKA_OP_FLAG_MOE_OUT_BF16 ABI path.
	// Run the shared expert before routed MoE so moe_gate_up -> moe_down ->
	// fused moe_reduce_add execute back-to-back while pf.moeQ8 and pf.moeOut
	// stay resident in the 32 MiB MALL.
	// The shared gate/up pair quantizes subIn for its own MMQ. The shared down
	// projection uses a separate Q8 scratch, so that staging survives for the
	// routed experts and the second quantization pass can be skipped.
	shared := c.SharedFFNSize
	shGate := m.prefillWeight(prefix + tensorname.FFNGateSHEXP)
	shUp := m.prefillWeight(prefix + tensorname.FFNUpSHEXP)
	shDown := m.prefillWeight(prefix + tensorname.FFNDownSHEXP)
	overlap := !dumpThis && m.qwen4PrefillSharedOverlapEligible(bc, rows, h, shared,
		shGate.DType, shUp.DType, shDown.DType)
	sharedPlan, err := m.addQwen4PrefillSharedExpertPlan(bc, p, prefix, rows, dumpThis, overlap)
	if err != nil {
		return false, fmt.Errorf("gpu: %s shared expert: %w", prefix, err)
	}
	subInQ8Ready := sharedPlan.subInQ8Ready
	if gatePath == hiproute.MoEPrefillF16 && downPath == hiproute.MoEPrefillF16 {
		// The gate/up kernel consumes an F16 copy of subIn and writes the F16
		// SwiGLU tile the down kernel reads, so the layer skips the standalone
		// Q8_1 quantization pass entirely.
		if pf.moeF16 == nil || pf.xF16 == nil || offsets == nil {
			return false, fmt.Errorf("gpu: %s F16 expert route is missing its staging buffers", prefix)
		}
		// Qwen4ExpOptions.Tuning.MoE.F16ReferenceRoute keeps the LDS weight-block kernels for the
		// Phase 1 A/B measurement; production sessions leave it false.
		var expertFlags uint32
		if m.opts.Tuning.MoE.F16ReferenceRoute {
			expertFlags = hip.MoEF16FlagReference
		}
		// The F16 down rows halve the fused reduce input traffic; the
		// opt-out keeps FP32 rows for A/B measurement.
		expertF16 = m.qwen4PrefillMoEOutF16(fusedCombine)
		// Only the down kernel accepts the F16 output flag; the gate/up kernel
		// writes its own F16 SwiGLU tile unconditionally.
		downFlags := expertFlags
		if expertF16 {
			downFlags |= hip.MoEF16FlagOutF16
		}
		if useF16Tiles {
			gateFlags := expertFlags | hip.MoEFlagF16Tiles
			if !m.opts.Tuning.MoE.DisableF16Wide && h%256 == 0 && f%128 == 0 &&
				m.fastPrefill(rows) {
				gateFlags |= hip.MoEF16FlagWide
				downFlags |= hip.MoEF16FlagWide
			}
			if err := errors.Join(
				p.AddCastF16At(pf.subIn, 0, pf.xF16, 0, rows*h),
				p.AddMoEGateUpF16Tiles(pf.xF16, gate.Buf, up.Buf, counts, rr, pf.moeF16,
					offsets, pf.moeF16Tiles, h, f, rows, e, u, gate.DType, gateFlags),
				p.AddMoEDownF16Tiles(pf.moeF16, down.Buf, counts, rr, ss, pf.moeOut,
					offsets, pf.moeF16Tiles, f, h, rows, e, u, down.DType, downFlags|hip.MoEFlagF16Tiles),
			); err != nil {
				return false, err
			}
		} else if err := errors.Join(
			p.AddCastF16At(pf.subIn, 0, pf.xF16, 0, rows*h),
			p.AddMoEGateUpF16(pf.xF16, gate.Buf, up.Buf, counts, rr, pf.moeF16,
				offsets, h, f, rows, e, u, gate.DType, expertFlags),
			p.AddMoEDownF16(pf.moeF16, down.Buf, counts, rr, ss, pf.moeOut,
				offsets, f, h, rows, e, u, down.DType, downFlags),
		); err != nil {
			return false, err
		}
	} else {
		if gatePath == hiproute.MoEPrefillF16 || downPath == hiproute.MoEPrefillF16 {
			return false, fmt.Errorf("gpu: %s mixed expert routes cannot combine the F16 route (%v/%v)",
				prefix, gatePath, downPath)
		}
		// Compact intermediate Q8/SwiGLU rows only when the MMQ gate/up and MMQ
		// down run together; every other pairing keeps slot order. A mixed layer
		// routes gate/up and down independently, so a checkpoint whose gate and
		// down dtypes differ still gets the fast route for each side.
		var compactFlag uint32
		if gatePath == hiproute.MoEPrefillMMQ && downPath == hiproute.MoEPrefillMMQ &&
			offsets != nil && tiles != nil {
			compactFlag = hip.MoEFlagCompactAct
		}
		directAll := false
		if gatePath == hiproute.MoEPrefillMMQ {
			var derr error
			directAll, derr = m.qwen4MoEDirectAll(gate.DType, gateTile, rows, h, f)
			if derr != nil {
				return false, derr
			}
		}
		if gateQ8 {
			if !subInQ8Ready {
				if err := p.AddQuantizeQ8_1At(pf.subIn, 0, pf.xQ8, pf.xDS, h, rows); err != nil {
					return false, err
				}
			}
			// Fused K=128 gate/up + SwiGLU + Q8_1 avoids intermediate FP32 writes
			// and standalone quantization across IQ2_S, IQ2_XS, IQ3_S, and IQ4_XS.
			fuseGateUp := gatePath == hiproute.MoEPrefillMMQ && downPath == hiproute.MoEPrefillMMQ &&
				(gateTile == 16 || gateTile == 32)
			if fuseGateUp {
				if tiles != nil {
					err = p.AddMoEGateUpSwiGLUQ8MMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.Buf, up.Buf, counts, rr, ss,
						pf.moeQ8, pf.moeDS, offsets, tiles, h, f, rows, e, u, gateTile, gate.DType, compactFlag)
				} else {
					err = p.AddMoEGateUpSwiGLUQ8MMQCompact(pf.xQ8, pf.xDS, gate.Buf, up.Buf, counts, rr, ss,
						pf.moeQ8, pf.moeDS, offsets, h, f, rows, e, u, gateTile, gate.DType)
				}
				if err != nil {
					return false, err
				}
				if dumpThis {
					// Populate pre-quantization FP32 SwiGLU activations in pf.moeGate
					// without disturbing the production Q8 tensors in pf.moeQ8/pf.moeDS.
					if tiles != nil {
						err = p.AddMoEGateUpMMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.Buf, up.Buf, counts, rr, ss,
							pf.moeGate, pf.moeUp, offsets, tiles, h, f, rows, e, u, gateTile, gate.DType, compactFlag, directAll)
					} else {
						err = p.AddMoEGateUpMMQCompact(pf.xQ8, pf.xDS, gate.Buf, up.Buf, counts, rr, ss,
							pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gateTile, gate.DType, directAll)
					}
					if err != nil {
						return false, err
					}
					if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
						return false, err
					}
				}
			} else {
				if gatePath == hiproute.MoEPrefillMMQ {
					if tiles != nil {
						err = p.AddMoEGateUpMMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.Buf, up.Buf, counts, rr, ss,
							pf.moeGate, pf.moeUp, offsets, tiles, h, f, rows, e, u, gateTile, gate.DType, compactFlag, directAll)
					} else {
						err = p.AddMoEGateUpMMQCompact(pf.xQ8, pf.xDS, gate.Buf, up.Buf, counts, rr, ss,
							pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gateTile, gate.DType, directAll)
					}
				} else {
					err = p.AddMoEGateUpQ8Compact(pf.xQ8, pf.xDS, gate.Buf, up.Buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gate.DType)
				}
				if err != nil {
					return false, err
				}
				if downQ8 {
					if err := p.AddSiluMulQuantQ8_1At(pf.moeGate, 0, pf.moeUp, 0, pf.moeQ8, 0, pf.moeDS, 0, f, rows*u); err != nil {
						return false, err
					}
				} else if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
					return false, err
				}
				if dumpThis && downQ8 {
					if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
						return false, err
					}
				}
			}
		} else {
			if useWS {
				err = p.AddMoEGateUpGroupedWSCompact(pf.subIn, gate.Buf, up.Buf, counts, rr, ss, pf.moeGate,
					pf.moeUp, offsets, h, f, rows, e, u, gate.DType)
			} else {
				err = p.AddMoEGateUpGroupedCompact(pf.subIn, gate.Buf, up.Buf, counts, rr, ss, pf.moeGate,
					pf.moeUp, offsets, h, f, rows, e, u, gate.DType)
			}
			if err != nil {
				return false, err
			}
			if downQ8 {
				if err := p.AddSiluMulQuantQ8_1At(pf.moeGate, 0, pf.moeUp, 0, pf.moeQ8, 0, pf.moeDS, 0, f, rows*u); err != nil {
					return false, err
				}
			} else if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
				return false, err
			}
			if dumpThis && downQ8 {
				if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
					return false, err
				}
			}
		}
		if downQ8 {
			if downPath == hiproute.MoEPrefillMMQ {
				if tiles != nil {
					err = p.AddMoEDownMMQCompactTilesFlags(pf.moeQ8, pf.moeDS, down.Buf, counts, rr, ss, pf.moeOut, offsets, tiles,
						f, h, rows, e, u, downTile, down.DType, compactFlag)
				} else {
					err = p.AddMoEDownMMQCompact(pf.moeQ8, pf.moeDS, down.Buf, counts, rr, ss, pf.moeOut, offsets,
						f, h, rows, e, u, downTile, down.DType)
				}
			} else {
				err = p.AddMoEDownQ8Compact(pf.moeQ8, pf.moeDS, down.Buf, counts, rr, ss, pf.moeOut, offsets,
					f, h, rows, e, u, down.DType)
			}
		} else if useWS {
			err = p.AddMoEDownGroupedWSCompact(pf.moeGate, down.Buf, counts, rr, ss, pf.moeOut, offsets, f, h, rows, e, u, down.DType)
		} else {
			err = p.AddMoEDownGroupedCompact(pf.moeGate, down.Buf, counts, rr, ss, pf.moeOut, offsets, f, h, rows, e, u, down.DType)
		}
	}
	if err != nil || dumpThis {
		return false, err
	}
	if fusedCombine {
		if sharedPlan.parallel && pending != nil {
			*pending = qwen4MoESideSpan{active: true, begin: sharedPlan.begin, end: sharedPlan.end}
		}
		return expertF16, nil
	}
	gateVec := m.Weights[prefix+tensorname.FFNGateInpSHEXP]
	join := p.OpCount()
	if err := p.AddMoEReduceSharedAddMode(pf.subOut, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.Buf, pf.subIn, h, rows, u, true, gateVec.DType, 0); err != nil {
		return false, err
	}
	if sharedPlan.parallel {
		if err := p.AddParallel(sharedPlan.begin, sharedPlan.end, join); err != nil {
			return false, err
		}
	}
	return false, nil
}

// addQwen4VerifyMoESelected builds one speculative-verify routed-expert layer
// with the selected-expert kernels. The selected router writes row-major ids
// and weights without the count memset or assignment bins, which the selected
// gate/up, down, and reduce ops consume for rows greater than one. This route
// reads every selected slot instead of the grouped union; it is the production
// verify route for two-to-eight-row blocks and the grouped work-tile route
// remains the A/B arm.
func (m *Qwen4Model) addQwen4VerifyMoESelected(bc *qwen4PlanBuildContext, p *hip.Plan, prefix string, rows int64) error {
	pf, c := &m.prefill, m.config
	h, f, e, u := c.HiddenSize, c.ExpertFFNSize, c.ExpertCount, c.ExpertUsedCount
	router := m.Weights[prefix+tensorname.FFNGateInp]
	if m.verifyStreamingRows(bc, rows) && hiproute.SelectVerifyStreamingPath(router.DType, rows, h, e) {
		if err := p.AddLMHeadAt(router.Buf, 0, pf.subIn, 0, pf.moeLogits, 0, h, e, rows, router.DType); err != nil {
			return err
		}
	} else {
		for i := int64(0); i < rows; i += hiproute.MaxLMHeadRows {
			n := min(int64(hiproute.MaxLMHeadRows), rows-i)
			if err := p.AddGemvBatchAt(router.Buf, 0, pf.subIn, uint64(i*h)*4, pf.moeLogits,
				uint64(i*e)*4, h, e, n, router.DType); err != nil {
				return err
			}
		}
	}
	if err := p.AddMoERouteSelectedRows(pf.moeLogits, pf.moeIDs, pf.moeWeights, rows, e, u); err != nil {
		return err
	}
	gate := m.prefillWeight(prefix + tensorname.FFNGateExps)
	up := m.prefillWeight(prefix + tensorname.FFNUpExps)
	down := m.prefillWeight(prefix + tensorname.FFNDownExps)
	if err := p.AddMoEGateUpSelected(pf.subIn, pf.moeIDs, gate.Buf, up.Buf, pf.moeGate,
		h, f, rows, u, e, gate.DType); err != nil {
		return err
	}
	if err := p.AddMoEDownSelected(pf.moeGate, pf.moeIDs, down.Buf, pf.moeOut,
		f, h, rows, u, e, down.DType); err != nil {
		return err
	}
	shared := c.SharedFFNSize
	shGate := m.prefillWeight(prefix + tensorname.FFNGateSHEXP)
	shUp := m.prefillWeight(prefix + tensorname.FFNUpSHEXP)
	if !m.opts.NoPairFusion && shGate.DType == shUp.DType &&
		m.verifyStreamingRows(bc, rows) &&
		hiproute.SelectVerifyStreamingPath(shGate.DType, rows, h, shared) {
		if err := p.AddGemvPairRowsAt(shGate.Buf, 0, shUp.Buf, 0, pf.subIn, 0,
			pf.sharedGate, 0, nil, 0, h, shared, shared, rows,
			shGate.DType, shUp.DType, hip.PairSwiglu); err != nil {
			return err
		}
	} else if err := errors.Join(
		m.addQwen4Projections(bc, p, pf.subIn, 0, h, rows, false,
			qwen4Projection{name: prefix + tensorname.FFNGateSHEXP, out: pf.sharedGate, width: shared},
			qwen4Projection{name: prefix + tensorname.FFNUpSHEXP, out: pf.sharedUp, width: shared}),
		p.AddSiluMul(pf.sharedGate, pf.sharedUp, pf.sharedGate, rows*shared),
	); err != nil {
		return err
	}
	if err := m.addQwen4Projections(bc, p, pf.sharedGate, 0, shared, rows, false,
		qwen4Projection{name: prefix + tensorname.FFNDownSHEXP, out: pf.sharedOut, width: h}); err != nil {
		return err
	}
	gateVec := m.Weights[prefix+tensorname.FFNGateInpSHEXP]
	return p.AddMoEReduceSharedAddMode(pf.subOut, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.Buf, pf.subIn, h, rows, u, true, gateVec.DType, 0)
}
