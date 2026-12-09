//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

func (m *Qwen4Model) addQwen4PrefillFFN(p *hip.Plan, layer int, prefix string, rows int64,
	row uint64, nextNorm, nextAttn string, activeInject *hip.Buffer, mode prefillOutput,
	deferUpdate bool) (*hip.Buffer, *qwen4HCUpdate, error) {
	pf, c := &m.prefill, m.config
	off, inj := row*uint64(m.width.hc)*4, row*uint64(c.HCCount)*4
	// The mixer writes its output for the whole row block; a single-row FFN
	// consumes the row it owns instead of the first one.
	mixer := row * uint64(c.HiddenSize) * 4
	a := pf.qwen4Activations
	ffnPrefix := prefix + "hc_ffn_"
	if m.usePrefillHCFusion(ffnPrefix, rows) {
		next, err := m.addPrefillHCWriteNorm(p, ffnPrefix, rows, activeInject, true)
		if err != nil {
			return nil, nil, err
		}
		if activeInject, err = m.addPrefillHCMix(p, ffnPrefix, rows, true, next, true); err != nil {
			return nil, nil, err
		}
	} else if rows == 1 {
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, activeInject, off, mixer, inj,
			c.HiddenSize, c.HCCount, rows); err != nil {
			return nil, nil, err
		}
		a.hcInject = m.act.hcInject
		a.subIn = m.act.subIn
		if err := m.addQwen4HCMix(p, &a, ffnPrefix, rows, off, true, m.fastPrefill(rows)); err != nil {
			return nil, nil, err
		}
		activeInject = m.act.hcInject
	} else {
		var err error
		update := qwen4HCUpdate{inject: activeInject, residualOff: off, subOff: mixer, injectOff: inj}
		if activeInject, err = m.addQwen4PrefillHCMixAfterUpdate(p, ffnPrefix, rows, update,
			false, nil, m.fastPrefill(rows)); err != nil {
			return nil, nil, err
		}
	}
	// The fused route consumes the expert rows in the same pass that updates
	// the residual, so the reduce is not submitted on its own.
	fused := nextNorm == "" && !m.moeDiag.isDumpLayer(layer) && rows > 1 &&
		m.usePrefillReduceCombine(ffnPrefix, nextAttn, rows)
	expertF16, err := m.addQwen4PrefillMoE(p, &a, layer, prefix, rows, mode, fused)
	if err != nil {
		return nil, nil, fmt.Errorf("gpu: %sMoE: %w", prefix, err)
	}
	if m.moeDiag.isDumpLayer(layer) {
		return activeInject, nil, nil
	}
	if nextNorm != "" {
		next, err := m.addPrefillHCWriteNorm(p, nextNorm, rows, activeInject, false)
		return next, nil, err
	}
	if fused {
		// The reduce, the residual update, the next mixer's norm/quantize, and
		// the mix that consumes them run as one block loop, so the next layer
		// only adopts the new injection gates.
		next, err := m.addQwen4PrefillReduceCombine(p, prefix, nextAttn, rows, activeInject, expertF16)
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

// qwen4SharedQuantizesSubIn reports whether the shared expert gate/up pair
// quantizes subIn into the default xQ8 scratch. The routed experts can then
// reuse that staging instead of running a second quantization pass.
func (m *Qwen4Model) qwen4SharedQuantizesSubIn(rows, hidden, shared int64, gate, up tensor.DType) bool {
	return m.selectQwen4PrefillPath(gate, rows, hidden, shared) == hip.PrefillMMQ ||
		m.selectQwen4PrefillPath(up, rows, hidden, shared) == hip.PrefillMMQ
}

// qwen4MoEF16Available reports whether this model may use the F16 routed-expert
// prefill route at all: the route is gfx1151-only and has an explicit opt-out.
func (m *Qwen4Model) qwen4MoEF16Available() bool {
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	return !m.opts.DisableMoEPrefillF16 && arch == "gfx1151"
}

// qwen4MoEF16Eligible reports whether one layer's routed experts take the F16
// WMMA route. Both the gate/up and down matrices must be dtypes the route
// decodes, because the gate/up kernel writes the F16 SwiGLU tile the down
// kernel consumes; a layer with an IQ codebook on either side keeps the int8
// route end to end.
func (m *Qwen4Model) qwen4MoEF16Eligible(gate, down tensor.DType, rows, used, experts, hidden, ffn int64) bool {
	if !m.qwen4MoEF16Available() || rows < hip.MoEF16MinRows ||
		used <= 0 || used > experts || hidden <= 0 || ffn <= 0 {
		return false
	}
	return hip.MoEF16DType(gate) && hip.MoEF16DType(down) &&
		hidden%hip.MoEF16MinK() == 0 && ffn%hip.MoEF16MinK() == 0
}

// selectQwen4MoEPaths returns the routed-expert gate/up and down paths for one
// chunk. The benchmark-only route override is explicit: an unsupported dtype
// or shape is an error, not a fallback. When Auto is selected the measured
// dispatch keeps ForceMoEQ8/ForceMoEF32Grouped available, and the qwen4
// planner applies its measured assignment tile to the int8 WMMA route.
func (m *Qwen4Model) selectQwen4MoEPaths(gate, down tensor.DType, rows, used, experts, hidden, ffn int64) (hip.MoEPrefillPath, int64, hip.MoEPrefillPath, int64, error) {
	var gatePath, downPath hip.MoEPrefillPath
	var gateTile, downTile int64
	if route := m.opts.PrefillExpertRoute; route != hip.MoEPrefillRouteAuto {
		var err error
		gatePath, gateTile, err = hip.SelectMoEPrefillPathForced(route, gate, rows, used, experts, hidden, ffn)
		if err != nil {
			return 0, 0, 0, 0, fmt.Errorf("gate expert route: %w", err)
		}
		downPath, downTile, err = hip.SelectMoEPrefillPathForced(route, down, rows, used, experts, ffn, hidden)
		if err != nil {
			return 0, 0, 0, 0, fmt.Errorf("down expert route: %w", err)
		}
	} else if m.qwen4MoEF16Eligible(gate, down, rows, used, experts, hidden, ffn) {
		gatePath, gateTile = hip.MoEPrefillF16, hip.MoEF16Tile
		downPath, downTile = hip.MoEPrefillF16, hip.MoEF16Tile
	} else {
		gatePath, gateTile = hip.SelectMoEPrefillPath(gate, rows, used, experts, hidden, ffn, m.opts.ForceMoEQ8)
		downPath, downTile = hip.SelectMoEPrefillPath(down, rows, used, experts, ffn, hidden, m.opts.ForceMoEQ8)
	}
	if gatePath == hip.MoEPrefillMMQ {
		gateTile = qwen4MoEPrefillTile(rows)
	}
	if downPath == hip.MoEPrefillMMQ {
		downTile = qwen4MoEPrefillTile(rows)
	}
	return gatePath, gateTile, downPath, downTile, nil
}

// addQwen4PrefillMoE submits one layer's routed and shared experts. fusedCombine
// reports that the caller fuses the weighted reduce into the hyper-connection
// combine, so this function leaves the expert rows in pf.moeOut and returns
// whether they were written as F16.
func (m *Qwen4Model) addQwen4PrefillMoE(p *hip.Plan, a *qwen4Activations, layer int, prefix string, rows int64, mode prefillOutput, fusedCombine bool) (bool, error) {
	pf, c := &m.prefill, m.config
	// The fused route replaces this function's reduce, so every early return
	// that does not produce the grouped expert rows in pf.moeOut has to fail
	// instead of dropping the residual update.
	if fusedCombine && (rows == 1 || m.moeDiag.isDumpLayer(layer) ||
		(mode == prefillAllLogits && m.opts.MoEVerifySelected &&
			rows <= qwen4MoEVerifySelectedMaxRows)) {
		return false, fmt.Errorf("gpu: %s fused reduce/combine needs the grouped expert route", prefix)
	}
	if rows == 1 {
		return false, m.addQwen4MoE(p, a, prefix)
	}
	if mode == prefillAllLogits && m.opts.MoEVerifySelected &&
		rows <= qwen4MoEVerifySelectedMaxRows {
		return false, m.addQwen4VerifyMoESelected(p, a, prefix, rows)
	}
	h, f, e, u := c.HiddenSize, c.ExpertFFNSize, c.ExpertCount, c.ExpertUsedCount
	router := m.weights[prefix+"ffn_gate_inp.weight"]
	var err error
	// An FP16-staged GEMM tile can flip near-tie expert selections, but the
	// measured router kernel is FP32 and keeps one ascending-K accumulator
	// per output. Submissions of at least 64 rows take the tiled kernel; its
	// final partial 64-row block pads with zeros, so a chunk does not need a
	// multiple of 64 rows. Shorter tails keep the row-blocked FP32 GEMV.
	if m.fastPrefill(rows) && rows >= 64 && rows <= int64(maxPrefillChunk) {
		if err := p.AddGemmPathAt(router.buf, 0, pf.subIn, 0, pf.moeLogits, 0,
			h, e, rows, router.dtype, hip.GemmAuto); err != nil {
			return false, err
		}
	} else {
		for i := int64(0); i < rows; i += hip.MaxLMHeadRows {
			n := min(int64(hip.MaxLMHeadRows), rows-i)
			if err := p.AddGemvBatchAt(router.buf, 0, pf.subIn, uint64(i*h)*4, pf.moeLogits, uint64(i*e)*4,
				h, e, n, router.dtype); err != nil {
				return false, err
			}
		}
	}
	if err != nil {
		return false, err
	}
	if pf.moeTiles != nil {
		err = p.AddMoERouteCompactTiles(pf.moeLogits, pf.moeIDs, pf.moeWeights, pf.moeCounts, pf.moeAssignRows,
			pf.moeAssignSlots, pf.moeAssignWeights, pf.moeOffsets, pf.moeTiles, rows, e, u)
	} else {
		err = p.AddMoERouteCompact(pf.moeLogits, pf.moeIDs, pf.moeWeights, pf.moeCounts, pf.moeAssignRows,
			pf.moeAssignSlots, pf.moeAssignWeights, pf.moeOffsets, rows, e, u)
	}
	if err != nil {
		return false, err
	}
	if m.moeDiag != nil && m.moeDiag.countsDst != nil {
		if err := p.AddCopyAt(m.moeDiag.countsDst, uint64(layer)*uint64(e)*4, pf.moeCounts, 0, e); err != nil {
			return false, err
		}
	}
	gate := m.weights[prefix+"ffn_gate_exps.weight"]
	up := m.weights[prefix+"ffn_up_exps.weight"]
	down := m.weights[prefix+"ffn_down_exps.weight"]
	gatePath, gateTile, downPath, downTile, err := m.selectQwen4MoEPaths(
		gate.dtype, down.dtype, rows, u, e, h, f)
	if err != nil {
		return false, fmt.Errorf("gpu: %s expert route: %w", prefix, err)
	}
	// qwen4exp concentrates most of its 8-of-256 assignments in a few experts:
	// at 512 rows 168 experts are empty, 22 hold at least 64 assignments, and
	// the largest holds 460. The 256-expert table inherited from qwen3.6 uses
	// J=32 there, which re-decodes the hot experts' weights. Use the measured
	// qwen4 rows per tile instead.
	counts, rr, ss, offsets, tiles := pf.moeCounts, pf.moeAssignRows, pf.moeAssignSlots, pf.moeOffsets, pf.moeTiles
	if m.opts.DisableMoETiles {
		tiles = nil
	}
	path := gatePath
	if gatePath != downPath || mode == prefillAllLogits || m.opts.ForceMoEF32Grouped ||
		!m.fastPrefill(rows) {
		path = hip.MoEPrefillF32Grouped
	}
	// The typed grouped kernels decode the same digits as the grouped kernels
	// and are bitwise equal to them at every row count, so tier 1 takes them
	// wherever the grouped route is selected. Options.ForceMoEF32Grouped keeps
	// the untyped kernels for A/B measurement.
	useWS := path == hip.MoEPrefillF32Grouped && !m.opts.ForceMoEF32Grouped &&
		!m.fastPrefill(rows)
	dumpThis := m.moeDiag.isDumpLayer(layer)
	if dumpThis && path == hip.MoEPrefillF16 {
		// The diagnostic dump records the FP32 gate/up and Q8_1 SwiGLU tensors,
		// which the F16 route does not materialize. Keep the measured int8 route
		// for the dump layer so the snapshot stays complete.
		path = hip.MoEPrefillMMQ
		gateTile = qwen4MoEPrefillTile(rows)
		downTile = qwen4MoEPrefillTile(rows)
	}
	q8 := path != hip.MoEPrefillF32Grouped && path != hip.MoEPrefillF16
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
	subInQ8Ready := false
	if !dumpThis {
		shared := c.SharedFFNSize
		shGate := m.weights[prefix+"ffn_gate_shexp.weight"]
		shUp := m.weights[prefix+"ffn_up_shexp.weight"]
		if m.fastPrefill(rows) && !m.opts.NoPairFusion && shGate.dtype == shUp.dtype &&
			m.selectQwen4PrefillPath(shGate.dtype, rows, h, shared) == hip.PrefillWMMA {
			err = p.AddGemmSwigluAt(shGate.buf, 0, shUp.buf, 0, pf.subIn, 0, pf.sharedGate, 0, h, shared, rows, shGate.dtype)
		} else {
			subInQ8Ready = m.qwen4SharedQuantizesSubIn(rows, h, shared, shGate.dtype, shUp.dtype)
			err = errors.Join(
				m.addQwen4Projections(p, pf.subIn, 0, h, rows, false,
					qwen4Projection{name: prefix + "ffn_gate_shexp.weight", out: pf.sharedGate, width: shared},
					qwen4Projection{name: prefix + "ffn_up_shexp.weight", out: pf.sharedUp, width: shared}),
				p.AddSiluMul(pf.sharedGate, pf.sharedUp, pf.sharedGate, rows*shared),
			)
		}
		if err != nil {
			return false, err
		}
		if err := m.addQwen4ProjectionsQ8(p, pf.sharedGate, 0, shared, rows, pf.sharedQ8, pf.sharedDS, false,
			qwen4Projection{name: prefix + "ffn_down_shexp.weight", out: pf.sharedOut, width: h}); err != nil {
			return false, err
		}
	}
	if path == hip.MoEPrefillF16 {
		// The gate/up kernel consumes an F16 copy of subIn and writes the F16
		// SwiGLU tile the down kernel reads, so the layer skips the standalone
		// Q8_1 quantization pass entirely.
		if pf.moeF16 == nil || pf.xF16 == nil || offsets == nil {
			return false, fmt.Errorf("gpu: %s F16 expert route is missing its staging buffers", prefix)
		}
		// Options.MoEF16ReferenceRoute keeps the LDS weight-block kernels for the
		// Phase 1 A/B measurement; production sessions leave it false.
		var expertFlags uint32
		if m.opts.MoEF16ReferenceRoute {
			expertFlags = hip.MoEF16FlagReference
		}
		// Options.PrefillMoEOutF16 rounds the down rows to F16 for the fused
		// reduce; it is only reachable when the caller fuses that reduce.
		expertF16 = fusedCombine && m.opts.PrefillMoEOutF16
		// Only the down kernel accepts the F16 output flag; the gate/up kernel
		// writes its own F16 SwiGLU tile unconditionally.
		downFlags := expertFlags
		if expertF16 {
			downFlags |= hip.MoEF16FlagOutF16
		}
		if err := errors.Join(
			p.AddCastF16At(pf.subIn, 0, pf.xF16, 0, rows*h),
			p.AddMoEGateUpF16(pf.xF16, gate.buf, up.buf, counts, rr, pf.moeF16,
				offsets, h, f, rows, e, u, gate.dtype, expertFlags),
			p.AddMoEDownF16(pf.moeF16, down.buf, counts, rr, ss, pf.moeOut,
				offsets, f, h, rows, e, u, down.dtype, downFlags),
		); err != nil {
			return false, err
		}
	} else if q8 {
		if !subInQ8Ready {
			if err := p.AddQuantizeQ8_1At(pf.subIn, 0, pf.xQ8, pf.xDS, h, rows); err != nil {
				return false, err
			}
		}
		// Keep intermediate Q8 and split gate/up outputs in compact expert
		// assignment order so down reads them sequentially with zero gather.
		var compactFlag uint32
		if path == hip.MoEPrefillMMQ && offsets != nil {
			compactFlag = hip.MoEFlagCompactAct
		}
		// Fused K=128 gate/up + SwiGLU + Q8_1 avoids intermediate FP32 writes
		// and standalone quantization across IQ2_S, IQ3_XXS, IQ3_S, and IQ4_XS.
		fuseGateUp := gateTile == 16 || gateTile == 32
		if path == hip.MoEPrefillMMQ && fuseGateUp {
			if tiles != nil {
				err = p.AddMoEGateUpSwiGLUQ8MMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
					pf.moeQ8, pf.moeDS, offsets, tiles, h, f, rows, e, u, gateTile, gate.dtype, compactFlag)
			} else {
				err = p.AddMoEGateUpSwiGLUQ8MMQCompact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
					pf.moeQ8, pf.moeDS, offsets, h, f, rows, e, u, gateTile, gate.dtype)
				compactFlag = 0
			}
			if err != nil {
				return false, err
			}
			if dumpThis {
				// Populate pre-quantization FP32 SwiGLU activations in pf.moeGate
				// without disturbing the production Q8 tensors in pf.moeQ8/pf.moeDS.
				if tiles != nil {
					err = p.AddMoEGateUpMMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, tiles, h, f, rows, e, u, gateTile, gate.dtype, compactFlag)
				} else {
					err = p.AddMoEGateUpMMQCompact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gateTile, gate.dtype)
				}
				if err != nil {
					return false, err
				}
				if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
					return false, err
				}
			}
		} else {
			if path == hip.MoEPrefillMMQ {
				if tiles != nil {
					err = p.AddMoEGateUpMMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, tiles, h, f, rows, e, u, gateTile, gate.dtype, compactFlag)
				} else {
					err = p.AddMoEGateUpMMQCompact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gateTile, gate.dtype)
					compactFlag = 0
				}
			} else {
				err = p.AddMoEGateUpQ8Compact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
					pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gate.dtype)
			}
			if err != nil {
				return false, err
			}
			if err := p.AddSiluMulQuantQ8_1At(pf.moeGate, 0, pf.moeUp, 0, pf.moeQ8, 0, pf.moeDS, 0, f, rows*u); err != nil {
				return false, err
			}
			if dumpThis {
				if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
					return false, err
				}
			}
		}
		if path == hip.MoEPrefillMMQ {
			if tiles != nil {
				err = p.AddMoEDownMMQCompactTilesFlags(pf.moeQ8, pf.moeDS, down.buf, counts, rr, ss, pf.moeOut, offsets, tiles,
					f, h, rows, e, u, downTile, down.dtype, compactFlag)
			} else {
				err = p.AddMoEDownMMQCompact(pf.moeQ8, pf.moeDS, down.buf, counts, rr, ss, pf.moeOut, offsets,
					f, h, rows, e, u, downTile, down.dtype)
			}
		} else {
			err = p.AddMoEDownQ8Compact(pf.moeQ8, pf.moeDS, down.buf, counts, rr, ss, pf.moeOut, offsets,
				f, h, rows, e, u, down.dtype)
		}
	} else if useWS {
		err = errors.Join(
			p.AddMoEGateUpGroupedWSCompact(pf.subIn, gate.buf, up.buf, counts, rr, ss, pf.moeGate,
				pf.moeUp, offsets, h, f, rows, e, u, gate.dtype),
			p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f),
			p.AddMoEDownGroupedWSCompact(pf.moeGate, down.buf, counts, rr, ss, pf.moeOut, offsets, f, h, rows, e, u, down.dtype),
		)
	} else {
		err = errors.Join(
			p.AddMoEGateUpGroupedCompact(pf.subIn, gate.buf, up.buf, counts, rr, ss, pf.moeGate,
				pf.moeUp, offsets, h, f, rows, e, u, gate.dtype),
			p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f),
			p.AddMoEDownGroupedCompact(pf.moeGate, down.buf, counts, rr, ss, pf.moeOut, offsets, f, h, rows, e, u, down.dtype),
		)
	}
	if err != nil || dumpThis {
		return false, err
	}
	if fusedCombine {
		return expertF16, nil
	}
	gateVec := m.weights[prefix+"ffn_gate_inp_shexp.weight"]
	return false, p.AddMoEReduceSharedAddMode(pf.subOut, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.buf, pf.subIn, h, rows, u, true, gateVec.dtype, 0)
}

// addQwen4VerifyMoESelected builds one speculative-verify routed-expert layer
// with the selected-expert kernels. The binned router writes row-major ids and
// weights, which the selected gate/up, down, and reduce ops already consume for
// rows greater than one. This route reads every selected slot instead of the
// grouped union; it is an A/B alternative to the grouped work-tile route.
func (m *Qwen4Model) addQwen4VerifyMoESelected(p *hip.Plan, a *qwen4Activations, prefix string, rows int64) error {
	pf, c := &m.prefill, m.config
	h, f, e, u := c.HiddenSize, c.ExpertFFNSize, c.ExpertCount, c.ExpertUsedCount
	router := m.weights[prefix+"ffn_gate_inp.weight"]
	for i := int64(0); i < rows; i += hip.MaxLMHeadRows {
		n := min(int64(hip.MaxLMHeadRows), rows-i)
		if err := p.AddGemvBatchAt(router.buf, 0, pf.subIn, uint64(i*h)*4, pf.moeLogits,
			uint64(i*e)*4, h, e, n, router.dtype); err != nil {
			return err
		}
	}
	if err := p.AddMoERouteCompact(pf.moeLogits, pf.moeIDs, pf.moeWeights, pf.moeCounts,
		pf.moeAssignRows, pf.moeAssignSlots, pf.moeAssignWeights, pf.moeOffsets, rows, e, u); err != nil {
		return err
	}
	gate := m.weights[prefix+"ffn_gate_exps.weight"]
	up := m.weights[prefix+"ffn_up_exps.weight"]
	down := m.weights[prefix+"ffn_down_exps.weight"]
	if err := p.AddMoEGateUpSelected(pf.subIn, pf.moeIDs, gate.buf, up.buf, pf.moeGate,
		h, f, rows, u, e, gate.dtype); err != nil {
		return err
	}
	if err := p.AddMoEDownSelected(pf.moeGate, pf.moeIDs, down.buf, pf.moeOut,
		f, h, rows, u, e, down.dtype); err != nil {
		return err
	}
	shared := c.SharedFFNSize
	if err := errors.Join(
		m.addQwen4Projections(p, pf.subIn, 0, h, rows, false,
			qwen4Projection{name: prefix + "ffn_gate_shexp.weight", out: pf.sharedGate, width: shared},
			qwen4Projection{name: prefix + "ffn_up_shexp.weight", out: pf.sharedUp, width: shared}),
		p.AddSiluMul(pf.sharedGate, pf.sharedUp, pf.sharedGate, rows*shared),
	); err != nil {
		return err
	}
	if err := m.addQwen4Projections(p, pf.sharedGate, 0, shared, rows, false,
		qwen4Projection{name: prefix + "ffn_down_shexp.weight", out: pf.sharedOut, width: h}); err != nil {
		return err
	}
	gateVec := m.weights[prefix+"ffn_gate_inp_shexp.weight"]
	return p.AddMoEReduceSharedAddMode(pf.subOut, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.buf, pf.subIn, h, rows, u, true, gateVec.dtype, 0)
}
