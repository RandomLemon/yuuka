//go:build hip && linux

package hip

/*
#cgo CFLAGS: -I${SRCDIR}/bridge
#cgo LDFLAGS: -L${SRCDIR}/../../build -lyuuka_hip -Wl,-rpath,${SRCDIR}/../../build
#include <stdlib.h>
#include "yuuka_hip.h"
*/
import "C"

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/tensor"
)

// checkMoEDType is the expert-tensor form of checkGemvDType. The MoE kernels
// decode the IQ2/IQ3 codebooks as well, so this accepts a wider dtype set while
// keeping the same row-width check; every other kernel family keeps rejecting
// those dtypes.
func checkMoEDType(dtype tensor.DType, nIn int64) error {
	if !dtype.HIPMoESupported() {
		return fmt.Errorf("hip: MoE dtype %s is not supported", dtype)
	}
	if _, err := dtype.RowBytes(nIn); err != nil {
		return fmt.Errorf("hip: MoE shape: %w", err)
	}
	return nil
}

// checkMoEQ8DType is the narrower rule of the Q8_1 expert route. The int8 dots
// decode only the IQ codebooks, and the kernels require both the K width and the
// output width of the op to be multiples of 256 so a 256-value K step and a
// whole int8 tile always fit.
func checkMoEQ8DType(dtype tensor.DType, width int64) error {
	switch dtype {
	case tensor.IQ2XXS, tensor.IQ2S, tensor.IQ3S:
	default:
		return fmt.Errorf("hip: Q8_1 expert route serves IQ codebooks only, got %s", dtype)
	}
	if width%256 != 0 {
		return fmt.Errorf("hip: Q8_1 expert width %d is not a multiple of 256", width)
	}
	return nil
}

// MoETilesBytes returns the packed 16-byte-aligned byte size required for the
// pre-built MoE work-tile descriptor buffer for (rows, experts, used).
func MoETilesBytes(rows, experts, used int64) (uint64, error) {
	if rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return 0, errors.New("hip: invalid MoE work-tile dimensions")
	}
	var layout C.yuuka_moe_tiles_layout
	if C.yuuka_moe_tiles_compute_layout(C.uint64_t(rows), C.uint64_t(experts), C.uint64_t(used), &layout) == 0 {
		return 0, errors.New("hip: MoE work-tile descriptor layout overflows")
	}
	return uint64(layout.total_bytes), nil
}

// AddMoERoute appends top-k expert selection and assignment binning. logits is
// [rows, experts]; ids and weights are [rows, used]. counts is [experts] and
// the three assignment buffers are [experts, rows*used].
func (p *Plan) AddMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights *Buffer, rows, experts, used int64) error {
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, nil, nil, rows, experts, used)
}

// AddMoERouteCompact packs the assignments into rows*used entries and writes expert offsets.
func (p *Plan) AddMoERouteCompact(logits, ids, weights, counts, assignRows, assignSlots, assignWeights *Buffer, offsets *Buffer, rows, experts, used int64) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, nil, rows, experts, used)
}

// AddMoERouteCompactTiles packs compact assignments and emits pre-built work-tile descriptors into tiles.
func (p *Plan) AddMoERouteCompactTiles(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, tiles *Buffer, rows, experts, used int64) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, tiles, rows, experts, used)
}

func (p *Plan) addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, tiles *Buffer, rows, experts, used int64) error {
	if rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE route dimensions")
	}
	if err := p.check(logits, ids, weights, counts, assignRows, assignSlots, assignWeights); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_ROUTE}
	op.buf[0] = logits.ptr
	op.buf[1] = ids.ptr
	op.buf[2] = weights.ptr
	op.buf[3] = counts.ptr
	op.buf[4] = assignRows.ptr
	op.buf[5] = assignSlots.ptr
	op.buf[6] = assignWeights.ptr
	op.n[0] = C.uint64_t(rows)
	op.n[1] = C.uint64_t(experts)
	op.n[2] = C.uint64_t(used)
	if offsets != nil {
		op.buf[7] = offsets.ptr
	}
	if tiles != nil {
		op.buf[8] = tiles.ptr
	}
	return p.add(op)
}

// AddMoERouteSelected appends the one-row decode router. It computes the same
// top-k ids and normalized weights as AddMoERoute, but the selected-expert
// kernels consume only those two buffers, so this form skips the expert counts
// and assignment bins. logits is [experts], ids and weights are [used]; the
// operation serves exactly one row and at most one wave of slots.
func (p *Plan) AddMoERouteSelected(logits, ids, weights *Buffer, experts, used int64) error {
	if experts <= 0 || experts > 1024 || used <= 0 || used > experts || used > 32 {
		return errors.New("hip: invalid selected MoE route dimensions")
	}
	if err := p.check(logits, ids, weights); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_ROUTE_SELECTED}
	op.buf[0] = logits.ptr
	op.buf[1] = ids.ptr
	op.buf[2] = weights.ptr
	op.n[0] = 1
	op.n[1] = C.uint64_t(experts)
	op.n[2] = C.uint64_t(used)
	return p.add(op)
}

// AddMoEGateUpGrouped appends grouped gate/up expert projections. norm is
// [rows, hidden], counts and assignments come from AddMoERoute, and gateOut and
// upOut are [rows*used, ffn].
func (p *Plan) AddMoEGateUpGrouped(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType) error {
	return p.addMoEGateUpGrouped(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, nil, hidden, ffn, rows, experts, used, dtype)
}

// AddMoEGateUpGroupedCompact consumes the compact assignments from AddMoERouteCompact.
func (p *Plan) AddMoEGateUpGroupedCompact(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, offsets *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEGateUpGrouped(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, hidden, ffn, rows, experts, used, dtype)
}

// AddMoEGateUpGroupedWSCompact consumes the compact assignments from
// AddMoERouteCompact and runs the typed grouped gate/up kernels, whose span
// decode is instantiated for the launch dtype. The outputs are bitwise equal to
// AddMoEGateUpGroupedCompact for the same assignments.
func (p *Plan) AddMoEGateUpGroupedWSCompact(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	if hidden <= 0 || ffn <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE gate/up ws dimensions")
	}
	if err := checkMoEDType(dtype, hidden); err != nil {
		return err
	}
	if err := p.check(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_GATE_UP_GROUPED_WS}
	op.buf[0] = norm.ptr
	op.buf[1] = gateExps.ptr
	op.buf[2] = upExps.ptr
	op.buf[3] = counts.ptr
	op.buf[4] = assignRows.ptr
	op.buf[5] = assignSlots.ptr
	op.buf[6] = gateOut.ptr
	op.buf[7] = upOut.ptr
	op.buf[8] = offsets.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(ffn)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

func (p *Plan) addMoEGateUpGrouped(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, offsets *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType) error {
	if hidden <= 0 || ffn <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE gate/up dimensions")
	}
	if err := checkMoEDType(dtype, hidden); err != nil {
		return err
	}
	if err := p.check(norm, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_GATE_UP}
	op.buf[0] = norm.ptr
	op.buf[1] = gateExps.ptr
	op.buf[2] = upExps.ptr
	op.buf[3] = counts.ptr
	op.buf[4] = assignRows.ptr
	op.buf[5] = assignSlots.ptr
	op.buf[6] = gateOut.ptr
	op.buf[7] = upOut.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(ffn)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	if offsets != nil {
		op.buf[8] = offsets.ptr
	}
	return p.add(op)
}

// AddMoEDownGrouped appends grouped expert down projections. act is
// [rows*used, ffn] and out is [rows*used, hidden].
func (p *Plan) AddMoEDownGrouped(act, downExps, counts, assignRows, assignSlots, out *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType) error {
	return p.addMoEDownGrouped(act, downExps, counts, assignRows, assignSlots, out, nil, ffn, hidden, rows, experts, used, dtype)
}

// AddMoEDownGroupedCompact consumes the compact assignments from AddMoERouteCompact.
func (p *Plan) AddMoEDownGroupedCompact(act, downExps, counts, assignRows, assignSlots, out *Buffer, offsets *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEDownGrouped(act, downExps, counts, assignRows, assignSlots, out, offsets, ffn, hidden, rows, experts, used, dtype)
}

// AddMoEDownGroupedWSCompact consumes the compact assignments from
// AddMoERouteCompact and runs the typed grouped down kernel. The output is
// bitwise equal to AddMoEDownGroupedCompact for the same assignments.
func (p *Plan) AddMoEDownGroupedWSCompact(act, downExps, counts, assignRows, assignSlots, out, offsets *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	if ffn <= 0 || hidden <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE down ws dimensions")
	}
	if err := checkMoEDType(dtype, ffn); err != nil {
		return err
	}
	if err := p.check(act, downExps, counts, assignRows, assignSlots, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_DOWN_GROUPED_WS}
	op.buf[0] = act.ptr
	op.buf[1] = downExps.ptr
	op.buf[2] = counts.ptr
	op.buf[3] = assignRows.ptr
	op.buf[4] = assignSlots.ptr
	op.buf[5] = out.ptr
	op.buf[6] = offsets.ptr
	op.n[0] = C.uint64_t(ffn)
	op.n[1] = C.uint64_t(hidden)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

func (p *Plan) addMoEDownGrouped(act, downExps, counts, assignRows, assignSlots, out *Buffer, offsets *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType) error {
	if ffn <= 0 || hidden <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE down dimensions")
	}
	if err := checkMoEDType(dtype, ffn); err != nil {
		return err
	}
	if err := p.check(act, downExps, counts, assignRows, assignSlots, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_DOWN}
	op.buf[0] = act.ptr
	op.buf[1] = downExps.ptr
	op.buf[2] = counts.ptr
	op.buf[3] = assignRows.ptr
	op.buf[4] = assignSlots.ptr
	op.buf[5] = out.ptr
	op.n[0] = C.uint64_t(ffn)
	op.n[1] = C.uint64_t(hidden)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	if offsets != nil {
		op.buf[6] = offsets.ptr
	}
	return p.add(op)
}

// AddMoEGateUpQ8 appends the grouped gate/up expert projections over a Q8_1
// activation tile. normQ8 holds the int8 digits of [rows, hidden] and normDS
// their float2 block scales; counts and assignments come from AddMoERoute, and
// gateOut and upOut are [rows*used, ffn]. Both expert matrices must share dtype,
// which the kernel decodes with one instantiation. Only IQ2_XXS, IQ2_S, and
// IQ3_S are accepted, and hidden and ffn must be multiples of 256.
func (p *Plan) AddMoEGateUpQ8(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType) error {
	return p.addMoEGateUpQ8(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, nil, hidden, ffn, rows, experts, used, dtype)
}

// AddMoEGateUpQ8Compact consumes compact assignments with the Q8_1 activation path.
func (p *Plan) AddMoEGateUpQ8Compact(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, offsets *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEGateUpQ8(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, hidden, ffn, rows, experts, used, dtype)
}

func (p *Plan) addMoEGateUpQ8(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, offsets *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType) error {
	if hidden <= 0 || ffn <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid Q8 MoE gate/up dimensions")
	}
	if err := checkMoEQ8DType(dtype, hidden); err != nil {
		return err
	}
	if err := checkMoEQ8DType(dtype, ffn); err != nil {
		return err
	}
	if err := p.check(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut); err != nil {
		return err
	}
	if want := rows * hidden; int64(normQ8.bytes) < want {
		return fmt.Errorf("hip: Q8 norm tile holds %d bytes, want %d", normQ8.bytes, want)
	}
	if want := rows * (hidden / 32) * 8; int64(normDS.bytes) < want {
		return fmt.Errorf("hip: Q8 norm scales hold %d bytes, want %d", normDS.bytes, want)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_GATE_UP_Q8}
	op.buf[0] = normQ8.ptr
	op.buf[1] = normDS.ptr
	op.buf[2] = gateExps.ptr
	op.buf[3] = upExps.ptr
	op.buf[4] = counts.ptr
	op.buf[5] = assignRows.ptr
	op.buf[6] = assignSlots.ptr
	op.buf[7] = gateOut.ptr
	op.buf[8] = upOut.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(ffn)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	if offsets != nil {
		op.buf[9] = offsets.ptr
	}
	return p.add(op)
}

// AddMoEDownQ8 appends the grouped expert down projections over the Q8_1
// SwiGLU tile. actQ8 holds the int8 digits of [rows*used, ffn] and actDS their
// float2 block scales; out is [rows*used, hidden].
func (p *Plan) AddMoEDownQ8(actQ8, actDS, downExps, counts, assignRows, assignSlots, out *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType) error {
	return p.addMoEDownQ8(actQ8, actDS, downExps, counts, assignRows, assignSlots, out, nil, ffn, hidden, rows, experts, used, dtype)
}

// AddMoEDownQ8Compact consumes compact assignments with the Q8_1 activation path.
func (p *Plan) AddMoEDownQ8Compact(actQ8, actDS, downExps, counts, assignRows, assignSlots, out *Buffer, offsets *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEDownQ8(actQ8, actDS, downExps, counts, assignRows, assignSlots, out, offsets, ffn, hidden, rows, experts, used, dtype)
}

func (p *Plan) addMoEDownQ8(actQ8, actDS, downExps, counts, assignRows, assignSlots, out *Buffer, offsets *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType) error {
	if ffn <= 0 || hidden <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid Q8 MoE down dimensions")
	}
	if err := checkMoEQ8DType(dtype, ffn); err != nil {
		return err
	}
	if err := checkMoEQ8DType(dtype, hidden); err != nil {
		return err
	}
	if err := p.check(actQ8, actDS, downExps, counts, assignRows, assignSlots, out); err != nil {
		return err
	}
	slots := rows * used
	if want := slots * ffn; int64(actQ8.bytes) < want {
		return fmt.Errorf("hip: Q8 down activation tile holds %d bytes, want %d", actQ8.bytes, want)
	}
	if want := slots * (ffn / 32) * 8; int64(actDS.bytes) < want {
		return fmt.Errorf("hip: Q8 down activation scales hold %d bytes, want %d", actDS.bytes, want)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_DOWN_Q8}
	op.buf[0] = actQ8.ptr
	op.buf[1] = actDS.ptr
	op.buf[2] = downExps.ptr
	op.buf[3] = counts.ptr
	op.buf[4] = assignRows.ptr
	op.buf[5] = assignSlots.ptr
	op.buf[6] = out.ptr
	op.n[0] = C.uint64_t(ffn)
	op.n[1] = C.uint64_t(hidden)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	if offsets != nil {
		op.buf[7] = offsets.ptr
	}
	return p.add(op)
}

// checkMoEMMQWeight verifies the expert dtype and its K alignment.
func checkMoEMMQWeight(dtype tensor.DType, nIn int64) error {
	if !MoEMMQDType(dtype) {
		return fmt.Errorf("hip: unsupported MMQ expert dtype %s", dtype)
	}
	if align := MoEMMQMinK(dtype); nIn%align != 0 {
		return fmt.Errorf("hip: MMQ expert K width %d is not a multiple of %d", nIn, align)
	}
	return nil
}

// checkMoEMMQOutput reports whether the output width fills the 128-channel tile
// the route stages. A narrower tail has no staged channel tile, so such a shape
// keeps the Q8_1 or FP32 grouped route instead of running a partial tile.
func checkMoEMMQOutput(nOut int64) error {
	if nOut%128 != 0 {
		return fmt.Errorf("hip: MMQ expert output width %d is not a multiple of 128", nOut)
	}
	return nil
}

// MoEMMQTile reports whether tileJ is one of the measured assignment tile
// widths of the int8 WMMA expert route. The route is selected from a measured
// table, so a width outside this set is a planning error.
func MoEMMQTile(tileJ int64) bool {
	switch tileJ {
	case 16, 32, 64, 128:
		return true
	default:
		return false
	}
}

// AddMoEGateUpMMQ appends the grouped gate/up expert projections over a Q8_1
// activation tile with the int8 WMMA route. normQ8 holds the int8 digits of
// [rows, hidden] and normDS their float2 block scales; counts and assignments
// come from AddMoERoute, and gateOut and upOut are [rows*used, ffn]. Both expert
// matrices must share dtype. tileJ is the assignment tile width the kernel
// walks the bucket with; it must be one of the measured widths.
func (p *Plan) AddMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType) error {
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, nil, nil, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SPLIT, 0)
}

// AddMoEGateUpMMQCompact consumes compact assignments with int8 WMMA.
func (p *Plan) AddMoEGateUpMMQCompact(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, offsets *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, nil, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SPLIT, 0)
}

// AddMoEGateUpSwiGLUQ8MMQCompact appends the compact bucket projections and
// writes SwiGLU directly to the caller's Q8_1 digit and scale buffers.
func (p *Plan) AddMoEGateUpSwiGLUQ8MMQCompact(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets, nil, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8, 0)
}

// AddMoEGateUpSwiGLUQ8MMQCompactTilesFlags runs fused SwiGLU+Q8 gate/up using
// pre-built work-tile descriptors and optional ABI flags (such as MoEFlagCompactAct).
func (p *Plan) AddMoEGateUpSwiGLUQ8MMQCompactTilesFlags(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets, tiles *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType, flags uint32) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets, tiles, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8, C.uint32_t(flags))
}

func (p *Plan) addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, out, outAux, offsets, tiles *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType, mode, flags C.uint32_t) error {
	if hidden <= 0 || ffn <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MMQ MoE gate/up dimensions")
	}
	if !MoEMMQTile(tileJ) {
		return fmt.Errorf("hip: MMQ assignment tile %d is not a measured width", tileJ)
	}
	if err := checkMoEMMQWeight(dtype, hidden); err != nil {
		return err
	}
	if err := checkMoEMMQOutput(ffn); err != nil {
		return err
	}
	if err := p.check(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, out, outAux); err != nil {
		return err
	}
	if want := rows * hidden; int64(normQ8.bytes) < want {
		return fmt.Errorf("hip: MMQ norm tile holds %d bytes, want %d", normQ8.bytes, want)
	}
	if want := rows * (hidden / 32) * 8; int64(normDS.bytes) < want {
		return fmt.Errorf("hip: MMQ norm scales hold %d bytes, want %d", normDS.bytes, want)
	}
	if mode == C.YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8 &&
		(out.bytes/uint64(rows)/uint64(used) < uint64(ffn) ||
			outAux.bytes/uint64(rows)/uint64(used) < uint64(ffn/4)) {
		return errors.New("hip: fused MMQ activation digits or scales buffer is too small")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_GATE_UP_MMQ, flags: flags}
	op.buf[0] = normQ8.ptr
	op.buf[1] = normDS.ptr
	op.buf[2] = gateExps.ptr
	op.buf[3] = upExps.ptr
	op.buf[4] = counts.ptr
	op.buf[5] = assignRows.ptr
	op.buf[6] = assignSlots.ptr
	op.buf[7] = out.ptr
	op.buf[8] = outAux.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(ffn)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.n[5] = C.uint64_t(tileJ)
	op.u[0] = C.uint32_t(dtype)
	op.u[1] = mode
	if offsets != nil {
		op.buf[9] = offsets.ptr
	}
	if tiles != nil {
		op.buf[10] = tiles.ptr
	}
	return p.add(op)
}

// AddMoEGateUpF16 appends the grouped gate/up expert projections over an F16
// activation tile with the F16 WMMA route. normF16 holds the F16 copy of
// [rows, hidden]; counts and assignments come from AddMoERoute with compact
// offsets, and out is the F16 SwiGLU tile [rows*used, ffn] in compact
// assignment order. Both expert matrices must share dtype. flags may contain
// MoEF16FlagReference; any other bit is rejected by the native validator.
func (p *Plan) AddMoEGateUpF16(normF16, gateExps, upExps, counts, assignRows, out, offsets *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
	if hidden <= 0 || ffn <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid F16 MoE gate/up dimensions")
	}
	if !MoEF16DType(dtype) {
		return fmt.Errorf("hip: F16 expert route does not decode dtype %s", dtype)
	}
	if hidden%MoEF16MinK() != 0 || ffn%256 != 0 {
		return fmt.Errorf("hip: F16 expert gate/up needs K%%%d and N%%256 == 0, got %d->%d",
			MoEF16MinK(), hidden, ffn)
	}
	if err := p.check(normF16, gateExps, upExps, counts, assignRows, out, offsets); err != nil {
		return err
	}
	if want := rows * hidden * 2; int64(normF16.bytes) < want {
		return fmt.Errorf("hip: F16 norm tile holds %d bytes, want %d", normF16.bytes, want)
	}
	if want := rows * used * ffn * 2; int64(out.bytes) < want {
		return fmt.Errorf("hip: F16 SwiGLU tile holds %d bytes, want %d", out.bytes, want)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_GATE_UP_F16}
	op.buf[0] = normF16.ptr
	op.buf[1] = gateExps.ptr
	op.buf[2] = upExps.ptr
	op.buf[3] = counts.ptr
	op.buf[4] = assignRows.ptr
	op.buf[5] = out.ptr
	op.buf[6] = offsets.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(ffn)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	op.flags = C.uint32_t(flags)
	return p.add(op)
}

// AddMoEDownF16 appends the grouped expert down projections over the F16
// SwiGLU tile with the F16 WMMA route. act holds the compact [rows*used, ffn]
// F16 rows; out is [rows*used, hidden] FP32 in (row, slot) order for the
// existing reduce-add. flags may contain MoEF16FlagReference and
// MoEF16FlagOutF16, which makes out an F16 buffer of the same shape.
func (p *Plan) AddMoEDownF16(act, downExps, counts, assignRows, assignSlots, out, offsets *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
	if ffn <= 0 || hidden <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid F16 MoE down dimensions")
	}
	if !MoEF16DType(dtype) {
		return fmt.Errorf("hip: F16 expert route does not decode dtype %s", dtype)
	}
	if ffn%MoEF16MinK() != 0 || hidden%128 != 0 {
		return fmt.Errorf("hip: F16 expert down needs K%%%d and N%%128 == 0, got %d->%d",
			MoEF16MinK(), ffn, hidden)
	}
	if err := p.check(act, downExps, counts, assignRows, assignSlots, out, offsets); err != nil {
		return err
	}
	if want := rows * used * ffn * 2; int64(act.bytes) < want {
		return fmt.Errorf("hip: F16 SwiGLU tile holds %d bytes, want %d", act.bytes, want)
	}
	outBytes := int64(4)
	if flags&MoEF16FlagOutF16 != 0 {
		outBytes = 2
	}
	if want := rows * used * hidden * outBytes; int64(out.bytes) < want {
		return fmt.Errorf("hip: F16 expert output holds %d bytes, want %d", out.bytes, want)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_DOWN_F16}
	op.buf[0] = act.ptr
	op.buf[1] = downExps.ptr
	op.buf[2] = counts.ptr
	op.buf[3] = assignRows.ptr
	op.buf[4] = assignSlots.ptr
	op.buf[5] = out.ptr
	op.buf[6] = offsets.ptr
	op.n[0] = C.uint64_t(ffn)
	op.n[1] = C.uint64_t(hidden)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.u[0] = C.uint32_t(dtype)
	op.flags = C.uint32_t(flags)
	return p.add(op)
}

// AddMoEDownMMQ appends the grouped expert down projections over the Q8_1
// SwiGLU tile with the int8 WMMA route. actQ8 holds the int8 digits of
// [rows*used, ffn] and actDS their float2 block scales; out is
// [rows*used, hidden]. The activation row of an assignment is its slot.
func (p *Plan) AddMoEDownMMQ(actQ8, actDS, downExps, counts, assignRows, assignSlots, out *Buffer, ffn, hidden, rows, experts, used, tileJ int64, dtype tensor.DType) error {
	return p.addMoEDownMMQ(actQ8, actDS, downExps, counts, assignRows, assignSlots, out, nil, nil, ffn, hidden, rows, experts, used, tileJ, dtype, 0)
}

// AddMoEDownMMQCompact consumes compact assignments with int8 WMMA.
func (p *Plan) AddMoEDownMMQCompact(actQ8, actDS, downExps, counts, assignRows, assignSlots, out *Buffer, offsets *Buffer, ffn, hidden, rows, experts, used, tileJ int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEDownMMQ(actQ8, actDS, downExps, counts, assignRows, assignSlots, out, offsets, nil, ffn, hidden, rows, experts, used, tileJ, dtype, 0)
}

// AddMoEDownMMQCompactTilesFlags consumes compact assignments and pre-built
// work-tile descriptors with optional ABI flags (MoEFlagCompactAct, MoEFlagOutBF16).
func (p *Plan) AddMoEDownMMQCompactTilesFlags(actQ8, actDS, downExps, counts, assignRows, assignSlots, out, offsets, tiles *Buffer, ffn, hidden, rows, experts, used, tileJ int64, dtype tensor.DType, flags uint32) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoEDownMMQ(actQ8, actDS, downExps, counts, assignRows, assignSlots, out, offsets, tiles, ffn, hidden, rows, experts, used, tileJ, dtype, C.uint32_t(flags))
}

func (p *Plan) addMoEDownMMQ(actQ8, actDS, downExps, counts, assignRows, assignSlots, out, offsets, tiles *Buffer, ffn, hidden, rows, experts, used, tileJ int64, dtype tensor.DType, flags C.uint32_t) error {
	if ffn <= 0 || hidden <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MMQ MoE down dimensions")
	}
	if !MoEMMQTile(tileJ) {
		return fmt.Errorf("hip: MMQ assignment tile %d is not a measured width", tileJ)
	}
	if err := checkMoEMMQWeight(dtype, ffn); err != nil {
		return err
	}
	if err := checkMoEMMQOutput(hidden); err != nil {
		return err
	}
	if err := p.check(actQ8, actDS, downExps, counts, assignRows, assignSlots, out); err != nil {
		return err
	}
	slots := rows * used
	if want := slots * ffn; int64(actQ8.bytes) < want {
		return fmt.Errorf("hip: MMQ down activation tile holds %d bytes, want %d", actQ8.bytes, want)
	}
	if want := slots * (ffn / 32) * 8; int64(actDS.bytes) < want {
		return fmt.Errorf("hip: MMQ down activation scales hold %d bytes, want %d", actDS.bytes, want)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_DOWN_MMQ, flags: flags}
	op.buf[0] = actQ8.ptr
	op.buf[1] = actDS.ptr
	op.buf[2] = downExps.ptr
	op.buf[3] = counts.ptr
	op.buf[4] = assignRows.ptr
	op.buf[5] = assignSlots.ptr
	op.buf[6] = out.ptr
	op.n[0] = C.uint64_t(ffn)
	op.n[1] = C.uint64_t(hidden)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(experts)
	op.n[4] = C.uint64_t(used)
	op.n[5] = C.uint64_t(tileJ)
	op.u[0] = C.uint32_t(dtype)
	if offsets != nil {
		op.buf[7] = offsets.ptr
	}
	if tiles != nil {
		op.buf[8] = tiles.ptr
	}
	return p.add(op)
}

// AddMoEReduceAdd appends weighted accumulation of per-slot expert outputs into
// the residual stream x. expertOut is [rows*used, hidden] and weights is
// [rows, used].
func (p *Plan) AddMoEReduceAdd(x, expertOut, weights *Buffer, hidden, rows, used int64) error {
	return p.AddMoEReduceAddMode(x, expertOut, weights, hidden, rows, used, false)
}

// AddMoEReduceAddMode writes the weighted expert sum, accumulating into x
// only when overwrite is false.
func (p *Plan) AddMoEReduceAddMode(x, expertOut, weights *Buffer, hidden, rows, used int64, overwrite bool) error {
	return p.AddMoEReduceSharedAddMode(x, expertOut, weights, nil, nil, nil, hidden, rows, used, overwrite, tensor.F32, 0)
}

// AddMoEReduceSharedAddMode writes the weighted expert sum and, when sharedOut
// is non-nil, fuses sigmoid(dot(sharedGate, sharedNorm[row])) * sharedOut[row]
// into the same pass. Passing MoEFlagOutBF16 in flags reads BF16 expertOut.
func (p *Plan) AddMoEReduceSharedAddMode(x, expertOut, weights, sharedOut, sharedGate, sharedNorm *Buffer, hidden, rows, used int64, overwrite bool, sharedGateDType tensor.DType, flags uint32) error {
	if hidden <= 0 || rows <= 0 || used <= 0 {
		return errors.New("hip: invalid MoE reduce dimensions")
	}
	if err := p.check(x, expertOut, weights); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_REDUCE_ADD, flags: C.uint32_t(flags)}
	op.buf[0] = x.ptr
	op.buf[1] = expertOut.ptr
	op.buf[2] = weights.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(rows)
	op.n[2] = C.uint64_t(used)
	if overwrite {
		op.u[0] = 1
	}
	if sharedOut != nil || sharedGate != nil || sharedNorm != nil {
		if sharedOut == nil || sharedGate == nil || sharedNorm == nil {
			return errors.New("hip: fused MoE reduce+shared requires sharedOut, sharedGate, and sharedNorm")
		}
		if err := p.check(sharedOut, sharedGate, sharedNorm); err != nil {
			return err
		}
		op.buf[3] = sharedOut.ptr
		op.buf[4] = sharedGate.ptr
		op.buf[5] = sharedNorm.ptr
		op.u[1] = C.uint32_t(sharedGateDType)
	}
	return p.add(op)
}

// AddMoESharedAdd appends the sigmoid-gated shared expert accumulation:
// x[row,i] += sigmoid(dot(gate, norm[row])) * src[row,i]. gate is the FP32
// [hidden] shared-expert gate vector.
func (p *Plan) AddMoESharedAdd(x, src, gate, norm *Buffer, hidden, rows int64) error {
	return p.AddMoESharedAddTyped(x, src, gate, norm, hidden, rows, tensor.F32)
}

// AddMoESharedAddTyped accepts a shared gate vector stored in F32 or BF16.
func (p *Plan) AddMoESharedAddTyped(x, src, gate, norm *Buffer, hidden, rows int64, dtype tensor.DType) error {
	if hidden <= 0 || rows <= 0 {
		return errors.New("hip: invalid MoE shared add dimensions")
	}
	if err := p.check(x, src, gate, norm); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_SHARED_ADD}
	op.buf[0] = x.ptr
	op.buf[1] = src.ptr
	op.buf[2] = gate.ptr
	op.buf[3] = norm.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(rows)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddMoEGateUpSelected appends the selected-expert gate and up projections:
// one block per (expert-FFN row, routing slot). ids is int32[rows*used] from
// AddMoERoute and act receives silu(gate)*up as [rows*used, ffn]. Both expert
// matrices must share dtype, which the kernel decodes with one instantiation.
func (p *Plan) AddMoEGateUpSelected(norm, ids, gateExps, upExps, act *Buffer, hidden, ffn, rows, used, experts int64, dtype tensor.DType) error {
	if hidden <= 0 || ffn <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE selected gate/up dimensions")
	}
	if err := checkMoEDType(dtype, hidden); err != nil {
		return err
	}
	if err := p.check(norm, ids, gateExps, upExps, act); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_GATE_UP_SELECTED}
	op.buf[0] = norm.ptr
	op.buf[1] = ids.ptr
	op.buf[2] = gateExps.ptr
	op.buf[3] = upExps.ptr
	op.buf[4] = act.ptr
	op.n[0] = C.uint64_t(hidden)
	op.n[1] = C.uint64_t(ffn)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(used)
	op.n[4] = C.uint64_t(experts)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddMoEDownSelected appends the selected-expert down projection. act is
// [rows*used, ffn] and out receives [rows*used, hidden].
func (p *Plan) AddMoEDownSelected(act, ids, downExps, out *Buffer, ffn, hidden, rows, used, experts int64, dtype tensor.DType) error {
	if ffn <= 0 || hidden <= 0 || rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE selected down dimensions")
	}
	if err := checkMoEDType(dtype, ffn); err != nil {
		return err
	}
	if err := p.check(act, ids, downExps, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_DOWN_SELECTED}
	op.buf[0] = act.ptr
	op.buf[1] = ids.ptr
	op.buf[2] = downExps.ptr
	op.buf[3] = out.ptr
	op.n[0] = C.uint64_t(ffn)
	op.n[1] = C.uint64_t(hidden)
	op.n[2] = C.uint64_t(rows)
	op.n[3] = C.uint64_t(used)
	op.n[4] = C.uint64_t(experts)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddMoEReduceHCCombineQ8Mode is AddMoEReduceHCCombineQ8At with the norm operand
// selected: stageRow keeps the updated residual row in LDS for the norm pass,
// and without it the pass re-reads the row the same workgroup just wrote.
func (p *Plan) AddMoEReduceHCCombineQ8Mode(residual, expertOut, weights, sharedOut, sharedGate, sharedNorm,
	inject, normWeight, injectW, injectOut, scales, qs, ds *Buffer, offsets [13]uint64,
	hidden, streams, rows, used int64, eps float32, sharedGateDType tensor.DType, expertF16, stageRow bool) error {
	if hidden <= 0 || streams != 4 || rows <= 0 || used <= 0 {
		return errors.New("hip: invalid fused MoE reduce + hyper-connection dimensions")
	}
	switch sharedGateDType {
	case tensor.F32, tensor.BF16:
	default:
		return fmt.Errorf("hip: fused MoE reduce + hyper-connection does not support a %s shared gate", sharedGateDType)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8}
	if expertF16 {
		op.flags = C.YUUKA_OP_FLAG_MOE_OUT_F16
	}
	op.n[0], op.n[1], op.n[2], op.n[3] = C.uint64_t(hidden), C.uint64_t(streams),
		C.uint64_t(rows), C.uint64_t(used)
	op.f[0] = C.float(eps)
	op.u[0] = C.uint32_t(sharedGateDType)
	if !stageRow {
		op.u[1] = 1
	}
	return p.addWithBuffers(op, offsets[:], residual, expertOut, weights, sharedOut,
		sharedGate, sharedNorm, inject, normWeight, injectW, injectOut, scales, qs, ds)
}
