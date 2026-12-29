//go:build hip && linux

package hip

/*
#cgo CFLAGS: -I${SRCDIR}/bridge
#include <stdlib.h>
#include "yuuka_hip.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/tensor"
)

// checkMoEDType is the expert-tensor form of checkGemvDType. The MoE kernels
// decode the IQ2/IQ3 codebooks as well, so this accepts a wider dtype set while
// keeping the same row-width check; every other kernel family keeps rejecting
// those dtypes.
func checkMoEDType(dtype tensor.DType, nIn int64) error {
	if !DTypeTraits(dtype).HIPMoE {
		return fmt.Errorf("%w: hip: MoE dtype %s is not supported", ErrUnsupported, dtype)
	}
	if _, err := dtype.RowBytes(nIn); err != nil {
		return fmt.Errorf("%w: hip: MoE shape: %w", ErrInvalidArgument, err)
	}
	return nil
}

// checkMoEQ8DType is the narrower rule of the Q8_1 expert route. It derives
// the codebook set and alignment from MoEDP4A traits (matching SelectMoEPrefillPath
// and C++ check_moe_iq_dtype) rather than a hand-written dtype list that can
// drift when a new dp4a codebook such as IQ2_XS is enabled.
func checkMoEQ8DType(dtype tensor.DType, width int64) error {
	traits := DTypeTraits(dtype)
	if !traits.MoEDP4A || traits.MoEDP4AKAlign <= 0 || traits.MoEDP4ANAlign <= 0 {
		return fmt.Errorf("%w: hip: Q8_1 expert route does not decode dtype %s", ErrUnsupported, dtype)
	}
	if width%traits.MoEDP4AKAlign != 0 || width%traits.MoEDP4ANAlign != 0 {
		return fmt.Errorf("%w: hip: Q8_1 expert width %d violates alignment K%%%d, N%%%d",
			ErrInvalidArgument, width, traits.MoEDP4AKAlign, traits.MoEDP4ANAlign)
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

// MoEF16TilesBytes returns the packed 16-byte-aligned byte size required for
// the F16 WMMA work-tile descriptor buffer for (rows, experts, used).
func MoEF16TilesBytes(rows, experts, used int64) (uint64, error) {
	if rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return 0, errors.New("hip: invalid F16 MoE work-tile dimensions")
	}
	var layout C.yuuka_moe_f16_tiles_layout
	if C.yuuka_moe_f16_tiles_compute_layout(C.uint64_t(rows), C.uint64_t(experts),
		C.uint64_t(used), &layout) == 0 {
		return 0, errors.New("hip: F16 MoE work-tile descriptor layout overflows")
	}
	return uint64(layout.total_bytes), nil
}

// MoEPaddedRows returns the maximum assignment entry count of 16-row-padded
// expert buckets for (rows, experts, used). It sizes the assignment buffers
// and compact F16 activation tile of the tiled route.
func MoEPaddedRows(rows, experts, used int64) (int64, error) {
	if rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return 0, errors.New("hip: invalid MoE padded bucket dimensions")
	}
	var out C.uint64_t
	if C.yuuka_moe_padded_rows(C.uint64_t(rows), C.uint64_t(experts),
		C.uint64_t(used), &out) == 0 || out > math.MaxInt64 {
		return 0, errors.New("hip: MoE padded bucket rows overflow")
	}
	return int64(out), nil
}

// AddMoERoute appends top-k expert selection and assignment binning. logits is
// [rows, experts]; ids and weights are [rows, used]. counts is [experts] and
// the three assignment buffers are [experts, rows*used].
func (p *Plan) AddMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights *Buffer, rows, experts, used int64) error {
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, nil, nil, nil, 0, rows, experts, used)
}

// AddMoERouteCompact packs the assignments into rows*used entries and writes expert offsets.
func (p *Plan) AddMoERouteCompact(logits, ids, weights, counts, assignRows, assignSlots, assignWeights *Buffer, offsets *Buffer, rows, experts, used int64) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, nil, nil, 0, rows, experts, used)
}

// AddMoERouteCompactFlags is AddMoERouteCompact with explicit ABI flags.
func (p *Plan) AddMoERouteCompactFlags(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets *Buffer, flags uint32, rows, experts, used int64) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, nil, nil, flags, rows, experts, used)
}

// AddMoERouteCompactTilesFlags packs compact assignments, emits pre-built
// work-tile descriptors into tiles, and applies explicit ABI flags.
func (p *Plan) AddMoERouteCompactTilesFlags(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, tiles *Buffer, flags uint32, rows, experts, used int64) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, tiles, nil, flags, rows, experts, used)
}

// AddMoERouteCompactF16Tiles packs 16-row-padded assignments and emits F16
// work-tile descriptors into tiles. The assignment buffers must hold
// MoEPaddedRows entries; flags may also include MoEFlagLegacyScatter.
func (p *Plan) AddMoERouteCompactF16Tiles(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, tiles *Buffer, flags uint32, rows, experts, used int64) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights,
		offsets, nil, tiles, flags|MoEFlagF16Tiles, rows, experts, used)
}

func (p *Plan) addMoERoute(logits, ids, weights, counts, assignRows, assignSlots, assignWeights, offsets, tiles, f16Tiles *Buffer, flags uint32, rows, experts, used int64) error {
	if rows <= 0 || experts <= 0 || used <= 0 || used > experts {
		return errors.New("hip: invalid MoE route dimensions")
	}
	if flags&MoEFlagF16Tiles != 0 && f16Tiles == nil {
		return errors.New("hip: F16 MoE work tiles require a descriptor buffer")
	}
	if flags&MoEFlagF16Tiles != 0 && tiles != nil {
		return errors.New("hip: F16 MoE work tiles cannot be combined with MMQ work tiles")
	}
	if err := p.check(logits, ids, weights, counts, assignRows, assignSlots, assignWeights); err != nil {
		return err
	}
	return p.AddOp(MoERouteSpec{
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Flags:   flags,
		Slots: [10]BufferSlot{
			{Buf: logits},
			{Buf: ids},
			{Buf: weights},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: assignWeights},
			{Buf: offsets},
			{Buf: tiles},
			{Buf: f16Tiles},
		},
	})
}

// AddMoERouteSelected appends the row-skipping selected router. It computes the
// same top-k ids and normalized weights as AddMoERoute, but the selected-expert
// kernels consume only those two buffers, so this form skips the expert counts
// and assignment bins. logits is [rows, experts], ids and weights are
// [rows*used]; each row is owned by one warp and at most one wave of slots.
func (p *Plan) AddMoERouteSelected(logits, ids, weights *Buffer, experts, used int64) error {
	return p.AddMoERouteSelectedRows(logits, ids, weights, 1, experts, used)
}

// AddMoERouteSelectedRows is AddMoERouteSelected for rows verify rows. The
// operation serves any positive row count with at most 1024 experts and 32
// slots.
func (p *Plan) AddMoERouteSelectedRows(logits, ids, weights *Buffer, rows, experts, used int64) error {
	if rows <= 0 || experts <= 0 || experts > 1024 || used <= 0 || used > experts || used > 32 {
		return errors.New("hip: invalid selected MoE route dimensions")
	}
	if err := p.check(logits, ids, weights); err != nil {
		return err
	}
	return p.AddOp(MoERouteSelectedSpec{
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Slots: [3]BufferSlot{
			{Buf: logits},
			{Buf: ids},
			{Buf: weights},
		},
	})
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
	return p.AddOp(MoEGateUpGroupedWSSpec{
		Hidden:  uint64(hidden),
		Ffn:     uint64(ffn),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Slots: [9]BufferSlot{
			{Buf: norm},
			{Buf: gateExps},
			{Buf: upExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: gateOut},
			{Buf: upOut},
			{Buf: offsets},
		},
	})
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
	return p.AddOp(MoEGateUpSpec{
		Hidden:  uint64(hidden),
		Ffn:     uint64(ffn),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Slots: [9]BufferSlot{
			{Buf: norm},
			{Buf: gateExps},
			{Buf: upExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: gateOut},
			{Buf: upOut},
			{Buf: offsets},
		},
	})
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
	return p.AddOp(MoEDownGroupedWSSpec{
		Ffn:     uint64(ffn),
		Hidden:  uint64(hidden),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Slots: [7]BufferSlot{
			{Buf: act},
			{Buf: downExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: out},
			{Buf: offsets},
		},
	})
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
	return p.AddOp(MoEDownSpec{
		Ffn:     uint64(ffn),
		Hidden:  uint64(hidden),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Slots: [7]BufferSlot{
			{Buf: act},
			{Buf: downExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: out},
			{Buf: offsets},
		},
	})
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
	return p.AddOp(MoEGateUpQ8Spec{
		Hidden:  uint64(hidden),
		Ffn:     uint64(ffn),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Slots: [10]BufferSlot{
			{Buf: normQ8},
			{Buf: normDS},
			{Buf: gateExps},
			{Buf: upExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: gateOut},
			{Buf: upOut},
			{Buf: offsets},
		},
	})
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
	return p.AddOp(MoEDownQ8Spec{
		Ffn:     uint64(ffn),
		Hidden:  uint64(hidden),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Slots: [8]BufferSlot{
			{Buf: actQ8},
			{Buf: actDS},
			{Buf: downExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: out},
			{Buf: offsets},
		},
	})
}

// AddMoEGateUpMMQCompactTilesFlags consumes compact assignments and pre-built
// work-tile descriptors with optional ABI flags and schedule (0 auto policy,
// 1 force direct-all, 2 force flat; fused paths ignore schedule).
func (p *Plan) AddMoEGateUpMMQCompactTilesFlags(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, tiles *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType, flags uint32, schedule int) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, tiles, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SPLIT, C.uint32_t(flags), schedule)
}

// checkMoEMMQWeight verifies the expert dtype and its K alignment.
func checkMoEMMQWeight(dtype tensor.DType, nIn int64) error {
	if !MoEMMQDType(dtype) {
		return fmt.Errorf("%w: hip: unsupported MMQ expert dtype %s", ErrUnsupported, dtype)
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
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, nil, nil, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SPLIT, 0, 0)
}

// AddMoEGateUpMMQCompact consumes compact assignments with int8 WMMA. schedule
// selects schedule table (0 auto measured policy, 1 direct-all, 2 flat).
func (p *Plan) AddMoEGateUpMMQCompact(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut *Buffer, offsets *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType, schedule int) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, nil, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SPLIT, 0, schedule)
}

// AddMoEGateUpSwiGLUQ8MMQCompact appends the compact bucket projections and
// writes SwiGLU directly to the caller's Q8_1 digit and scale buffers.
func (p *Plan) AddMoEGateUpSwiGLUQ8MMQCompact(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType) error {
	if err := p.check(offsets); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets, nil, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8, 0, 0)
}

// AddMoEGateUpSwiGLUQ8MMQCompactTilesFlags runs fused SwiGLU+Q8 gate/up using
// pre-built work-tile descriptors and optional ABI flags (such as MoEFlagCompactAct).
func (p *Plan) AddMoEGateUpSwiGLUQ8MMQCompactTilesFlags(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets, tiles *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType, flags uint32) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, actQ8, actDS, offsets, tiles, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8, C.uint32_t(flags), 0)
}

func (p *Plan) addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, out, outAux, offsets, tiles *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType, mode, flags C.uint32_t, schedule int) error {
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
	if schedule < 0 || schedule > 2 {
		return fmt.Errorf("hip: MMQ schedule override must be 0 (auto), 1 (direct-all), or 2 (flat), got %d", schedule)
	}
	directAll := false
	if mode != C.YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8 {
		switch schedule {
		case 0:
			directAll = SelectMoEMMQDirectAll(dtype, tileJ, rows, hidden, ffn)
		case 1:
			directAll = true
		}
	}
	if mode == C.YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8 &&
		(out.bytes/uint64(rows)/uint64(used) < uint64(ffn) ||
			outAux.bytes/uint64(rows)/uint64(used) < uint64(ffn/4)) {
		return errors.New("hip: fused MMQ activation digits or scales buffer is too small")
	}
	return p.AddOp(MoEGateUpMMQSpec{
		Hidden:     uint64(hidden),
		Ffn:        uint64(ffn),
		Rows:       uint64(rows),
		Experts:    uint64(experts),
		Used:       uint64(used),
		TileJ:      uint64(tileJ),
		Dtype:      dtype,
		GateUpMode: uint32(mode),
		DirectAll:  directAll,
		Flags:      uint32(flags),
		Slots: [11]BufferSlot{
			{Buf: normQ8},
			{Buf: normDS},
			{Buf: gateExps},
			{Buf: upExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: out},
			{Buf: outAux},
			{Buf: offsets},
			{Buf: tiles},
		},
	})
}

// AddMoEGateUpF16 appends the grouped gate/up expert projections over an F16
// activation tile with the F16 WMMA route. normF16 holds the F16 copy of
// [rows, hidden]; counts and assignments come from AddMoERoute with compact
// offsets, and out is the F16 SwiGLU tile [rows*used, ffn] in compact
// assignment order. Both expert matrices must share dtype. flags may contain
// MoEF16FlagReference; any other bit is rejected by the native validator.
func (p *Plan) AddMoEGateUpF16(normF16, gateExps, upExps, counts, assignRows, out, offsets *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
	return p.addMoEGateUpF16(normF16, gateExps, upExps, counts, assignRows, out, offsets, nil,
		hidden, ffn, rows, experts, used, dtype, flags)
}

// AddMoEGateUpF16Tiles appends the tiled F16 WMMA gate/up projection. The
// compact buckets are 16-row padded, tiles is the F16 work-tile descriptor
// buffer from AddMoERouteCompactF16Tiles, and out holds
// MoEPaddedRows(rows, experts, used) * ffn F16 values. flags may contain
// MoEF16FlagReference; MoEFlagF16Tiles is set by the method.
func (p *Plan) AddMoEGateUpF16Tiles(normF16, gateExps, upExps, counts, assignRows, out, offsets, tiles *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
	if tiles == nil {
		return errors.New("hip: F16 MoE gate/up tiles require a descriptor buffer")
	}
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoEGateUpF16(normF16, gateExps, upExps, counts, assignRows, out, offsets, tiles,
		hidden, ffn, rows, experts, used, dtype, flags|MoEFlagF16Tiles)
}

func (p *Plan) addMoEGateUpF16(normF16, gateExps, upExps, counts, assignRows, out, offsets, tiles *Buffer, hidden, ffn, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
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
	tiled := flags&MoEFlagF16Tiles != 0
	wide := flags&MoEF16FlagWide != 0
	if tiled && tiles == nil {
		return errors.New("hip: F16 MoE gate/up tiles require a descriptor buffer")
	}
	if tiled && flags&MoEF16FlagReference != 0 {
		return errors.New("hip: F16 MoE gate/up tiles and the LDS reference route are exclusive")
	}
	if wide && (!tiled || flags&MoEF16FlagReference != 0) {
		return errors.New("hip: F16 MoE gate/up wide route requires the tiled non-reference route")
	}
	if !tiled && tiles != nil {
		return errors.New("hip: F16 MoE gate/up descriptor buffer requires MoEFlagF16Tiles")
	}
	if err := p.check(normF16, gateExps, upExps, counts, assignRows, out, offsets); err != nil {
		return err
	}
	if tiled {
		if err := p.check(tiles); err != nil {
			return err
		}
	}
	if want := rows * hidden * 2; int64(normF16.bytes) < want {
		return fmt.Errorf("hip: F16 norm tile holds %d bytes, want %d", normF16.bytes, want)
	}
	bucketRows := rows * used
	if tiled {
		var err error
		bucketRows, err = MoEPaddedRows(rows, experts, used)
		if err != nil {
			return err
		}
	}
	if want := bucketRows * ffn * 2; int64(out.bytes) < want {
		return fmt.Errorf("hip: F16 SwiGLU tile holds %d bytes, want %d", out.bytes, want)
	}
	return p.AddOp(MoEGateUpF16Spec{
		Hidden:  uint64(hidden),
		Ffn:     uint64(ffn),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Flags:   flags,
		Slots: [8]BufferSlot{
			{Buf: normF16},
			{Buf: gateExps},
			{Buf: upExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: out},
			{Buf: offsets},
			{Buf: tiles},
		},
	})
}

// AddMoEDownF16 appends the grouped expert down projections over the F16
// SwiGLU tile with the F16 WMMA route. act holds the compact [rows*used, ffn]
// F16 rows; out is [rows*used, hidden] FP32 in (row, slot) order for the
// existing reduce-add. flags may contain MoEF16FlagReference and
// MoEF16FlagOutF16, which makes out an F16 buffer of the same shape.
func (p *Plan) AddMoEDownF16(act, downExps, counts, assignRows, assignSlots, out, offsets *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
	return p.addMoEDownF16(act, downExps, counts, assignRows, assignSlots, out, offsets, nil,
		ffn, hidden, rows, experts, used, dtype, flags)
}

// AddMoEDownF16Tiles appends the tiled F16 WMMA down projection. act holds the
// padded compact F16 SwiGLU rows, tiles is the F16 work-tile descriptor buffer
// from AddMoERouteCompactF16Tiles, and out keeps the (row, slot) output shape.
func (p *Plan) AddMoEDownF16Tiles(act, downExps, counts, assignRows, assignSlots, out, offsets, tiles *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
	if tiles == nil {
		return errors.New("hip: F16 MoE down tiles require a descriptor buffer")
	}
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoEDownF16(act, downExps, counts, assignRows, assignSlots, out, offsets, tiles,
		ffn, hidden, rows, experts, used, dtype, flags|MoEFlagF16Tiles)
}

func (p *Plan) addMoEDownF16(act, downExps, counts, assignRows, assignSlots, out, offsets, tiles *Buffer, ffn, hidden, rows, experts, used int64, dtype tensor.DType, flags uint32) error {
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
	tiled := flags&MoEFlagF16Tiles != 0
	wide := flags&MoEF16FlagWide != 0
	if tiled && tiles == nil {
		return errors.New("hip: F16 MoE down tiles require a descriptor buffer")
	}
	if tiled && flags&MoEF16FlagReference != 0 {
		return errors.New("hip: F16 MoE down tiles and the LDS reference route are exclusive")
	}
	if wide && (!tiled || flags&MoEF16FlagReference != 0) {
		return errors.New("hip: F16 MoE down wide route requires the tiled non-reference route")
	}
	if wide && hidden%256 != 0 {
		return errors.New("hip: F16 MoE down wide route requires a 256-aligned hidden width")
	}
	if !tiled && tiles != nil {
		return errors.New("hip: F16 MoE down descriptor buffer requires MoEFlagF16Tiles")
	}
	if err := p.check(act, downExps, counts, assignRows, assignSlots, out, offsets); err != nil {
		return err
	}
	if tiled {
		if err := p.check(tiles); err != nil {
			return err
		}
	}
	bucketRows := rows * used
	if tiled {
		var err error
		bucketRows, err = MoEPaddedRows(rows, experts, used)
		if err != nil {
			return err
		}
	}
	if want := bucketRows * ffn * 2; int64(act.bytes) < want {
		return fmt.Errorf("hip: F16 SwiGLU tile holds %d bytes, want %d", act.bytes, want)
	}
	outBytes := int64(4)
	if flags&MoEF16FlagOutF16 != 0 {
		outBytes = 2
	}
	if want := rows * used * hidden * outBytes; int64(out.bytes) < want {
		return fmt.Errorf("hip: F16 expert output holds %d bytes, want %d", out.bytes, want)
	}
	return p.AddOp(MoEDownF16Spec{
		Ffn:     uint64(ffn),
		Hidden:  uint64(hidden),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		Dtype:   dtype,
		Flags:   flags,
		Slots: [8]BufferSlot{
			{Buf: act},
			{Buf: downExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: out},
			{Buf: offsets},
			{Buf: tiles},
		},
	})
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
	return p.AddOp(MoEDownMMQSpec{
		Ffn:     uint64(ffn),
		Hidden:  uint64(hidden),
		Rows:    uint64(rows),
		Experts: uint64(experts),
		Used:    uint64(used),
		TileJ:   uint64(tileJ),
		Dtype:   dtype,
		Flags:   uint32(flags),
		Slots: [9]BufferSlot{
			{Buf: actQ8},
			{Buf: actDS},
			{Buf: downExps},
			{Buf: counts},
			{Buf: assignRows},
			{Buf: assignSlots},
			{Buf: out},
			{Buf: offsets},
			{Buf: tiles},
		},
	})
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
	spec := MoEReduceAddSpec{
		Hidden: uint64(hidden),
		Rows:   uint64(rows),
		Used:   uint64(used),
		Flags:  flags,
		Slots: [6]BufferSlot{
			{Buf: x},
			{Buf: expertOut},
			{Buf: weights},
			{Buf: sharedOut},
			{Buf: sharedGate},
			{Buf: sharedNorm},
		},
	}
	if overwrite {
		spec.Mode = 1
	}
	if sharedOut != nil || sharedGate != nil || sharedNorm != nil {
		if sharedOut == nil || sharedGate == nil || sharedNorm == nil {
			return errors.New("hip: fused MoE reduce+shared requires sharedOut, sharedGate, and sharedNorm")
		}
		if err := p.check(sharedOut, sharedGate, sharedNorm); err != nil {
			return err
		}
		spec.SharedGateDtype = sharedGateDType
	}
	return p.AddOp(spec)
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
	return p.AddOp(MoESharedAddSpec{
		Hidden:    uint64(hidden),
		Rows:      uint64(rows),
		GateDtype: dtype,
		Slots: [4]BufferSlot{
			{Buf: x},
			{Buf: src},
			{Buf: gate},
			{Buf: norm},
		},
	})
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
	return p.AddOp(MoEGateUpSelectedSpec{
		Hidden:  uint64(hidden),
		Ffn:     uint64(ffn),
		Rows:    uint64(rows),
		Used:    uint64(used),
		Experts: uint64(experts),
		Dtype:   dtype,
		Slots: [5]BufferSlot{
			{Buf: norm},
			{Buf: ids},
			{Buf: gateExps},
			{Buf: upExps},
			{Buf: act},
		},
	})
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
	return p.AddOp(MoEDownSelectedSpec{
		Ffn:     uint64(ffn),
		Hidden:  uint64(hidden),
		Rows:    uint64(rows),
		Used:    uint64(used),
		Experts: uint64(experts),
		Dtype:   dtype,
		Slots: [4]BufferSlot{
			{Buf: act},
			{Buf: ids},
			{Buf: downExps},
			{Buf: out},
		},
	})
}

// MoEExpertRowFormat selects the expert down-row storage read by the fused
// MOE_REDUCE_HC_COMBINE_Q8 pass.
type MoEExpertRowFormat uint32

const (
	// MoEExpertRowF32 reads FP32 expert rows.
	MoEExpertRowF32 MoEExpertRowFormat = 0
	// MoEExpertRowF16 reads F16 expert rows (YUUKA_OP_FLAG_MOE_OUT_F16).
	MoEExpertRowF16 MoEExpertRowFormat = 1
)

// MoEReduceHCCombineArgs describes the fused routed-expert reduce + gated
// shared expert + HC residual update + next mixer norm/Q8/injection pass with
// one named BufferSlot per operand (13 slots, no positional offsets array).
// Residual is updated in place; ExpertOut, Weights, SharedOut, SharedGate,
// SharedNorm, Inject, NormWeight, InjectW feed the pass; InjectOut, Scales, QS,
// DS receive outputs (when Layout is Q8TiledLayout, QS receives tiled bytes
// and DS is validated but not written). ExpertFormat, Layout, and Stage
// replace the former expertF16/tiled/stageRow boolean combinations.
type MoEReduceHCCombineArgs struct {
	Residual, ExpertOut, Weights      BufferSlot
	SharedOut, SharedGate, SharedNorm BufferSlot
	Inject, NormWeight, InjectW       BufferSlot
	InjectOut, Scales, QS, DS         BufferSlot
	Hidden, Streams, Rows, Used       int64
	Eps                               float32
	SharedGateDType, InjectDType      tensor.DType
	ExpertFormat                      MoEExpertRowFormat
	Layout                            Q8ActivationLayout
	Stage                             HCRestageMode
}

// AddMoEReduceHCCombineQ8 appends the fused MoE reduce + hyper-connection
// combine pass described by a. It is bit-identical to the three passes it
// replaces. C++ yuuka_plan_add performs full span/alignment validation.
func (p *Plan) AddMoEReduceHCCombineQ8(a MoEReduceHCCombineArgs) error {
	if a.Hidden <= 0 || a.Streams != 4 || a.Rows <= 0 || a.Used <= 0 {
		return fmt.Errorf("%w: hip: invalid fused MoE reduce + hyper-connection dimensions", ErrInvalidArgument)
	}
	switch a.ExpertFormat {
	case MoEExpertRowF32, MoEExpertRowF16:
	default:
		return fmt.Errorf("%w: hip: unknown MoE expert row format %d", ErrInvalidArgument, a.ExpertFormat)
	}
	switch a.Layout {
	case Q8RowMajorLayout, Q8TiledLayout:
	default:
		return fmt.Errorf("%w: hip: unknown Q8 activation layout %d", ErrInvalidArgument, a.Layout)
	}
	if a.Stage != HCStageRowLDS && a.Stage != HCReReadRow {
		return fmt.Errorf("%w: hip: unknown HC restage mode %d", ErrInvalidArgument, a.Stage)
	}
	switch a.SharedGateDType {
	case tensor.F32, tensor.BF16:
	default:
		return fmt.Errorf("%w: hip: fused MoE reduce + hyper-connection does not support a %s shared gate",
			ErrUnsupported, a.SharedGateDType)
	}
	switch a.InjectDType {
	case tensor.Q8_0, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K:
	default:
		return fmt.Errorf("%w: hip: fused MoE reduce + hyper-connection does not support a %s injection weight",
			ErrUnsupported, a.InjectDType)
	}
	if a.Layout == Q8TiledLayout {
		need, err := Q8TiledLayoutBytes(a.Rows, a.Hidden*a.Streams)
		if err != nil {
			return err
		}
		if a.QS.Off%16 != 0 || a.QS.Off > a.QS.Buf.bytes || need > a.QS.Buf.bytes-a.QS.Off {
			return fmt.Errorf("%w: hip: fused MoE reduce/combine tiled Q8 buffer is too small or misaligned",
				ErrInvalidArgument)
		}
	}
	var flags uint32
	if a.ExpertFormat == MoEExpertRowF16 {
		flags |= MoEF16FlagOutF16
	}
	if a.Layout == Q8TiledLayout {
		flags |= QuantFlagQ8TiledOut
	}
	return p.AddOp(MoEReduceHCCombineQ8Spec{
		Hidden:          uint64(a.Hidden),
		Streams:         uint64(a.Streams),
		Rows:            uint64(a.Rows),
		Used:            uint64(a.Used),
		SharedGateDtype: a.SharedGateDType,
		RestageMode:     uint32(a.Stage),
		InjectDtype:     a.InjectDType,
		Eps:             a.Eps,
		Flags:           flags,
		Slots: [13]BufferSlot{
			a.Residual,
			a.ExpertOut,
			a.Weights,
			a.SharedOut,
			a.SharedGate,
			a.SharedNorm,
			a.Inject,
			a.NormWeight,
			a.InjectW,
			a.InjectOut,
			a.Scales,
			a.QS,
			a.DS,
		},
	})
}
