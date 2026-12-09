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

// MaxHCNormQuantStageBytes bounds the LDS stage of the fused MoE reduce and
// hyper-connection combine. The kernel stages one updated [streams, hidden]
// FP32 residual row, so a row wider than this keeps the three separate passes.
// It mirrors kMaxCombineStageBytes in kernels/hip/ops/hc.hip.
const MaxHCNormQuantStageBytes = 56 * 1024

// AddMoEGateUpMMQCompactTilesFlags consumes compact assignments and pre-built
// work-tile descriptors with optional ABI flags (such as MoEFlagCompactAct).
func (p *Plan) AddMoEGateUpMMQCompactTilesFlags(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, tiles *Buffer, hidden, ffn, rows, experts, used, tileJ int64, dtype tensor.DType, flags uint32) error {
	if err := p.check(offsets, tiles); err != nil {
		return err
	}
	return p.addMoEGateUpMMQ(normQ8, normDS, gateExps, upExps, counts, assignRows, assignSlots, gateOut, upOut, offsets, tiles, hidden, ffn, rows, experts, used, tileJ, dtype, C.YUUKA_MOE_GATE_UP_MMQ_SPLIT, C.uint32_t(flags))
}

// AddHCReplicateAt copies each FP32 source row into every residual stream.
func (p *Plan) AddHCReplicateAt(src, dst *Buffer, srcOff, dstOff uint64, hidden, streams, rows int64) error {
	return p.addHC(C.YUUKA_OP_HC_REPLICATE, hidden, streams, rows, 0,
		[]uint64{srcOff, dstOff}, src, dst)
}

// AddHCNormAt applies independent RMSNorm per row and stream with
// stream-specific weights. Source and destination may be exactly the same range.
func (p *Plan) AddHCNormAt(src, weight, dst *Buffer, srcOff, weightOff, dstOff uint64, hidden, streams, rows int64, eps float32) error {
	return p.addHC(C.YUUKA_OP_HC_NORM, hidden, streams, rows, eps,
		[]uint64{srcOff, weightOff, dstOff}, src, weight, dst)
}

// AddHCNormBF16At writes the normalized row to FP32, BF16, or both. A nil dst
// requires bf16. When injectW and injectOut are both present, the kernel also
// accumulates the four-channel injection dot product from the exact FP32
// normalized registers. injectQ8 selects Q8_0 inject weights instead of BF16.
func (p *Plan) AddHCNormBF16At(src, weight, dst, bf16, injectW, injectOut *Buffer, offsets [6]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	var flags uint32
	if injectQ8 {
		flags = C.YUUKA_OP_FLAG_HC_INJECT_Q8
	}
	return p.addHCOptional(C.YUUKA_OP_HC_NORM, hidden, streams, rows, eps, flags, offsets[:],
		src, weight, dst, bf16, injectW, injectOut)
}

// AddHCWriteNormAt updates the residual and normalizes it. A nil norm requires
// bf16. When injectW and injectOut are both present, the kernel also
// accumulates the four-channel injection dot product for the normalized
// values that this sublayer produced. injectQ8 selects Q8_0 inject weights.
func (p *Plan) AddHCWriteNormAt(residual, subOut, inject, weight, norm, bf16, injectW, injectOut *Buffer, offsets [8]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	var flags uint32
	if injectQ8 {
		flags = C.YUUKA_OP_FLAG_HC_INJECT_Q8
	}
	return p.addHCOptional(C.YUUKA_OP_HC_WRITE_NORM, hidden, streams, rows, eps, flags, offsets[:],
		residual, subOut, inject, weight, norm, bf16, injectW, injectOut)
}

// AddHCNormScalesAt is AddHCNormBF16At without the FP32 norm matrix: the
// producer writes one FP32 scale per (row,stream) and keeps the BF16 norm for
// the down projection.
func (p *Plan) AddHCNormScalesAt(src, weight, bf16, scales, injectW, injectOut *Buffer, offsets [9]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	if bf16 == nil || scales == nil || injectW == nil || injectOut == nil {
		return errors.New("hip: reconstructed HC norm needs BF16 norm, scales, and fused injection")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_NORM}
	op.flags = C.YUUKA_OP_FLAG_HC_NORM_SCALES
	if injectQ8 {
		op.flags |= C.YUUKA_OP_FLAG_HC_INJECT_Q8
	}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	op.f[0] = C.float(eps)
	buffers := []*Buffer{src, weight, nil, bf16, injectW, injectOut, nil, nil, scales}
	for i, buf := range buffers {
		if buf == nil {
			continue
		}
		if err := p.check(buf); err != nil {
			return err
		}
		op.buf[i] = buf.ptr
		op.off[i] = C.uint64_t(offsets[i])
	}
	return p.add(op)
}

// AddHCNormQuantQ8At fuses the Q8_0 down projection's norm, injection, and Q8_1
// activation quantization. It computes one RMS scale per (row,stream), writes
// the int8 Q8_1 digits and float2 block scales of the normalized row, records
// the scales for the reconstructed up/mix, and writes the four injection gates.
// offsets holds the byte offsets of the seven buffers in the listed order; a
// row-tiled caller advances the per-row spans so a residual update and its
// consuming norm can run as one working-set-sized block. residual is
// [rows,streams,hidden] FP32, normWeight is [streams,hidden] FP32, injectW is
// [streams,streams*hidden] Q8_0, injectOut is [rows,streams] FP32, scales is
// [rows,streams] FP32, qs is [rows,streams*hidden] int8, and ds is
// [rows,streams*hidden/32] float2.
func (p *Plan) AddHCNormQuantQ8At(residual, normWeight, injectW, injectOut, scales, qs, ds *Buffer,
	offsets [7]uint64, hidden, streams, rows int64, eps float32) error {
	if hidden <= 0 || streams != 4 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection norm/quant dimensions")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_NORM_QUANT_Q8}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	op.f[0] = C.float(eps)
	return p.addWithBuffers(op, offsets[:], residual, normWeight, injectW, injectOut,
		scales, qs, ds)
}

// AddHCWriteNormScalesAt is AddHCWriteNormAt without the FP32 norm matrix: the
// producer writes one FP32 scale per (row,stream) to scales, keeps the BF16
// norm for the down projection, and fuses the injection. The matching consumer
// is AddHCUpReadMixReconAt.
func (p *Plan) AddHCWriteNormScalesAt(residual, subOut, inject, weight, bf16, scales, injectW, injectOut *Buffer, offsets [9]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	if bf16 == nil || scales == nil || injectW == nil || injectOut == nil {
		return errors.New("hip: reconstructed HC norm needs BF16 norm, scales, and fused injection")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_WRITE_NORM}
	op.flags = C.YUUKA_OP_FLAG_HC_NORM_SCALES
	if injectQ8 {
		op.flags |= C.YUUKA_OP_FLAG_HC_INJECT_Q8
	}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	op.f[0] = C.float(eps)
	buffers := []*Buffer{residual, subOut, inject, weight, nil, bf16, injectW, injectOut, scales}
	for i, buf := range buffers {
		if buf == nil {
			continue
		}
		if err := p.check(buf); err != nil {
			return err
		}
		op.buf[i] = buf.ptr
		op.off[i] = C.uint64_t(offsets[i])
	}
	return p.add(op)
}

// AddHCUpReadMixReconAt mixes the streams from a scale-only producer,
// reconstructing each lane's FP32 normalized value from the residual, the
// per-(row,stream) scale, and the stream norm weights. scratch stays unused on
// the direct route and is validated for the fallback only.
func (p *Plan) AddHCUpReadMixReconAt(weight, x, residual, scales, normWeight, dst, scratch *Buffer, offsets [8]uint64, rank, hidden, streams, rows int64) error {
	if rank <= 0 || hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection up/mix dimensions")
	}
	if residual == nil || scales == nil || normWeight == nil {
		return errors.New("hip: reconstructed HC up/mix needs residual, scales, and norm weights")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_UP_READ_MIX}
	op.flags = C.YUUKA_OP_FLAG_HC_NORM_SCALES
	op.n[0], op.n[1] = C.uint64_t(rank), C.uint64_t(hidden)
	op.n[2], op.n[3] = C.uint64_t(streams), C.uint64_t(rows)
	buffers := []*Buffer{weight, x, nil, dst, scratch, residual, scales, normWeight}
	for i, buf := range buffers {
		if buf == nil {
			continue
		}
		if err := p.check(buf); err != nil {
			return err
		}
		op.buf[i] = buf.ptr
		op.off[i] = C.uint64_t(offsets[i])
	}
	return p.add(op)
}

// AddHCUpReadMixAt projects packed BF16 input and mixes the normalized
// streams. normBF16 selects the BF16 normalized buffer from the norm output of
// the preceding fused HC norm. The caller supplies gate scratch for the
// unfused FP32 fallback.
func (p *Plan) AddHCUpReadMixAt(weight, x, norm, dst, scratch *Buffer, offsets [5]uint64, rank, hidden, streams, rows int64, normBF16 bool) error {
	if rank <= 0 || hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection up/mix dimensions")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_UP_READ_MIX}
	if normBF16 {
		op.flags = C.YUUKA_OP_FLAG_HC_NORM_BF16
	}
	op.n[0], op.n[1] = C.uint64_t(rank), C.uint64_t(hidden)
	op.n[2], op.n[3] = C.uint64_t(streams), C.uint64_t(rows)
	return p.addWithBuffers(op, offsets[:], weight, x, norm, dst, scratch)
}

// AddHCUpReadMixQ8At appends the prefill-only fused Q8_0/Q6_K up projection and
// read-mix. It reconstructs each stream lane from the residual, the
// per-(row,stream) norm scales, and the stream norm weights, so no FP32
// normalized matrix is materialized. offsets holds the byte offsets of the six
// buffers in the listed order; a row-tiled caller advances the per-row spans.
// out is [rows,hidden], x is the low-rank input [rows,rank], weight is
// [streams*hidden,rank], residual is [rows,streams,hidden], scales is
// [rows,streams], and normWeight is [streams,hidden]. dtype is the packed
// weight dtype and must be Q8_0 or Q6_K.
func (p *Plan) AddHCUpReadMixQ8At(out, x, weight, residual, scales, normWeight *Buffer,
	offsets [6]uint64, rank, hidden, streams, rows int64, dtype tensor.DType) error {
	if rank <= 0 || hidden <= 0 || streams != 4 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection Q8 up/mix dimensions")
	}
	switch dtype {
	case tensor.Q8_0, tensor.Q6_K:
	default:
		return fmt.Errorf("hip: hyper-connection Q8 up/mix does not support %s", dtype)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_UP_READ_MIX_Q8}
	op.n[0], op.n[1] = C.uint64_t(rank), C.uint64_t(hidden)
	op.n[2], op.n[3] = C.uint64_t(streams), C.uint64_t(rows)
	op.u[0] = C.uint32_t(dtype)
	return p.addWithBuffers(op, offsets[:], out, x, weight, residual, scales, normWeight)
}

// AddHCScaleSiLUAt scales a span and applies SiLU in place.
func (p *Plan) AddHCScaleSiLUAt(x *Buffer, offset uint64, elements int64, scale float32) error {
	return p.addHC(C.YUUKA_OP_HC_SCALE_SILU, elements, 1, 1, scale, []uint64{offset}, x)
}

// AddHCReadMixAt gates the normalized streams and averages them into one row.
func (p *Plan) AddHCReadMixAt(norm, gate, out *Buffer, normOff, gateOff, outOff uint64, hidden, streams, rows int64) error {
	return p.addHC(C.YUUKA_OP_HC_READ_MIX, hidden, streams, rows, 0,
		[]uint64{normOff, gateOff, outOff}, norm, gate, out)
}

// AddHCWriteCombineAt adds a gated sublayer output into each residual stream.
func (p *Plan) AddHCWriteCombineAt(residual, subOut, inject *Buffer, residualOff, subOff, injectOff uint64, hidden, streams, rows int64) error {
	return p.addHC(C.YUUKA_OP_HC_WRITE_COMBINE, hidden, streams, rows, 0,
		[]uint64{residualOff, subOff, injectOff}, residual, subOut, inject)
}

func (p *Plan) addHC(code C.uint32_t, hidden, streams, rows int64, value float32, offsets []uint64, buffers ...*Buffer) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection dimensions")
	}
	op := C.yuuka_op{code: code}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	op.f[0] = C.float(value)
	return p.addWithBuffers(op, offsets, buffers...)
}

// addHCOptional accepts nil buffers for the optional fused HC slots. Every
// non-nil buffer is checked and receives its byte offset at the same index.
func (p *Plan) addHCOptional(code C.uint32_t, hidden, streams, rows int64, value float32, flags uint32, offsets []uint64, buffers ...*Buffer) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection dimensions")
	}
	op := C.yuuka_op{code: code, flags: C.uint32_t(flags)}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	op.f[0] = C.float(value)
	for i, buf := range buffers {
		if buf == nil {
			continue
		}
		if err := p.check(buf); err != nil {
			return err
		}
		op.buf[i] = buf.ptr
		op.off[i] = C.uint64_t(offsets[i])
	}
	return p.add(op)
}
