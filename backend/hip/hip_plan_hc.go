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

// MaxHCNormQuantStageBytes bounds the LDS stage of the fused MoE reduce and
// hyper-connection combine. The kernel stages one updated [streams, hidden]
// FP32 residual row, so a row wider than this keeps the three separate passes.
// It mirrors kMaxCombineStageBytes in kernels/hip/ops/hc.hip.
const MaxHCNormQuantStageBytes = 56 * 1024

// AddHCReplicateAt copies each FP32 source row into every residual stream.
func (p *Plan) AddHCReplicateAt(src, dst *Buffer, srcOff, dstOff uint64, hidden, streams, rows int64) error {
	return p.addHCNoValue(C.YUUKA_OP_HC_REPLICATE, hidden, streams, rows,
		[]uint64{srcOff, dstOff}, src, dst)
}

// AddHCConcatAt packs en [rows,hidden] and hn [rows,streams,hidden] into out
// [rows*streams,2*hidden] for the batched MTP draft projection.
func (p *Plan) AddHCConcatAt(en, hn, out *Buffer, enOff, hnOff, outOff uint64, hidden, streams, rows int64) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection concat dimensions")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_CONCAT}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	return p.addWithBuffers(op, []uint64{enOff, hnOff, outOff}, en, hn, out)
}

// AddPackedHCDownBF16 appends the gfx1151 10240-by-320 projection using the
// prepacked weight operand layout, BF16 activations, and FP32 output and scratch.
func (p *Plan) AddPackedHCDownBF16(w, x16, scratch, out *Buffer, batch int64) error {
	return p.addGemmBlasTypedAt(w, 0, x16, scratch, out, 0, 10240, 320, batch,
		tensor.BF16, C.YUUKA_GEMM_PATH_BF16_HC_PACKED, C.YUUKA_OP_FLAG_BF16_SCRATCH)
}

// AddPackedHCDownBF16FromNorm appends the 512-row packed HC down projection.
// The plan marks the preceding HC norm to write a packed activation into x16.
// Only this GEMM may consume that activation before x16 is overwritten.
func (p *Plan) AddPackedHCDownBF16FromNorm(w, x16, scratch, out *Buffer) error {
	return p.addGemmBlasTypedAt(w, 0, x16, scratch, out, 0, 10240, 320, 512,
		tensor.BF16, C.YUUKA_GEMM_PATH_BF16_HC_PACKED, C.YUUKA_OP_FLAG_BF16_SCRATCH|C.YUUKA_OP_FLAG_HC_PACKED_INPUT)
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

// AddHCNormQuantQ8TypedAt fuses the int8 down projection's norm, injection,
// and Q8_1 activation quantization with an explicit injection weight dtype.
// It accepts Q8_0 and the K-quant Q4_K/Q5_K/Q6_K layouts so a mixed
// checkpoint's non-Q8_0 hyper-connection outlier layer keeps the fused path.
func (p *Plan) AddHCNormQuantQ8TypedAt(residual, normWeight, injectW, injectOut, scales, qs, ds *Buffer,
	offsets [7]uint64, hidden, streams, rows int64, eps float32, injectDType tensor.DType) error {
	return p.addHCNormQuantQ8TypedAt(residual, normWeight, injectW, injectOut, scales, qs, ds,
		offsets, hidden, streams, rows, eps, injectDType, false)
}

// AddHCNormQuantQ8TiledAt is AddHCNormQuantQ8TypedAt with the tiled Q8
// activation destination instead of row-major Q8_1 digits and block scales. qs must hold
// Q8TiledLayoutBytes(rows, hidden*streams); ds is validated but not written.
func (p *Plan) AddHCNormQuantQ8TiledAt(residual, normWeight, injectW, injectOut, scales, qs, ds *Buffer,
	offsets [7]uint64, hidden, streams, rows int64, eps float32, injectDType tensor.DType) error {
	return p.addHCNormQuantQ8TypedAt(residual, normWeight, injectW, injectOut, scales, qs, ds,
		offsets, hidden, streams, rows, eps, injectDType, true)
}

func (p *Plan) addHCNormQuantQ8TypedAt(residual, normWeight, injectW, injectOut, scales, qs, ds *Buffer,
	offsets [7]uint64, hidden, streams, rows int64, eps float32, injectDType tensor.DType,
	tiled bool) error {
	if hidden <= 0 || streams != 4 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection norm/quant dimensions")
	}
	switch injectDType {
	case tensor.Q8_0, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K:
	default:
		return fmt.Errorf("hip: hyper-connection norm/quant does not support %s inject weights", injectDType)
	}
	if err := p.check(residual, normWeight, injectW, injectOut, scales, qs, ds); err != nil {
		return err
	}
	if tiled {
		need, err := Q8TiledLayoutBytes(rows, int64(hidden*streams))
		if err != nil {
			return err
		}
		if offsets[5]%16 != 0 || offsets[5] > qs.bytes || need > qs.bytes-offsets[5] {
			return errors.New("hip: HC norm/quant tiled Q8 buffer is too small or misaligned")
		}
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_NORM_QUANT_Q8}
	if tiled {
		op.flags = C.uint32_t(QuantFlagQ8TiledOut)
	}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	op.u[0] = C.uint32_t(injectDType)
	op.f[0] = C.float(eps)
	return p.addWithBuffers(op, offsets[:], residual, normWeight, injectW, injectOut,
		scales, qs, ds)
}

// Q8ActivationLayout selects the Q8 activation destination layout of fused
// norm/quant and MoE reduce/combine operators.
type Q8ActivationLayout uint32

const (
	// Q8RowMajorLayout writes row-major Q8_1 digits and FP32 scales.
	Q8RowMajorLayout Q8ActivationLayout = 0
	// Q8TiledLayout writes the 576-byte tiled Q8 activation layout into QS;
	// DS is still validated for row-major size but not written.
	Q8TiledLayout Q8ActivationLayout = 1
)

// HCRestageMode selects how the fused norm pass obtains the updated residual
// row after the HC write/combine stage.
type HCRestageMode uint32

const (
	// HCStageRowLDS keeps the updated residual row in LDS for the norm pass.
	HCStageRowLDS HCRestageMode = 0
	// HCReReadRow re-reads the residual row the workgroup just wrote.
	HCReReadRow HCRestageMode = 1
)

// HCWriteNormQuantArgs describes the fused HC_WRITE_COMBINE + HC_NORM_QUANT_Q8
// prefill operation with one named BufferSlot per operand (no positional
// offset array). Residual is [rows,streams,hidden] FP32 updated in place;
// SubOut is the [rows,hidden] sublayer output; Inject is the [rows,streams]
// gate of the sublayer being added; NormWeight is the next [streams,hidden]
// norm; InjectW is the next injection matrix in InjectDType; InjectOut,
// Scales, QS, and DS receive the HC_NORM_QUANT_Q8 outputs. Layout and Stage
// enums express the Q8 destination layout and LDS restage choice. Outputs are
// bit-identical to the split HC_WRITE_COMBINE + HC_NORM_QUANT_Q8 sequence.
type HCWriteNormQuantArgs struct {
	Residual, SubOut, Inject  BufferSlot
	NormWeight, InjectW       BufferSlot
	InjectOut, Scales, QS, DS BufferSlot
	Hidden, Streams, Rows     int64
	Eps                       float32
	InjectDType               tensor.DType
	Layout                    Q8ActivationLayout
	Stage                     HCRestageMode
}

// AddHCWriteNormQuantQ8 appends the fused HC write/combine + norm/quant Q8 pass
// described by a. C++ yuuka_plan_add performs full span/alignment validation.
func (p *Plan) AddHCWriteNormQuantQ8(a HCWriteNormQuantArgs) error {
	if a.Hidden <= 0 || a.Streams != 4 || a.Rows <= 0 || a.Hidden%4 != 0 {
		return fmt.Errorf("%w: hip: invalid HC write/norm/quant Q8 dimensions", ErrInvalidArgument)
	}
	switch a.Layout {
	case Q8RowMajorLayout, Q8TiledLayout:
	default:
		return fmt.Errorf("%w: hip: unknown Q8 activation layout %d", ErrInvalidArgument, a.Layout)
	}
	if a.Stage != HCStageRowLDS && a.Stage != HCReReadRow {
		return fmt.Errorf("%w: hip: unknown HC restage mode %d", ErrInvalidArgument, a.Stage)
	}
	switch a.InjectDType {
	case tensor.Q8_0, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K:
	default:
		return fmt.Errorf("%w: hip: HC write/norm/quant Q8 does not support %s inject weights",
			ErrUnsupported, a.InjectDType)
	}
	tiled := a.Layout == Q8TiledLayout
	if tiled {
		need, err := Q8TiledLayoutBytes(a.Rows, a.Hidden*a.Streams)
		if err != nil {
			return err
		}
		if a.QS.Off%16 != 0 || a.QS.Off > a.QS.Buf.bytes || need > a.QS.Buf.bytes-a.QS.Off {
			return fmt.Errorf("%w: hip: HC write/norm/quant tiled Q8 buffer is too small or misaligned",
				ErrInvalidArgument)
		}
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_WRITE_NORM_QUANT_Q8}
	if tiled {
		op.flags = C.uint32_t(QuantFlagQ8TiledOut)
	}
	return p.addBufferSlots(op,
		[]uint64{uint64(a.Hidden), uint64(a.Streams), uint64(a.Rows)},
		[]uint32{uint32(a.InjectDType), uint32(a.Stage)},
		[]float32{a.Eps},
		a.Residual, a.SubOut, a.Inject, a.NormWeight, a.InjectW,
		a.InjectOut, a.Scales, a.QS, a.DS)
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

// HCMixInputMode selects how HC_UP_READ_MIX_Q8 consumes its low-rank input.
type HCMixInputMode uint32

const (
	// HCMixInputReady reads the low-rank rows ready for F16 conversion.
	HCMixInputReady HCMixInputMode = 0
	// HCMixInputScaledSilu reads raw FP32 rows and applies the HC_SCALE_SILU
	// expression with the supplied scale in the input stage before the F16
	// conversion, replacing the standalone HC_SCALE_SILU pass.
	HCMixInputScaledSilu HCMixInputMode = HCMixInputMode(C.YUUKA_HC_MIX_INPUT_SCALED_SILU)
)

// HCUpReadMixInput selects the low-rank input format and input-stage transform
// of HC_UP_READ_MIX_Q8. It replaces the mutually incompatible (inputF16,
// inputMode) boolean/enum pair.
type HCUpReadMixInput uint32

const (
	// HCUpMixInputFP32 reads ready FP32 low-rank rows.
	HCUpMixInputFP32 HCUpReadMixInput = iota
	// HCUpMixInputF16 reads F16 low-rank rows (X slot needs 16-byte alignment).
	HCUpMixInputF16
	// HCUpMixInputFP32ScaledSilu reads raw FP32 rows and applies scaled SiLU
	// with HCUpReadMixArgs.Scale in the input stage before F16 conversion.
	HCUpMixInputFP32ScaledSilu
)

// HCUpReadMixArgs describes the prefill fused up projection and read-mix that
// reconstructs each stream lane from residual, per-(row,stream) norm scales,
// and stream norm weights without materializing an FP32 normalized matrix.
// One BufferSlot per operand replaces positional offsets. Out is [rows,hidden],
// X is [rows,rank], Weight is [streams*hidden,rank], Residual is
// [rows,streams,hidden], Scales is [rows,streams], and NormWeight is
// [streams,hidden]. Variant selects the production staged or legacy epilogue
// (op.route). F16 input and fused scaled-SiLU are mutually exclusive by type.
type HCUpReadMixArgs struct {
	Out, X, Weight, Residual, Scales, NormWeight BufferSlot
	Rank, Hidden, Streams, Rows                  int64
	DType                                        tensor.DType
	Variant                                      HCMixVariant
	Input                                        HCUpReadMixInput
	// Scale is the finite multiplier used only by HCUpMixInputFP32ScaledSilu.
	Scale float32
}

// AddHCUpReadMixQ8 appends the fused HC up/read-mix described by a.
func (p *Plan) AddHCUpReadMixQ8(a HCUpReadMixArgs) error {
	if a.Rank <= 0 || a.Hidden <= 0 || a.Streams != 4 || a.Rows <= 0 {
		return fmt.Errorf("%w: hip: invalid hyper-connection Q8 up/mix dimensions", ErrInvalidArgument)
	}
	switch a.DType {
	case tensor.Q8_0, tensor.Q6_K, tensor.Q4_K, tensor.Q5_K:
	default:
		return fmt.Errorf("%w: hip: hyper-connection Q8 up/mix does not support %s", ErrUnsupported, a.DType)
	}
	if align := DTypeTraits(a.DType).DenseKAlign; align <= 0 || a.Rank%align != 0 {
		return fmt.Errorf("%w: hip: hyper-connection Q8 up/mix rank %d violates K alignment %d",
			ErrInvalidArgument, a.Rank, align)
	}
	switch a.Variant {
	case HCMixDefault, HCMixLegacy:
	default:
		return fmt.Errorf("%w: hip: unknown hyper-connection Q8 up/mix variant %d", ErrInvalidArgument, a.Variant)
	}
	var inputF16 bool
	var inputMode HCMixInputMode
	switch a.Input {
	case HCUpMixInputFP32:
		inputMode = HCMixInputReady
	case HCUpMixInputF16:
		inputF16 = true
		inputMode = HCMixInputReady
	case HCUpMixInputFP32ScaledSilu:
		inputMode = HCMixInputScaledSilu
	default:
		return fmt.Errorf("%w: hip: unknown hyper-connection Q8 up/mix input %d", ErrInvalidArgument, a.Input)
	}
	if inputMode == HCMixInputScaledSilu && (math.IsNaN(float64(a.Scale)) || math.IsInf(float64(a.Scale), 0)) {
		return fmt.Errorf("%w: hip: hyper-connection Q8 up/mix scaled-SiLU needs a finite scale", ErrInvalidArgument)
	}
	if inputF16 {
		xb := a.X.Buf.bytes
		if a.X.Off%16 != 0 || a.X.Off > xb || uint64(a.Rows)*uint64(a.Rank)*2 > xb-a.X.Off {
			return fmt.Errorf("%w: hip: hyper-connection F16 Q8 up/mix input buffer is too small or misaligned",
				ErrInvalidArgument)
		}
	}
	op := C.yuuka_op{code: C.YUUKA_OP_HC_UP_READ_MIX_Q8}
	if inputF16 {
		op.flags = C.uint32_t(HCFlagInputF16)
	}
	op.route = C.uint32_t(a.Variant)
	f0 := float32(0)
	if inputMode == HCMixInputScaledSilu {
		f0 = a.Scale
	}
	return p.addBufferSlots(op,
		[]uint64{uint64(a.Rank), uint64(a.Hidden), uint64(a.Streams), uint64(a.Rows)},
		[]uint32{uint32(a.DType), uint32(inputMode)},
		[]float32{f0},
		a.Out, a.X, a.Weight, a.Residual, a.Scales, a.NormWeight)
}

// AddHCScaleSiLUAt scales a span and applies SiLU in place.
func (p *Plan) AddHCScaleSiLUAt(x *Buffer, offset uint64, elements int64, scale float32) error {
	return p.addHC(C.YUUKA_OP_HC_SCALE_SILU, elements, 1, 1, scale, []uint64{offset}, x)
}

// AddHCReadMixAt gates the normalized streams and averages them into one row.
func (p *Plan) AddHCReadMixAt(norm, gate, out *Buffer, normOff, gateOff, outOff uint64, hidden, streams, rows int64) error {
	return p.addHCNoValue(C.YUUKA_OP_HC_READ_MIX, hidden, streams, rows,
		[]uint64{normOff, gateOff, outOff}, norm, gate, out)
}

// AddHCWriteCombineAt adds a gated sublayer output into each residual stream.
func (p *Plan) AddHCWriteCombineAt(residual, subOut, inject *Buffer, residualOff, subOff, injectOff uint64, hidden, streams, rows int64) error {
	return p.addHCNoValue(C.YUUKA_OP_HC_WRITE_COMBINE, hidden, streams, rows,
		[]uint64{residualOff, subOff, injectOff}, residual, subOut, inject)
}

func (p *Plan) addHC(code C.uint32_t, hidden, streams, rows int64, value float32, offsets []uint64, buffers ...*Buffer) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection dimensions")
	}
	if err := p.check(buffers...); err != nil {
		return err
	}
	op := C.yuuka_op{code: code}
	if err := setOpFields(&op, []uint64{uint64(hidden), uint64(streams), uint64(rows)},
		nil, []float32{value}, offsets, buffers...); err != nil {
		return err
	}
	return p.add(op)
}

// addHCNoValue is addHC for the hyper-connection opcodes whose schema row
// declares no f[] field: writing one would be a position the schema does not
// declare. The two helpers keep their slice literals so the builder gate can
// resolve what each of them writes.
func (p *Plan) addHCNoValue(code C.uint32_t, hidden, streams, rows int64, offsets []uint64, buffers ...*Buffer) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection dimensions")
	}
	if err := p.check(buffers...); err != nil {
		return err
	}
	op := C.yuuka_op{code: code}
	if err := setOpFields(&op, []uint64{uint64(hidden), uint64(streams), uint64(rows)},
		nil, nil, offsets, buffers...); err != nil {
		return err
	}
	return p.add(op)
}

// addHCOptional accepts nil buffers for the optional fused HC slots. Every
// non-nil buffer is checked and receives its byte offset at the same index.
func (p *Plan) addHCOptional(code C.uint32_t, hidden, streams, rows int64, value float32, flags uint32, offsets []uint64, buffers ...*Buffer) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection dimensions")
	}
	for _, buf := range buffers {
		if buf == nil {
			continue
		}
		if err := p.check(buf); err != nil {
			return err
		}
	}
	op := C.yuuka_op{code: code, flags: C.uint32_t(flags)}
	if err := setOpFields(&op, []uint64{uint64(hidden), uint64(streams), uint64(rows)},
		nil, []float32{value}, offsets, buffers...); err != nil {
		return err
	}
	return p.add(op)
}
