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

// checkHCDims keeps the hyper-connection dimension rule the shared addHC
// helpers used to apply before they built an operation.
func checkHCDims(hidden, streams, rows int64) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection dimensions")
	}
	return nil
}

// AddHCReplicateAt copies each FP32 source row into every residual stream.
func (p *Plan) AddHCReplicateAt(src, dst *Buffer, srcOff, dstOff uint64, hidden, streams, rows int64) error {
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	return p.AddOp(HCReplicateSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Slots: [2]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: dst, Off: dstOff},
		},
	})
}

// AddHCConcatAt packs en [rows,hidden] and hn [rows,streams,hidden] into out
// [rows*streams,2*hidden] for the batched MTP draft projection.
func (p *Plan) AddHCConcatAt(en, hn, out *Buffer, enOff, hnOff, outOff uint64, hidden, streams, rows int64) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection concat dimensions")
	}
	return p.AddOp(HCConcatSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Slots: [3]BufferSlot{
			{Buf: en, Off: enOff},
			{Buf: hn, Off: hnOff},
			{Buf: out, Off: outOff},
		},
	})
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
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	return p.AddOp(HCNormSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Eps:     eps,
		Slots: [9]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: weight, Off: weightOff},
			{Buf: dst, Off: dstOff},
		},
	})
}

// AddHCNormBF16At writes the normalized row to FP32, BF16, or both. A nil dst
// requires bf16. When injectW and injectOut are both present, the kernel also
// accumulates the four-channel injection dot product from the exact FP32
// normalized registers. injectQ8 selects Q8_0 inject weights instead of BF16.
func (p *Plan) AddHCNormBF16At(src, weight, dst, bf16, injectW, injectOut *Buffer, offsets [6]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	var flags uint32
	if injectQ8 {
		flags = uint32(C.YUUKA_OP_FLAG_HC_INJECT_Q8)
	}
	return p.AddOp(HCNormSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Eps:     eps,
		Flags:   flags,
		Slots: [9]BufferSlot{
			{Buf: src, Off: offsets[0]},
			{Buf: weight, Off: offsets[1]},
			{Buf: dst, Off: offsets[2]},
			{Buf: bf16, Off: offsets[3]},
			{Buf: injectW, Off: offsets[4]},
			{Buf: injectOut, Off: offsets[5]},
		},
	})
}

// AddHCWriteNormAt updates the residual and normalizes it. A nil norm requires
// bf16. When injectW and injectOut are both present, the kernel also
// accumulates the four-channel injection dot product for the normalized
// values that this sublayer produced. injectQ8 selects Q8_0 inject weights.
func (p *Plan) AddHCWriteNormAt(residual, subOut, inject, weight, norm, bf16, injectW, injectOut *Buffer, offsets [8]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	var flags uint32
	if injectQ8 {
		flags = uint32(C.YUUKA_OP_FLAG_HC_INJECT_Q8)
	}
	return p.AddOp(HCWriteNormSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Eps:     eps,
		Flags:   flags,
		Slots: [9]BufferSlot{
			{Buf: residual, Off: offsets[0]},
			{Buf: subOut, Off: offsets[1]},
			{Buf: inject, Off: offsets[2]},
			{Buf: weight, Off: offsets[3]},
			{Buf: norm, Off: offsets[4]},
			{Buf: bf16, Off: offsets[5]},
			{Buf: injectW, Off: offsets[6]},
			{Buf: injectOut, Off: offsets[7]},
		},
	})
}

// AddHCNormScalesAt is AddHCNormBF16At without the FP32 norm matrix: the
// producer writes one FP32 scale per (row,stream) and keeps the BF16 norm for
// the down projection.
func (p *Plan) AddHCNormScalesAt(src, weight, bf16, scales, injectW, injectOut *Buffer, offsets [9]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	if bf16 == nil || scales == nil || injectW == nil || injectOut == nil {
		return errors.New("hip: reconstructed HC norm needs BF16 norm, scales, and fused injection")
	}
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	flags := uint32(C.YUUKA_OP_FLAG_HC_NORM_SCALES)
	if injectQ8 {
		flags |= uint32(C.YUUKA_OP_FLAG_HC_INJECT_Q8)
	}
	return p.AddOp(HCNormSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Eps:     eps,
		Flags:   flags,
		Slots: [9]BufferSlot{
			{Buf: src, Off: offsets[0]},
			{Buf: weight, Off: offsets[1]},
			{},
			{Buf: bf16, Off: offsets[3]},
			{Buf: injectW, Off: offsets[4]},
			{Buf: injectOut, Off: offsets[5]},
			{},
			{},
			{Buf: scales, Off: offsets[8]},
		},
	})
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
	var flags uint32
	if tiled {
		flags = QuantFlagQ8TiledOut
	}
	return p.AddOp(HCNormQuantQ8Spec{
		Hidden:      uint64(hidden),
		Streams:     uint64(streams),
		Rows:        uint64(rows),
		InjectDtype: injectDType,
		Eps:         eps,
		Flags:       flags,
		Slots: [7]BufferSlot{
			{Buf: residual, Off: offsets[0]},
			{Buf: normWeight, Off: offsets[1]},
			{Buf: injectW, Off: offsets[2]},
			{Buf: injectOut, Off: offsets[3]},
			{Buf: scales, Off: offsets[4]},
			{Buf: qs, Off: offsets[5]},
			{Buf: ds, Off: offsets[6]},
		},
	})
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
	var flags uint32
	if tiled {
		flags = QuantFlagQ8TiledOut
	}
	return p.AddOp(HCWriteNormQuantQ8Spec{
		Hidden:      uint64(a.Hidden),
		Streams:     uint64(a.Streams),
		Rows:        uint64(a.Rows),
		InjectDtype: a.InjectDType,
		RestageMode: uint32(a.Stage),
		Eps:         a.Eps,
		Flags:       flags,
		Slots: [9]BufferSlot{
			a.Residual,
			a.SubOut,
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

// AddHCWriteNormScalesAt is AddHCWriteNormAt without the FP32 norm matrix: the
// producer writes one FP32 scale per (row,stream) to scales, keeps the BF16
// norm for the down projection, and fuses the injection. The matching consumer
// is AddHCUpReadMixReconAt.
func (p *Plan) AddHCWriteNormScalesAt(residual, subOut, inject, weight, bf16, scales, injectW, injectOut *Buffer, offsets [9]uint64, hidden, streams, rows int64, eps float32, injectQ8 bool) error {
	if bf16 == nil || scales == nil || injectW == nil || injectOut == nil {
		return errors.New("hip: reconstructed HC norm needs BF16 norm, scales, and fused injection")
	}
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	flags := uint32(C.YUUKA_OP_FLAG_HC_NORM_SCALES)
	if injectQ8 {
		flags |= uint32(C.YUUKA_OP_FLAG_HC_INJECT_Q8)
	}
	return p.AddOp(HCWriteNormSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Eps:     eps,
		Flags:   flags,
		Slots: [9]BufferSlot{
			{Buf: residual, Off: offsets[0]},
			{Buf: subOut, Off: offsets[1]},
			{Buf: inject, Off: offsets[2]},
			{Buf: weight, Off: offsets[3]},
			{},
			{Buf: bf16, Off: offsets[5]},
			{Buf: injectW, Off: offsets[6]},
			{Buf: injectOut, Off: offsets[7]},
			{Buf: scales, Off: offsets[8]},
		},
	})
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
	return p.AddOp(HCUpReadMixSpec{
		Rank:  uint64(rank),
		Width: uint64(hidden),
		Mixes: uint64(streams),
		Rows:  uint64(rows),
		Flags: uint32(C.YUUKA_OP_FLAG_HC_NORM_SCALES),
		Slots: [8]BufferSlot{
			{Buf: weight, Off: offsets[0]},
			{Buf: x, Off: offsets[1]},
			{},
			{Buf: dst, Off: offsets[3]},
			{Buf: scratch, Off: offsets[4]},
			{Buf: residual, Off: offsets[5]},
			{Buf: scales, Off: offsets[6]},
			{Buf: normWeight, Off: offsets[7]},
		},
	})
}

// AddHCUpReadMixAt projects packed BF16 input and mixes the normalized
// streams. normBF16 selects the BF16 normalized buffer from the norm output of
// the preceding fused HC norm. The caller supplies gate scratch for the
// unfused FP32 fallback.
func (p *Plan) AddHCUpReadMixAt(weight, x, norm, dst, scratch *Buffer, offsets [5]uint64, rank, hidden, streams, rows int64, normBF16 bool) error {
	if rank <= 0 || hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid hyper-connection up/mix dimensions")
	}
	var flags uint32
	if normBF16 {
		flags = uint32(C.YUUKA_OP_FLAG_HC_NORM_BF16)
	}
	return p.AddOp(HCUpReadMixSpec{
		Rank:  uint64(rank),
		Width: uint64(hidden),
		Mixes: uint64(streams),
		Rows:  uint64(rows),
		Flags: flags,
		Slots: [8]BufferSlot{
			{Buf: weight, Off: offsets[0]},
			{Buf: x, Off: offsets[1]},
			{Buf: norm, Off: offsets[2]},
			{Buf: dst, Off: offsets[3]},
			{Buf: scratch, Off: offsets[4]},
		},
	})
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
	var flags uint32
	if inputF16 {
		flags = HCFlagInputF16
	}
	f0 := float32(0)
	if inputMode == HCMixInputScaledSilu {
		f0 = a.Scale
	}
	slots := [6]BufferSlot{a.Out, a.X, a.Weight, a.Residual, a.Scales, a.NormWeight}
	if a.Variant == HCMixLegacy {
		return p.AddOp(HCUpReadMixQ8LegacySpec{
			Rank:        uint64(a.Rank),
			Width:       uint64(a.Hidden),
			Mixes:       uint64(a.Streams),
			Rows:        uint64(a.Rows),
			WeightDtype: a.DType,
			InputMode:   uint32(inputMode),
			Scale:       f0,
			Flags:       flags,
			Slots:       slots,
		})
	}
	return p.AddOp(HCUpReadMixQ8Spec{
		Rank:        uint64(a.Rank),
		Width:       uint64(a.Hidden),
		Mixes:       uint64(a.Streams),
		Rows:        uint64(a.Rows),
		WeightDtype: a.DType,
		InputMode:   uint32(inputMode),
		Scale:       f0,
		Flags:       flags,
		Slots:       slots,
	})
}

// AddHCScaleSiLUAt scales a span and applies SiLU in place.
func (p *Plan) AddHCScaleSiLUAt(x *Buffer, offset uint64, elements int64, scale float32) error {
	if err := checkHCDims(elements, 1, 1); err != nil {
		return err
	}
	return p.AddOp(HCScaleSiLUSpec{
		Hidden:  uint64(elements),
		Streams: 1,
		Rows:    1,
		Scale:   scale,
		Slots:   [1]BufferSlot{{Buf: x, Off: offset}},
	})
}

// AddHCReadMixAt gates the normalized streams and averages them into one row.
func (p *Plan) AddHCReadMixAt(norm, gate, out *Buffer, normOff, gateOff, outOff uint64, hidden, streams, rows int64) error {
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	return p.AddOp(HCReadMixSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Slots: [3]BufferSlot{
			{Buf: norm, Off: normOff},
			{Buf: gate, Off: gateOff},
			{Buf: out, Off: outOff},
		},
	})
}

// AddHCWriteCombineAt adds a gated sublayer output into each residual stream.
func (p *Plan) AddHCWriteCombineAt(residual, subOut, inject *Buffer, residualOff, subOff, injectOff uint64, hidden, streams, rows int64) error {
	if err := checkHCDims(hidden, streams, rows); err != nil {
		return err
	}
	return p.AddOp(HCWriteCombineSpec{
		Hidden:  uint64(hidden),
		Streams: uint64(streams),
		Rows:    uint64(rows),
		Slots: [3]BufferSlot{
			{Buf: residual, Off: residualOff},
			{Buf: subOut, Off: subOff},
			{Buf: inject, Off: injectOff},
		},
	})
}
