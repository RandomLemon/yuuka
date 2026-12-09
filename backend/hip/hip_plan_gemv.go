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

// checkGemvDType rejects dtypes without a device kernel and widths that do not
// satisfy the quantization block layout. It mirrors the C ABI validation so the
// Go planner fails before submission.
func checkGemvDType(dtype tensor.DType, nIn int64) error {
	if !dtype.HIPSupported() {
		return fmt.Errorf("hip: GEMV dtype %s is not supported", dtype)
	}
	if _, err := dtype.RowBytes(nIn); err != nil {
		return fmt.Errorf("hip: GEMV shape: %w", err)
	}
	return nil
}

// AddGemv appends out = W * x for a packed weight matrix.
func (p *Plan) AddGemv(w, x, out *Buffer, nIn, nOut int64, dtype tensor.DType) error {
	return p.AddGemvAt(w, 0, x, 0, out, 0, nIn, nOut, dtype)
}

// AddGemvAt appends a GEMV with byte offsets applied to each buffer.
func (p *Plan) AddGemvAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut int64, dtype tensor.DType) error {
	if nIn <= 0 || nOut <= 0 {
		return errors.New("hip: GEMV dimensions must be positive")
	}
	if err := checkGemvDType(dtype, nIn); err != nil {
		return err
	}
	if err := p.check(w, x, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMV}
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddGemvBatch appends out = W * X for a packed decode weight matrix and a
// batch of up to 16 rows. x is [batch, nIn] and out is [batch, nOut].
func (p *Plan) AddGemvBatch(w, x, out *Buffer, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.AddGemvBatchAt(w, 0, x, 0, out, 0, nIn, nOut, batch, dtype)
}

// AddGemvBatchAt appends a batched GEMV with byte offsets applied to each buffer.
func (p *Plan) AddGemvBatchAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	if batch <= 0 || batch > 16 {
		return fmt.Errorf("hip: batched GEMV batch %d is outside 1..16", batch)
	}
	if nIn <= 0 || nOut <= 0 {
		return errors.New("hip: batched GEMV dimensions must be positive")
	}
	if err := checkGemvDType(dtype, nIn); err != nil {
		return err
	}
	if err := p.check(w, x, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMV_BATCH}
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddGemm appends out = W * X for a packed weight matrix and a batch of
// contiguous input rows. x is [batch, nIn] and out is [batch, nOut].
func (p *Plan) AddGemm(w, x, out *Buffer, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.AddGemmAt(w, 0, x, 0, out, 0, nIn, nOut, batch, dtype)
}

// AddGemmAt appends a GEMM with byte offsets applied to each buffer.
func (p *Plan) AddGemmAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	if dtype != tensor.F32 && dtype != tensor.F16 {
		return fmt.Errorf("hip: GEMM dtype %s is not supported", dtype)
	}
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	if err := p.check(w, x, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddGemvResidualAt appends the streaming matvec with the
// residual epilogue: out = W*x + residual. out may alias residual, which is how
// the decode plan ends a sub-layer in one launch instead of a matvec plus an ADD.
// The shape and dtype rules are those of AddLMHeadAt, and rows must be 1..16.
func (p *Plan) AddGemvResidualAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, res *Buffer, resOff uint64, nIn, nOut, rows int64, dtype tensor.DType) error {
	if err := p.check(w, x, out, res); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMV_RESIDUAL}
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.buf[3] = res.ptr
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.off[3] = C.uint64_t(resOff)
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(rows)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddGemvPairAt appends two single-row matvecs over one activation row as a
// single launch. The two matrices may differ in packed dtype and
// width, which is what lets the plan merge projections that are independent but
// share their input row. With PairSwiglu the second output is unused and nil is
// allowed; with PairWriteBoth both outputs are written.
func (p *Plan) AddGemvPairAt(a *Buffer, aOff uint64, b *Buffer, bOff uint64, x *Buffer, xOff uint64, outA *Buffer, outAOff uint64, outB *Buffer, outBOff uint64, nIn, nOutA, nOutB int64, dtypeA, dtypeB tensor.DType, epilogue int) error {
	if err := p.check(a, b, x, outA); err != nil {
		return err
	}
	if outB == nil {
		if epilogue != PairSwiglu {
			return errors.New("hip: a gemv pair that writes both rows needs both outputs")
		}
	} else if err := p.check(outB); err != nil {
		return err
	}
	if epilogue != PairWriteBoth && epilogue != PairSwiglu {
		return fmt.Errorf("hip: unknown gemv pair epilogue %d", epilogue)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMV_PAIR}
	op.buf[0] = a.ptr
	op.buf[1] = b.ptr
	op.buf[2] = x.ptr
	op.buf[3] = outA.ptr
	if outB != nil {
		op.buf[4] = outB.ptr
	}
	op.off[0] = C.uint64_t(aOff)
	op.off[1] = C.uint64_t(bOff)
	op.off[2] = C.uint64_t(xOff)
	op.off[3] = C.uint64_t(outAOff)
	if outB != nil {
		op.off[4] = C.uint64_t(outBOff)
	}
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOutA)
	op.n[2] = C.uint64_t(nOutB)
	op.u[0] = C.uint32_t(dtypeA)
	op.u[1] = C.uint32_t(dtypeB)
	op.u[2] = C.uint32_t(epilogue)
	return p.add(op)
}

// AddGemmPathAt appends a GEMM with an explicit implementation path and byte
// offsets. GemmAuto, GemmWMMA, and GemmF16 are accepted here; the rocBLAS route
// is appended with AddGemmBlasAt because it needs an FP16 output scratch, and the
// int8 route is appended with AddGemmMmqAt because it needs a Q8_1 activation
// pair.
func (p *Plan) AddGemmPathAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType, path GemmPath) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	if err := checkGemvDType(dtype, nIn); err != nil {
		return err
	}
	if path != GemmAuto && path != GemmWMMA && path != GemmF16 {
		return fmt.Errorf("hip: unknown GEMM path %d", path)
	}
	if path == GemmF16 {
		switch dtype {
		case tensor.Q8_0, tensor.BF16, tensor.F16:
		default:
			return fmt.Errorf("hip: wide F16 GEMM does not decode dtype %s", dtype)
		}
		if nIn%64 != 0 || nOut%128 != 0 || batch < 128 {
			return fmt.Errorf("hip: wide F16 GEMM needs K%%64 and N%%128 == 0 and 128 rows, got %d->%d at %d rows",
				nIn, nOut, batch)
		}
	}
	if err := p.check(w, x, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	op.u[1] = C.uint32_t(path)
	return p.add(op)
}

// AddGemmF16ActAt appends the wide F16 WMMA GEMM reading an F16 activation
// copy. x16 holds batch*nIn halves. channelTile and threads override the
// measured tile for A/B measurement: zero selects the production default
// (256 channels, 512 threads), 128 keeps the 128-channel reference tile, and
// threads 256 selects the 256-thread transpose form. The F16 activation must be
// the round-to-nearest image of the FP32 input, which AddCastF16At produces, so
// the route is bit-identical to GemmF16.
func (p *Plan) AddGemmF16ActAt(w *Buffer, wOff uint64, x16 *Buffer, x16Off uint64,
	out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType,
	channelTile, threads uint32) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	switch dtype {
	case tensor.Q8_0, tensor.BF16, tensor.F16:
	default:
		return fmt.Errorf("hip: wide F16 GEMM does not decode dtype %s", dtype)
	}
	if nIn%64 != 0 || nOut%128 != 0 || batch < 128 {
		return fmt.Errorf("hip: wide F16 GEMM needs K%%64 and N%%128 == 0 and 128 rows, got %d->%d at %d rows",
			nIn, nOut, batch)
	}
	switch channelTile {
	case 0, 128, 256:
	default:
		return fmt.Errorf("hip: wide F16 GEMM channel tile must be 0, 128, or 256, got %d", channelTile)
	}
	switch threads {
	case 0, 256, 512:
	default:
		return fmt.Errorf("hip: wide F16 GEMM thread count must be 0, 256, or 512, got %d", threads)
	}
	if channelTile == 256 && nOut%256 != 0 {
		return fmt.Errorf("hip: the 256-channel F16 tile needs N%%256 == 0, got %d", nOut)
	}
	if err := p.check(w, x16, out); err != nil {
		return err
	}
	if x16.bytes < uint64(x16Off)+uint64(batch*nIn)*2 {
		return errors.New("hip: wide F16 GEMM activation buffer is too small")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.flags = C.YUUKA_OP_FLAG_F16_ACT
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(x16Off)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x16.ptr
	op.buf[2] = out.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	op.u[1] = C.uint32_t(GemmF16)
	op.u[2] = C.uint32_t(channelTile)
	op.u[3] = C.uint32_t(threads)
	return p.add(op)
}

// AddGemmF16ActSSMConvAt appends the wide F16 WMMA GEMM with the gated
// delta-net four-tap depthwise convolution fused into its epilogue. x16 is the
// round-to-nearest F16 activation copy, convOut receives the convolved rows,
// rawOut the raw rows of each 32-token tile's first and last three tokens, and
// convWeights holds nOut*4 FP32 taps in [channel][tap] order. The epilogue
// calls the same convolution arithmetic as the standalone kernel, so the fused
// route is bit-identical to the split projection plus convolution. The route
// needs the production 256-channel, 512-thread tile: nOut must be 256-aligned,
// nIn 64-aligned, and batch at least 128 rows. The output spans and the taps
// must start at 16-byte aligned offsets.
func (p *Plan) AddGemmF16ActSSMConvAt(w *Buffer, wOff uint64, x16 *Buffer, x16Off uint64,
	convOut *Buffer, convOutOff uint64, rawOut *Buffer, rawOutOff uint64,
	convWeights *Buffer, convOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	switch dtype {
	case tensor.Q8_0, tensor.BF16, tensor.F16:
	default:
		return fmt.Errorf("hip: wide F16 GEMM does not decode dtype %s", dtype)
	}
	if nIn%64 != 0 || nOut%256 != 0 || batch < 128 {
		return fmt.Errorf("hip: fused SSM convolution needs K%%64 and N%%256 == 0 and 128 rows, got %d->%d at %d rows",
			nIn, nOut, batch)
	}
	if convOutOff%16 != 0 || rawOutOff%16 != 0 || convOff%16 != 0 || x16Off%16 != 0 {
		return errors.New("hip: fused SSM convolution spans must be 16-byte aligned")
	}
	if err := p.check(w, x16, convOut, rawOut, convWeights); err != nil {
		return err
	}
	if x16.bytes < x16Off+uint64(batch*nIn)*2 {
		return errors.New("hip: fused SSM convolution activation buffer is too small")
	}
	rowsBytes := uint64(batch*nOut) * 4
	if convOut.bytes < convOutOff+rowsBytes || rawOut.bytes < rawOutOff+rowsBytes {
		return errors.New("hip: fused SSM convolution output buffer is too small")
	}
	if convWeights.bytes < convOff+uint64(nOut)*4*4 {
		return errors.New("hip: fused SSM convolution tap buffer is too small")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.flags = C.YUUKA_OP_FLAG_F16_ACT | C.YUUKA_OP_FLAG_SSM_CONV
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(x16Off)
	op.off[2] = C.uint64_t(convOutOff)
	op.off[3] = C.uint64_t(rawOutOff)
	op.off[4] = C.uint64_t(convOff)
	op.buf[0] = w.ptr
	op.buf[1] = x16.ptr
	op.buf[2] = convOut.ptr
	op.buf[3] = rawOut.ptr
	op.buf[4] = convWeights.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	op.u[1] = C.uint32_t(GemmF16)
	op.u[2] = C.uint32_t(256)
	op.u[3] = C.uint32_t(512)
	return p.add(op)
}

// AddGemmBlasAt appends a rocBLAS GEMM. w holds FP16 weights, x16 holds
// batch*nIn FP16 activations, and out16 is an FP16 scratch of nOut*batch
// elements that receives the product before it is cast into out. rocBLAS
// accumulates in FP32 and rounds each output once, so only the FP16 form of the
// result is lost.
func (p *Plan) AddGemmBlasAt(w *Buffer, wOff uint64, x16, out16, out *Buffer, outOff uint64, nIn, nOut, batch int64) error {
	return p.AddGemmBlasTypedAt(w, wOff, x16, out16, out, outOff, nIn, nOut, batch, tensor.F16)
}

// AddGemmBlasTypedAt appends FP32-accumulating GEMM with matching F16 or BF16
// weights and activations. It reserves a 16-bit output span in out16.
func (p *Plan) AddGemmBlasTypedAt(w *Buffer, wOff uint64, x16, out16, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.addGemmBlasTypedAt(w, wOff, x16, out16, out, outOff, nIn, nOut, batch, dtype, gemmPathBLAS, 0)
}

// AddGemmBF16At appends FP32-accumulating BF16 GEMM. It reserves the entire
// scratch buffer for writes by this operation, including native Split-K.
func (p *Plan) AddGemmBF16At(w *Buffer, wOff uint64, x16, scratch, out *Buffer, outOff uint64, nIn, nOut, batch int64) error {
	return p.addGemmBlasTypedAt(w, wOff, x16, scratch, out, outOff, nIn, nOut, batch, tensor.BF16, gemmPathBLAS, C.YUUKA_OP_FLAG_BF16_SCRATCH)
}

// AddQuantizeQ8_1At appends the Q8_1 activation quantization that feeds the
// int8 prefill GEMM. x holds batch*nIn FP32 values, qs receives batch*nIn int8
// values, and ds receives batch*(nIn/32) float2 block scale and block sum
// entries. nIn must be a multiple of 128.
func (p *Plan) AddQuantizeQ8_1At(x *Buffer, xOff uint64, qs, ds *Buffer, nIn, batch int64) error {
	if nIn <= 0 || batch <= 0 {
		return errors.New("hip: Q8_1 dimensions must be positive")
	}
	if nIn%128 != 0 {
		return fmt.Errorf("hip: Q8_1 width %d is not a multiple of 128", nIn)
	}
	if err := p.check(x, qs, ds); err != nil {
		return err
	}
	if xOff > x.bytes || uint64(nIn*batch)*4 > x.bytes-xOff {
		return fmt.Errorf("hip: Q8_1 source holds %d bytes, want %d",
			x.bytes-xOff, nIn*batch*4)
	}
	if nIn*batch > int64(qs.bytes) {
		return fmt.Errorf("hip: Q8_1 destination holds %d bytes, want %d",
			qs.bytes, nIn*batch)
	}
	if batch*(nIn/32)*8 > int64(ds.bytes) {
		return fmt.Errorf("hip: Q8_1 scale buffer holds %d bytes, want %d",
			ds.bytes, batch*(nIn/32)*8)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_QUANT_Q8_1}
	op.off[0] = C.uint64_t(xOff)
	op.buf[0] = x.ptr
	op.buf[1] = qs.ptr
	op.buf[2] = ds.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(batch)
	return p.add(op)
}

// AddSiluMulQuantQ8_1At writes the Q8_1 digits and scale/sum pairs for
// SiLU(gate)*up. The four offsets are byte offsets into the respective buffers.
func (p *Plan) AddSiluMulQuantQ8_1At(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64,
	qs *Buffer, qsOff uint64, ds *Buffer, dsOff uint64, width, rows int64) error {
	if width <= 0 || rows <= 0 {
		return errors.New("hip: SwiGLU Q8_1 dimensions must be positive")
	}
	if width%128 != 0 {
		return fmt.Errorf("hip: SwiGLU Q8_1 width %d is not a multiple of 128", width)
	}
	if err := p.check(gate, up, qs, ds); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_SILU_MUL_QUANT_Q8_1}
	op.buf[0], op.off[0] = gate.ptr, C.uint64_t(gateOff)
	op.buf[1], op.off[1] = up.ptr, C.uint64_t(upOff)
	op.buf[2], op.off[2] = qs.ptr, C.uint64_t(qsOff)
	op.buf[3], op.off[3] = ds.ptr, C.uint64_t(dsOff)
	op.n[0], op.n[1] = C.uint64_t(width), C.uint64_t(rows)
	return p.add(op)
}

// AddGemmMmqAt appends the int8 prefill GEMM: out = W * x with packed
// Q4_K/Q5_K/Q6_K, Q8_0, IQ4_XS, or IQ4_NL weights, Q8_1 activations in qs,
// their float2 block scales in ds, and an FP32 result. nIn must be divisible by
// 256 for K-quants and IQ4_XS, or by 128 for Q8_0 and IQ4_NL. Q8_0 has no
// generic tile: the bridge rejects the shapes the direct layout does not serve.
func (p *Plan) AddGemmMmqAt(w *Buffer, wOff uint64, qs, ds *Buffer, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.AddGemmMmqOffAt(w, wOff, qs, 0, ds, 0, out, outOff, nIn, nOut, batch, dtype)
}

// AddGemmMmqOffAt is AddGemmMmqAt with explicit Q8_1 activation byte offsets.
// It exists for row-tiled callers that keep one staging buffer for the whole
// chunk and submit each working-set-sized block independently.
func (p *Plan) AddGemmMmqOffAt(w *Buffer, wOff uint64, qs *Buffer, qsOff uint64, ds *Buffer, dsOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	widthMultiple := int64(256)
	switch dtype {
	case tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.IQ4XS:
	case tensor.Q8_0, tensor.IQ4NL:
		widthMultiple = 128
	default:
		return fmt.Errorf("hip: int8 GEMM supports K-quants, Q8_0, IQ4_NL, and IQ4_XS, got %s", dtype)
	}
	if nIn%widthMultiple != 0 {
		return fmt.Errorf("hip: int8 GEMM input width %d is not a multiple of %d", nIn, widthMultiple)
	}
	if err := p.check(w, qs, ds, out); err != nil {
		return err
	}
	rowBytes, err := dtype.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: int8 GEMM shape: %w", err)
	}
	if wOff > w.bytes || int64(rowBytes)*nOut > int64(w.bytes-wOff) {
		return fmt.Errorf("hip: int8 GEMM weight buffer holds %d bytes, want %d",
			w.bytes-wOff, int64(rowBytes)*nOut)
	}
	if qsOff > qs.bytes || batch*nIn > int64(qs.bytes-qsOff) {
		return fmt.Errorf("hip: int8 GEMM activation buffer holds %d bytes, want %d at offset %d",
			qs.bytes, batch*nIn, qsOff)
	}
	if dsOff > ds.bytes || batch*(nIn/32)*8 > int64(ds.bytes-dsOff) {
		return fmt.Errorf("hip: int8 GEMM scale buffer holds %d bytes, want %d at offset %d",
			ds.bytes, batch*(nIn/32)*8, dsOff)
	}
	if outOff > out.bytes || batch*nOut*4 > int64(out.bytes-outOff) {
		return fmt.Errorf("hip: int8 GEMM output buffer holds %d bytes, want %d",
			out.bytes-outOff, batch*nOut*4)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(qsOff)
	op.off[2] = C.uint64_t(outOff)
	op.off[3] = C.uint64_t(dsOff)
	op.buf[0] = w.ptr
	op.buf[1] = qs.ptr
	op.buf[2] = out.ptr
	op.buf[3] = ds.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	op.u[1] = C.uint32_t(GemmMMQ)
	return p.add(op)
}

// AddGemmSwigluAt appends one fused gate/up GEMM. Both weight buffers must
// have the same dtype and [n_out, n_in] shape, x is FP32, and out receives
// silu(gate*x) * (up*x) in FP32. The kernel does not materialize the two GEMM
// intermediates.
func (p *Plan) AddGemmSwigluAt(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: fused GEMM dimensions must be positive")
	}
	if err := checkGemvDType(dtype, nIn); err != nil {
		return err
	}
	if err := p.check(gate, up, x, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM_SWIGLU}
	op.buf[0] = gate.ptr
	op.buf[1] = up.ptr
	op.buf[2] = x.ptr
	op.buf[3] = out.ptr
	op.off[0] = C.uint64_t(gateOff)
	op.off[1] = C.uint64_t(upOff)
	op.off[2] = C.uint64_t(xOff)
	op.off[3] = C.uint64_t(outOff)
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// MaxLMHeadRows is the row-block cap of the streaming LM head kernel. The
// prefill tail uses one row, and speculative verification uses at most one row
// per draft token, which is the same cap.
const MaxLMHeadRows = 16

// AddLMHeadAt appends the streaming prefill LM head: out[rows, nOut] =
// W * x[rows, nIn] with packed weights that may be any dtype the GEMV family
// supports. Each weight element is read once and reused across rows, so this is
// the prefill form of the output projection; the decode path keeps AddGemv.
// nIn must be a multiple of 256 and rows must be in 1..MaxLMHeadRows. The
// weight and activation offsets must stay 16-byte aligned because the decoders
// read whole 128-bit groups of packed values and activations.
func (p *Plan) AddLMHeadAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, rows int64, dtype tensor.DType) error {
	if nIn <= 0 || nOut <= 0 {
		return errors.New("hip: LM head dimensions must be positive")
	}
	if rows <= 0 || rows > MaxLMHeadRows {
		return fmt.Errorf("hip: LM head row block %d is outside 1..%d", rows, MaxLMHeadRows)
	}
	if align := streamWidthAlignment(dtype); nIn%align != 0 {
		return fmt.Errorf("hip: LM head input width %d is not a multiple of %d", nIn, align)
	}
	if wOff%16 != 0 || xOff%16 != 0 {
		return fmt.Errorf("hip: LM head offset w=%d x=%d is not 16-byte aligned",
			wOff, xOff)
	}
	if err := checkGemvDType(dtype, nIn); err != nil {
		return err
	}
	if err := p.check(w, x, out); err != nil {
		return err
	}
	rowBytes, err := dtype.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: LM head shape: %w", err)
	}
	if wOff > w.bytes || int64(rowBytes)*nOut > int64(w.bytes-wOff) {
		return fmt.Errorf("hip: LM head weight buffer holds %d bytes, want %d",
			w.bytes-wOff, int64(rowBytes)*nOut)
	}
	if xOff > x.bytes || rows*nIn*4 > int64(x.bytes-xOff) {
		return fmt.Errorf("hip: LM head activation buffer holds %d bytes, want %d",
			x.bytes-xOff, rows*nIn*4)
	}
	if outOff > out.bytes || rows*nOut*4 > int64(out.bytes-outOff) {
		return fmt.Errorf("hip: LM head output buffer holds %d bytes, want %d",
			out.bytes-outOff, rows*nOut*4)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_LM_HEAD}
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(rows)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// MaxLMHeadWSRows is the row-block cap of the weight-staged multi-row
// streaming kernel. It bounds one prefill submission, not a 16-row group.
const MaxLMHeadWSRows = 512

// AddLMHeadWSAt appends the weight-staged multi-row streaming head: out[rows,
// nOut] = W * x[rows, nIn] for 1..MaxLMHeadWSRows rows. Each 16-row group of the
// output is bitwise equal to one AddLMHeadAt submission over that row slice,
// but the packed weights are decoded once for the whole submission instead of
// once per 16-row group. The shape rules are those of AddLMHeadAt.
func (p *Plan) AddLMHeadWSAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, rows int64, dtype tensor.DType) error {
	if nIn <= 0 || nOut <= 0 {
		return errors.New("hip: LM head ws dimensions must be positive")
	}
	if rows <= 0 || rows > MaxLMHeadWSRows {
		return fmt.Errorf("hip: LM head ws row block %d is outside 1..%d", rows, MaxLMHeadWSRows)
	}
	if align := streamWidthAlignment(dtype); nIn%align != 0 {
		return fmt.Errorf("hip: LM head ws input width %d is not a multiple of %d", nIn, align)
	}
	if wOff%16 != 0 || xOff%16 != 0 || outOff%16 != 0 {
		return fmt.Errorf("hip: LM head ws offset w=%d x=%d out=%d is not 16-byte aligned",
			wOff, xOff, outOff)
	}
	if err := checkGemvDType(dtype, nIn); err != nil {
		return err
	}
	if err := p.check(w, x, out); err != nil {
		return err
	}
	rowBytes, err := dtype.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: LM head ws shape: %w", err)
	}
	if wOff > w.bytes || int64(rowBytes)*nOut > int64(w.bytes-wOff) {
		return fmt.Errorf("hip: LM head ws weight buffer holds %d bytes, want %d",
			w.bytes-wOff, int64(rowBytes)*nOut)
	}
	if xOff > x.bytes || rows*nIn*4 > int64(x.bytes-xOff) {
		return fmt.Errorf("hip: LM head ws activation buffer holds %d bytes, want %d",
			x.bytes-xOff, rows*nIn*4)
	}
	if outOff > out.bytes || rows*nOut*4 > int64(out.bytes-outOff) {
		return fmt.Errorf("hip: LM head ws output buffer holds %d bytes, want %d",
			out.bytes-outOff, rows*nOut*4)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_LM_HEAD, route: C.uint32_t(RouteLMHeadWide)}
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(rows)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddGemvQ8_1At appends an int8 decode matvec: out = W * x with x already
// quantized to Q8_1 by AddQuantizeQ8_1At, which writes qs (the int8 digits) and
// ds (the float2 block scales). Only one row is served: speculative verification
// keeps the FP32 streaming kernel. Q4_K, Q5_K, Q6_K, and Q8_0 weights are
// supported, nIn must be a multiple of 256, and any other shape fails here
// rather than falling back silently.
func (p *Plan) AddGemvQ8_1At(w *Buffer, wOff uint64, qs, ds, out *Buffer, nIn, nOut int64, dtype tensor.DType) error {
	return p.addGemvQ8_1(w, wOff, qs, ds, out, nIn, nOut, dtype, false)
}

// AddGemvQ8_1FusedAt appends the same int8 decode matvec with the activation
// quantized inside the matvec block: x is the FP32 activation row, the block
// stages its digits in shared memory, and no separate quantization operation is
// submitted for the group. It computes the same product as AddGemvQ8_1At with the
// same quantizer contract, so the two are interchangeable per shape.
func (p *Plan) AddGemvQ8_1FusedAt(w *Buffer, wOff uint64, x, out *Buffer, nIn, nOut int64, dtype tensor.DType) error {
	return p.addGemvQ8_1(w, wOff, x, nil, out, nIn, nOut, dtype, true)
}

func (p *Plan) addGemvQ8_1(w *Buffer, wOff uint64, x, ds, out *Buffer, nIn, nOut int64, dtype tensor.DType, fused bool) error {
	if nIn <= 0 || nOut <= 0 {
		return errors.New("hip: int8 GEMV dimensions must be positive")
	}
	if nIn%256 != 0 {
		return fmt.Errorf("hip: int8 GEMV width %d is not a multiple of 256", nIn)
	}
	switch dtype {
	case tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.Q8_0:
	default:
		return fmt.Errorf("%w: hip: int8 GEMV dtype %s", ErrUnsupported, dtype)
	}
	rowBytes, err := dtype.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: int8 GEMV shape: %w", err)
	}
	buffers := []*Buffer{w, x, out}
	if !fused {
		buffers = []*Buffer{w, x, ds, out}
	}
	if err := p.check(buffers...); err != nil {
		return err
	}
	if wOff%16 != 0 {
		return fmt.Errorf("hip: int8 GEMV weight offset %d is not 16-byte aligned", wOff)
	}
	if wOff > w.bytes || int64(rowBytes)*nOut > int64(w.bytes-wOff) {
		return fmt.Errorf("hip: int8 GEMV weight buffer holds %d bytes, want %d",
			w.bytes-wOff, int64(rowBytes)*nOut)
	}
	if fused {
		if int64(x.bytes) < nIn*4 {
			return fmt.Errorf("hip: int8 GEMV activation buffer holds %d bytes, want %d",
				x.bytes, nIn*4)
		}
	} else {
		if int64(x.bytes) < nIn {
			return fmt.Errorf("hip: int8 GEMV digit buffer holds %d bytes, want %d",
				x.bytes, nIn)
		}
		if int64(ds.bytes) < (nIn/32)*8 {
			return fmt.Errorf("hip: int8 GEMV scale buffer holds %d bytes, want %d",
				ds.bytes, (nIn/32)*8)
		}
	}
	if int64(out.bytes) < nOut*4 {
		return fmt.Errorf("hip: int8 GEMV output buffer holds %d bytes, want %d",
			out.bytes, nOut*4)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMV_Q8_1}
	op.off[0] = C.uint64_t(wOff)
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	if !fused {
		op.buf[2] = ds.ptr
	}
	op.buf[3] = out.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.u[0] = C.uint32_t(dtype)
	if fused {
		op.u[1] = 1
	}
	return p.add(op)
}
