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

// checkGemvDType rejects dtypes without a device kernel and widths that do not
// satisfy the quantization block layout. It mirrors the C ABI validation so the
// Go planner fails before submission.
func checkGemvDType(dtype tensor.DType, nIn int64) error {
	if !DTypeTraits(dtype).HIPDense {
		return fmt.Errorf("%w: hip: GEMV dtype %s is not supported", ErrUnsupported, dtype)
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
	op.n[OpGemvNIn] = C.uint64_t(nIn)
	op.n[OpGemvNOut] = C.uint64_t(nOut)
	op.u[OpGemvDtype] = C.uint32_t(dtype)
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
	op := C.yuuka_op{code: C.YUUKA_OP_GEMV, route: C.uint32_t(RouteGemvBatch)}
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.n[OpGemvNIn] = C.uint64_t(nIn)
	op.n[OpGemvNOut] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.u[OpGemvDtype] = C.uint32_t(dtype)
	return p.add(op)
}

// f32ScheduleFor resolves the F32 kernel form and keeps the scalar kernel for a
// span whose offsets are not 16-byte aligned. Device allocations are at least
// 16-byte aligned, and the native validator re-checks the effective addresses,
// so an unaligned offset takes the scalar kernel the launcher used to choose.
func f32ScheduleFor(nIn, nOut, rows int64, legacy bool, order int, wOff, xOff uint64) F32RouterSchedule {
	schedule := SelectF32RouterSchedule(nIn, nOut, rows, legacy, order)
	if schedule != F32ScheduleScalar &&
		(wOff%f32RouterAlign != 0 || xOff%f32RouterAlign != 0) {
		return F32ScheduleScalar
	}
	return schedule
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
	op.n[OpGemmNIn] = C.uint64_t(nIn)
	op.n[OpGemmNOut] = C.uint64_t(nOut)
	op.n[OpGemmRows] = C.uint64_t(batch)
	op.u[OpGemmDtype] = C.uint32_t(dtype)
	op.u[OpGemmPath] = C.uint32_t(SelectGemmPath(dtype))
	if SelectGemmPath(dtype) == GemmF32Native {
		op.u[OpGemmTileOrSchedule] = C.uint32_t(f32ScheduleFor(nIn, nOut, batch, false, 0, wOff, xOff))
	}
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

// AddGemvPairRowsAt appends two multi-row matvecs over the same activation row
// block as a single launch. rows must be in 2..16, both weight matrices must
// share one dtype, and the buffers are row-major [rows,nIn] and [rows,nOut].
// Rows 2..5 use the packed-span pair kernel; rows 6..16 use the multi-row
// streaming pair tile, which mirrors the separate LM head accumulation order.
// With PairSwiglu the first output receives silu(A*x)*(B*x) and the second
// output may be nil; with PairWriteBoth both outputs are written. The
// per-matrix arithmetic matches the separate AddLMHeadAt submissions.
func (p *Plan) AddGemvPairRowsAt(a *Buffer, aOff uint64, b *Buffer, bOff uint64, x *Buffer, xOff uint64, outA *Buffer, outAOff uint64, outB *Buffer, outBOff uint64, nIn, nOutA, nOutB, rows int64, dtypeA, dtypeB tensor.DType, epilogue int) error {
	if rows < 2 || rows > MaxLMHeadRows {
		return fmt.Errorf("hip: gemv pair row block %d is outside 2..%d", rows, MaxLMHeadRows)
	}
	if dtypeA != dtypeB {
		return fmt.Errorf("hip: multi-row gemv pair needs one dtype, got %s and %s", dtypeA, dtypeB)
	}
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
	if epilogue == PairSwiglu && nOutA != nOutB {
		return errors.New("hip: a gemv swiglu pair needs equal output widths")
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
	op.n[3] = C.uint64_t(rows)
	op.u[0] = C.uint32_t(dtypeA)
	op.u[1] = C.uint32_t(dtypeB)
	op.u[2] = C.uint32_t(epilogue)
	return p.add(op)
}

// AddGemmPathAt appends a GEMM with an explicit implementation path and byte
// offsets. GemmAuto is resolved through SelectGemmPath, so the plan always
// carries a concrete path; GemmWMMA, GemmF16, GemmF32Native, and GemmBF16Native
// are written as given. The rocBLAS route is appended with AddGemmBlasAt
// because it needs an FP16 output scratch, and the int8 route is appended with
// AddGemmMmqAt because it needs a Q8_1 activation pair.
func (p *Plan) AddGemmPathAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType, path GemmPath) error {
	return p.AddGemmPathFlagsAt(w, wOff, x, xOff, out, outOff, nIn, nOut, batch, dtype, path, 0)
}

// AddGemmPathFlagsAt appends a GEMM with an explicit implementation path,
// byte offsets, and ABI flags. GemmFlagRouterLegacy is the only accepted flag:
// it keeps the legacy 64x64 FP32 router tile for a 2048->256 F32 GEMM.
func (p *Plan) AddGemmPathFlagsAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType, path GemmPath, flags uint32) error {
	return p.AddGemmPathFlagsOrderAt(w, wOff, x, xOff, out, outOff, nIn, nOut, batch, dtype, path, flags, 0)
}

// AddGemmPathFlagsOrderAt is AddGemmPathFlagsAt with an explicit FP32 router
// grid order override in u[2]: 0 measured default (row-major up to 512 rows),
// 1 force row-major, 2 force column-major. Non-zero routerOrder requires the
// native F32 path, which is the only one that reads the order.
func (p *Plan) AddGemmPathFlagsOrderAt(w *Buffer, wOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType, path GemmPath, flags uint32, routerOrder uint32) error {
	if path == GemmAuto {
		path = SelectGemmPath(dtype)
	}
	if routerOrder > 2 || (routerOrder != 0 &&
		(dtype != tensor.F32 || path != GemmF32Native)) {
		return fmt.Errorf("hip: invalid F32 router order %d (want 0..2 on the native F32 path)", routerOrder)
	}
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	if err := checkGemvDType(dtype, nIn); err != nil {
		return err
	}
	if path != GemmWMMA && path != GemmF16 && path != GemmF32Native && path != GemmBF16Native {
		return fmt.Errorf("hip: unknown GEMM path %d", path)
	}
	if flags&^GemmFlagRouterLegacy != 0 {
		return fmt.Errorf("hip: unsupported GEMM flags 0x%x", flags)
	}
	if flags&GemmFlagRouterLegacy != 0 &&
		(dtype != tensor.F32 || path != GemmF32Native ||
			nIn != 2048 || nOut != 256 || batch > 4096) {
		return fmt.Errorf("hip: legacy FP32 router tile needs F32 2048->256 with 1..4096 rows on the native F32 path")
	}
	if path == GemmF16 {
		switch dtype {
		case tensor.Q8_0, tensor.BF16, tensor.F16:
		default:
			return fmt.Errorf("%w: hip: wide F16 GEMM does not decode dtype %s", ErrUnsupported, dtype)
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
	op.flags = C.uint32_t(flags)
	op.off[0] = C.uint64_t(wOff)
	op.off[1] = C.uint64_t(xOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x.ptr
	op.buf[2] = out.ptr
	op.n[OpGemmNIn] = C.uint64_t(nIn)
	op.n[OpGemmNOut] = C.uint64_t(nOut)
	op.n[OpGemmRows] = C.uint64_t(batch)
	op.u[OpGemmDtype] = C.uint32_t(dtype)
	op.u[OpGemmPath] = C.uint32_t(path)
	switch path {
	case GemmF32Native:
		op.u[OpGemmTileOrSchedule] = C.uint32_t(f32ScheduleFor(nIn, nOut, batch,
			flags&GemmFlagRouterLegacy != 0, int(routerOrder), wOff, xOff))
	case GemmF16:
		// The FP32-activation wide F16 form is the 128-channel reference tile
		// with its 256-thread wave layout; there is nothing to resolve.
		op.u[OpGemmTileOrSchedule] = 128
		op.u[3] = 256
	}
	return p.add(op)
}

// AddGemmF16ActAt appends the wide F16 WMMA GEMM reading an F16 activation
// copy. x16 holds batch*nIn halves. channelTile and threads override the
// measured tile for A/B measurement: zero resolves the measured tile and wave
// layout through SelectWideF16Tile and SelectWideF16Threads, 128 keeps the
// 128-channel reference tile, and threads 256 selects the 256-thread transpose
// form. The plan always carries the resolved values. variant selects the
// production register-prefetched kernel and adaptive raster order or the
// pre-P5.1 legacy form for A/B measurement. The F16 activation must be the
// round-to-nearest image of the FP32 input, which AddCastF16At produces, so
// the route is bit-identical to GemmF16.
func (p *Plan) AddGemmF16ActAt(w *Buffer, wOff uint64, x16 *Buffer, x16Off uint64,
	out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType,
	channelTile, threads uint32, variant GemmF16Variant) error {
	return p.AddGemmF16ActRasterAt(w, wOff, x16, x16Off, out, outOff, nIn, nOut, batch,
		dtype, channelTile, threads, variant, false)
}

// AddGemmF16ActRasterAt is AddGemmF16ActAt with an explicit large-activation
// raster policy field n[3]: false selects the measured all-channel raster group
// for >24 MiB F16 activations and disableLargeRaster=true keeps the four-block
// raster rule. Launch order only; outputs are bit-identical.
func (p *Plan) AddGemmF16ActRasterAt(w *Buffer, wOff uint64, x16 *Buffer, x16Off uint64,
	out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType,
	channelTile, threads uint32, variant GemmF16Variant, disableLargeRaster bool) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	switch dtype {
	case tensor.Q8_0, tensor.BF16, tensor.F16, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.IQ4XS:
	default:
		return fmt.Errorf("%w: hip: wide F16 GEMM does not decode dtype %s", ErrUnsupported, dtype)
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
	// The plan names the tile and the wave layout; a zero request resolves the
	// measured pair, with the wave layout following the resolved tile.
	if channelTile == 0 {
		channelTile = SelectWideF16Tile(nOut)
	}
	if threads == 0 {
		threads = SelectWideF16Threads(channelTile)
	}
	switch variant {
	case GemmF16Default, GemmF16Legacy:
	default:
		return fmt.Errorf("hip: unknown wide F16 GEMM variant %d", variant)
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
	if disableLargeRaster {
		op.n[3] = 1
	}
	op.route = C.uint32_t(variant)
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
// nIn 64-aligned, and batch at least 128 rows. variant selects the production
// register-prefetched kernel or the pre-P5.1 legacy form for A/B measurement.
// The output spans and the taps must start at 16-byte aligned offsets.
func (p *Plan) AddGemmF16ActSSMConvAt(w *Buffer, wOff uint64, x16 *Buffer, x16Off uint64,
	convOut *Buffer, convOutOff uint64, rawOut *Buffer, rawOutOff uint64,
	convWeights *Buffer, convOff uint64, nIn, nOut, batch int64, dtype tensor.DType,
	variant GemmF16Variant) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	switch dtype {
	case tensor.Q8_0, tensor.BF16, tensor.F16, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.IQ4XS:
	default:
		return fmt.Errorf("%w: hip: wide F16 GEMM does not decode dtype %s", ErrUnsupported, dtype)
	}
	if nIn%64 != 0 || nOut%256 != 0 || batch < 128 {
		return fmt.Errorf("hip: fused SSM convolution needs K%%64 and N%%256 == 0 and 128 rows, got %d->%d at %d rows",
			nIn, nOut, batch)
	}
	if convOutOff%16 != 0 || rawOutOff%16 != 0 || convOff%16 != 0 || x16Off%16 != 0 {
		return errors.New("hip: fused SSM convolution spans must be 16-byte aligned")
	}
	switch variant {
	case GemmF16Default, GemmF16Legacy:
	default:
		return fmt.Errorf("hip: unknown wide F16 GEMM variant %d", variant)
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
	op.route = C.uint32_t(variant)
	return p.add(op)
}

// AttentionProjectionMode selects the fused wide-F16 attention projection
// epilogue.
type AttentionProjectionMode uint32

const (
	// AttentionProjectionNormRope is the query or indexer query projection:
	// the active head segments are RMS-normalized and rotated in the epilogue
	// before the FP32 output store.
	AttentionProjectionNormRope AttentionProjectionMode = iota
	// AttentionProjectionKey is the key projection: head RMSNorm, RoPE, and
	// the paged KV pool store run in the epilogue.
	AttentionProjectionKey
	// AttentionProjectionValue is the value projection: the raw projection rows
	// are stored directly into the paged KV pool.
	AttentionProjectionValue
)

// AttentionProjectionArgs describes one fused attention projection. Output is
// the FP32 [rows,nOut] output for AttentionProjectionNormRope and the paged KV
// pool for the key and value modes; NormWeight is required for the norm/RoPE
// modes; Table is required for the KV modes.
type AttentionProjectionArgs struct {
	Weight, Activation, Output          *Buffer
	WeightOff, ActivationOff, OutputOff uint64
	NormWeight                          *Buffer
	NormOff                             uint64
	Table                               *Buffer
	TableOff                            uint64
	NIn, NOut, Rows                     int64
	DType                               tensor.DType
	Mode                                AttentionProjectionMode
	HeadDim, HeadStride, RotDim         int64
	Epsilon, RoPEBase                   float32
	Displacement                        uint32
	BlockSize                           int
	Capacity                            int64
	PoolDType                           tensor.DType
	// Variant selects the production prefetched kernel or the pre-P5.1
	// legacy form for A/B measurement.
	Variant GemmF16Variant
}

// AddGemmF16AttnAt appends the wide F16 WMMA GEMM with a QSA attention
// epilogue. It matches the split reference bit for bit: RMSNorm uses the
// block_reduce_sum<256> tree in the original order, RoPE uses the split
// kernel's powf/cosf/sinf arithmetic, and the paged KV store reuses the KV
// write's row mapping and F32/F16/Q8_0 conversion. The route needs the
// production 256-channel tile, K%64 and N%256 == 0, and at least 128 rows.
func (p *Plan) AddGemmF16AttnAt(a AttentionProjectionArgs) error {
	if a.NIn <= 0 || a.NOut <= 0 || a.Rows <= 0 {
		return errors.New("hip: attention projection dimensions must be positive")
	}
	switch a.DType {
	case tensor.Q8_0, tensor.BF16, tensor.F16, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.IQ4XS:
	default:
		return fmt.Errorf("hip: wide F16 GEMM does not decode dtype %s", a.DType)
	}
	if a.NIn%64 != 0 || a.NOut%256 != 0 || a.Rows < 128 || a.Rows > math.MaxInt32 {
		return fmt.Errorf("hip: attention projection needs K%%64 and N%%256 == 0 and at least 128 rows, got %d->%d at %d rows",
			a.NIn, a.NOut, a.Rows)
	}
	if a.Displacement > 1<<24 {
		return errors.New("hip: attention projection displacement exceeds exact float32 integer range")
	}
	if a.Weight == nil || a.Activation == nil || a.Output == nil {
		return errors.New("hip: attention projection needs weight, activation, and output buffers")
	}
	if err := p.check(a.Weight, a.Activation, a.Output); err != nil {
		return err
	}
	weightRowBytes, err := a.DType.RowBytes(a.NIn)
	if err != nil {
		return fmt.Errorf("hip: attention projection weight row: %w", err)
	}
	weightBytes := uint64(weightRowBytes) * uint64(a.NOut)
	if weightBytes == 0 || a.Weight.bytes < a.WeightOff+weightBytes {
		return errors.New("hip: attention projection weight buffer is too small")
	}
	if a.Activation.bytes < a.ActivationOff+uint64(a.Rows*a.NIn)*2 {
		return errors.New("hip: attention projection activation buffer is too small")
	}
	checkSpan := func(buf *Buffer, off, bytes uint64, align uint64, name string) error {
		if buf == nil || off%align != 0 || off > buf.bytes || bytes > buf.bytes-off {
			return fmt.Errorf("hip: attention projection %s span is too small or misaligned", name)
		}
		return nil
	}
	if a.Mode != AttentionProjectionNormRope && a.Mode != AttentionProjectionKey &&
		a.Mode != AttentionProjectionValue {
		return fmt.Errorf("hip: unknown attention projection mode %d", a.Mode)
	}
	switch a.Variant {
	case GemmF16Default, GemmF16Legacy:
	default:
		return fmt.Errorf("hip: unknown wide F16 GEMM variant %d", a.Variant)
	}
	var flags uint32
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.flags = C.YUUKA_OP_FLAG_F16_ACT
	op.buf[0], op.off[0] = a.Weight.ptr, C.uint64_t(a.WeightOff)
	op.buf[1], op.off[1] = a.Activation.ptr, C.uint64_t(a.ActivationOff)
	op.buf[2], op.off[2] = a.Output.ptr, C.uint64_t(a.OutputOff)
	op.n[0], op.n[1], op.n[2] = C.uint64_t(a.NIn), C.uint64_t(a.NOut), C.uint64_t(a.Rows)
	op.u[0], op.u[1] = C.uint32_t(a.DType), C.uint32_t(GemmF16)
	op.route = C.uint32_t(a.Variant)
	op.f[2] = C.float(float32(a.Displacement))

	switch a.Mode {
	case AttentionProjectionNormRope:
		if a.NormWeight == nil || a.Table != nil {
			return errors.New("hip: attention query projection needs norm weights and no block table")
		}
		if a.HeadDim <= 0 || a.HeadDim > 256 || 256%a.HeadDim != 0 ||
			a.HeadStride < a.HeadDim ||
			(a.HeadStride != a.HeadDim && (a.HeadDim != 256 || a.HeadStride%256 != 0)) ||
			a.NOut%a.HeadStride != 0 || a.RotDim <= 0 || a.RotDim%2 != 0 ||
			a.RotDim > a.HeadDim || a.RotDim/2 > 32 {
			return errors.New("hip: attention head norm/RoPE layout does not fit the 256-channel tile")
		}
		if !(a.Epsilon > 0) || math.IsInf(float64(a.Epsilon), 0) ||
			!(a.RoPEBase > 0) || math.IsInf(float64(a.RoPEBase), 0) {
			return errors.New("hip: attention head norm/RoPE needs positive finite eps and rope base")
		}
		flags = C.YUUKA_OP_FLAG_F16_ACT | C.YUUKA_OP_FLAG_ATTN_NORM_ROPE
		op.n[3], op.n[4], op.n[5] = C.uint64_t(a.HeadDim), C.uint64_t(a.HeadStride), C.uint64_t(a.RotDim)
		op.f[0], op.f[1] = C.float(a.Epsilon), C.float(a.RoPEBase)
		if err := p.check(a.NormWeight); err != nil {
			return err
		}
		if err := checkSpan(a.NormWeight, a.NormOff, uint64(a.HeadDim)*4, 4, "norm weight"); err != nil {
			return err
		}
		if err := checkSpan(a.Output, a.OutputOff, uint64(a.Rows*a.NOut)*4, 16, "output"); err != nil {
			return err
		}
		op.buf[3], op.off[3] = a.NormWeight.ptr, C.uint64_t(a.NormOff)
	case AttentionProjectionKey, AttentionProjectionValue:
		if a.Table == nil {
			return errors.New("hip: attention KV projection needs a block table")
		}
		if a.BlockSize <= 0 || a.Capacity < a.Rows || a.Capacity > math.MaxUint32 {
			return errors.New("hip: attention KV projection needs a positive block size and capacity >= rows within uint32")
		}
		rowBytes, err := KVRowBytes(a.PoolDType, a.NOut)
		if err != nil {
			return fmt.Errorf("hip: attention KV projection: %w", err)
		}
		blocks := (a.Capacity + int64(a.BlockSize) - 1) / int64(a.BlockSize)
		poolBytes := uint64(blocks) * uint64(a.BlockSize) * rowBytes
		poolAlign := uint64(4)
		if a.PoolDType == tensor.F16 {
			poolAlign = 2
		} else if a.PoolDType == tensor.Q8_0 {
			poolAlign = 1
		}
		if err := p.check(a.Table); err != nil {
			return err
		}
		if err := checkSpan(a.Output, a.OutputOff, poolBytes, poolAlign, "KV pool"); err != nil {
			return err
		}
		if err := checkSpan(a.Table, a.TableOff, uint64(blocks)*4, 4, "KV block table"); err != nil {
			return err
		}
		op.n[5] = C.uint64_t(a.BlockSize)
		op.u[2], op.u[3] = C.uint32_t(a.Capacity), C.uint32_t(a.PoolDType)
		op.buf[3], op.off[3] = a.Table.ptr, C.uint64_t(a.TableOff)
		if a.Mode == AttentionProjectionKey {
			if a.NormWeight == nil {
				return errors.New("hip: attention key projection needs norm weights")
			}
			if a.HeadDim <= 0 || a.HeadDim > 256 || 256%a.HeadDim != 0 ||
				a.NOut%a.HeadDim != 0 || a.RotDim <= 0 || a.RotDim%2 != 0 ||
				a.RotDim > a.HeadDim || a.RotDim/2 > 32 {
				return errors.New("hip: attention key norm/RoPE layout does not fit the 256-channel tile")
			}
			if !(a.Epsilon > 0) || math.IsInf(float64(a.Epsilon), 0) ||
				!(a.RoPEBase > 0) || math.IsInf(float64(a.RoPEBase), 0) {
				return errors.New("hip: attention key norm/RoPE needs positive finite eps and rope base")
			}
			flags = C.YUUKA_OP_FLAG_F16_ACT | C.YUUKA_OP_FLAG_ATTN_NORM_ROPE | C.YUUKA_OP_FLAG_ATTN_KV_STORE
			op.n[3], op.n[4] = C.uint64_t(a.HeadDim), C.uint64_t(a.RotDim)
			op.f[0], op.f[1] = C.float(a.Epsilon), C.float(a.RoPEBase)
			if err := p.check(a.NormWeight); err != nil {
				return err
			}
			if err := checkSpan(a.NormWeight, a.NormOff, uint64(a.HeadDim)*4, 4, "norm weight"); err != nil {
				return err
			}
			op.buf[4], op.off[4] = a.NormWeight.ptr, C.uint64_t(a.NormOff)
		} else {
			if a.NormWeight != nil || a.HeadDim != 0 || a.RotDim != 0 {
				return errors.New("hip: attention value projection takes no norm weights or head layout")
			}
			flags = C.YUUKA_OP_FLAG_F16_ACT | C.YUUKA_OP_FLAG_ATTN_KV_STORE
			op.n[3], op.n[4] = 0, 0
		}
	default:
		return fmt.Errorf("hip: unknown attention projection mode %d", a.Mode)
	}
	op.flags = C.uint32_t(flags)
	return p.add(op)
}

// PrefillPairVariant selects the paired narrow projection kernel form. The
// default runs the 16-channel-per-matrix paired kernel; PrefillPairWide runs
// the 64-output kernel that computes 32 channels of both matrices per wave,
// shares one activation operand across all four WMMA accumulators, and packs
// decoded generic weight spans directly into the operand layout. Both forms
// preserve the same K16 accumulation order and are bit-identical.
type PrefillPairVariant uint32

const (
	// PrefillPairDefault selects the 16-channel-per-matrix paired kernel.
	PrefillPairDefault PrefillPairVariant = 0
	// PrefillPairWide selects the wide 64-output paired kernel.
	PrefillPairWide PrefillPairVariant = PrefillPairVariant(RoutePrefillPairWide)
)

// AddPrefillQ8Pair appends two equal-shaped Q8_0 projections over a shared
// FP32 tile on gfx1151. WMMA rounds both operands to FP16 and accumulates
// in FP32. Both row-major FP32 outputs have rows*nOut values.
func (p *Plan) AddPrefillQ8Pair(a, b, x, outA, outB *Buffer, nIn, nOut, rows int64) error {
	return p.AddPrefillNarrowPairAt(a, 0, b, 0, x, 0, outA, 0, outB, 0, nIn, nOut, rows, tensor.Q8_0)
}

// AddPrefillNarrowPairAt appends two equal-shaped narrow projections over one
// shared FP32 activation tile. Supported weight dtypes are Q8_0, BF16, F16,
// F32, Q4_K, Q5_K, Q6_K, and IQ4_XS on gfx1151; both buffers must use the same
// dtype and shape.
func (p *Plan) AddPrefillNarrowPairAt(a *Buffer, aOff uint64, b *Buffer, bOff uint64,
	x *Buffer, xOff uint64, outA *Buffer, outAOff uint64, outB *Buffer, outBOff uint64,
	nIn, nOut, rows int64, dtype tensor.DType) error {
	return p.AddPrefillNarrowPairVariantAt(a, aOff, b, bOff, x, xOff, outA, outAOff,
		outB, outBOff, nIn, nOut, rows, dtype, PrefillPairDefault)
}

// AddPrefillNarrowPairVariantAt is AddPrefillNarrowPairAt with an explicit
// kernel variant. PrefillPairWide computes 32 channels of both matrices per
// wave and requires nOut divisible by 32; it decodes weight spans directly
// into the WMMA operand layout. Both variants preserve the same K16
// accumulation order and F16 rounding.
func (p *Plan) AddPrefillNarrowPairVariantAt(a *Buffer, aOff uint64, b *Buffer, bOff uint64,
	x *Buffer, xOff uint64, outA *Buffer, outAOff uint64, outB *Buffer, outBOff uint64,
	nIn, nOut, rows int64, dtype tensor.DType, variant PrefillPairVariant) error {
	if nIn <= 0 || nOut <= 0 || rows <= 0 {
		return fmt.Errorf("%w: hip: prefill narrow pair dimensions must be positive", ErrInvalidArgument)
	}
	switch variant {
	case PrefillPairDefault, PrefillPairWide:
	default:
		return fmt.Errorf("%w: hip: unknown prefill narrow pair variant %d", ErrInvalidArgument, variant)
	}
	// Dtype capability and K/N alignment validation belong to C++ yuuka_plan_add;
	// Go keeps only shape and handle prechecks so tables cannot drift.
	if err := p.check(a, b, x, outA, outB); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_PREFILL_Q8_0_PAIR}
	op.route = C.uint32_t(variant)
	op.buf[0], op.buf[1], op.buf[2], op.buf[3], op.buf[4] = a.ptr, b.ptr, x.ptr, outA.ptr, outB.ptr
	op.off[0], op.off[1], op.off[2] = C.uint64_t(aOff), C.uint64_t(bOff), C.uint64_t(xOff)
	op.off[3], op.off[4] = C.uint64_t(outAOff), C.uint64_t(outBOff)
	op.n[0], op.n[1], op.n[2] = C.uint64_t(nIn), C.uint64_t(nOut), C.uint64_t(rows)
	op.u[0], op.u[1] = C.uint32_t(dtype), C.uint32_t(dtype)
	return p.add(op)
}

func (p *Plan) addGemmBlasTypedAt(w *Buffer, wOff uint64, x16, out16, out *Buffer, outOff uint64, nIn, nOut, batch int64,
	dtype tensor.DType, route GemmPath, flags C.uint32_t) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	// Dtype validation (F16/BF16 only) is authoritative in C++ yuuka_plan_add.
	if err := p.check(w, x16, out16, out); err != nil {
		return err
	}
	want, err := dtype.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: rocBLAS GEMM shape: %w", err)
	}
	if wOff > w.bytes || int64(want)*nOut > int64(w.bytes-wOff) {
		return fmt.Errorf("hip: rocBLAS GEMM weight buffer holds %d bytes, want %d",
			w.bytes-wOff, int64(want)*nOut)
	}
	if batch*nIn*2 > int64(x16.bytes) {
		return fmt.Errorf("hip: rocBLAS GEMM activation buffer holds %d bytes, want %d",
			x16.bytes, batch*nIn*2)
	}
	if nOut*batch*2 > int64(out16.bytes) {
		return fmt.Errorf("hip: rocBLAS GEMM scratch buffer holds %d bytes, want %d",
			out16.bytes, nOut*batch*2)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.off[0] = C.uint64_t(wOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x16.ptr
	op.buf[2] = out.ptr
	op.buf[3] = out16.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.flags = flags
	if flags&C.YUUKA_OP_FLAG_BF16_SCRATCH != 0 {
		op.n[3] = C.uint64_t(out16.bytes)
	}
	op.u[0] = C.uint32_t(dtype)
	op.u[1] = C.uint32_t(route)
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

// AddQuantizeQ8TiledAt writes the tiled Q8 activation layout instead of
// row-major Q8_1 digits and block scales. The FP32 source must hold batch*nIn
// values, qs must hold the tiled bytes, and ds must remain a valid row-major
// scale buffer although no scales are written there in tiled mode.
func (p *Plan) AddQuantizeQ8TiledAt(x *Buffer, xOff uint64, qs, ds *Buffer, nIn, batch int64) error {
	if nIn <= 0 || batch <= 0 {
		return errors.New("hip: tiled Q8_1 dimensions must be positive")
	}
	if nIn%128 != 0 {
		return fmt.Errorf("hip: tiled Q8_1 width %d is not a multiple of 128", nIn)
	}
	if err := p.check(x, qs, ds); err != nil {
		return err
	}
	tiled, err := Q8TiledLayoutBytes(batch, nIn)
	if err != nil {
		return err
	}
	if xOff%4 != 0 || qs.bytes < tiled || ds.bytes < uint64(batch*(nIn/32))*8 ||
		xOff > x.bytes || uint64(batch)*uint64(nIn)*4 > x.bytes-xOff {
		return fmt.Errorf("hip: tiled Q8_1 buffer is too small or misaligned")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_QUANT_Q8_1,
		flags: C.uint32_t(QuantFlagQ8TiledOut)}
	op.off[0], op.buf[0] = C.uint64_t(xOff), x.ptr
	op.buf[1] = qs.ptr
	op.buf[2] = ds.ptr
	op.n[0], op.n[1] = C.uint64_t(nIn), C.uint64_t(batch)
	return p.add(op)
}

// AddSiluMulQuantQ8TiledAt writes the tiled Q8 layout of SiLU(gate)*up. The
// gate and up inputs are FP32, qs receives the tiled layout, and ds remains a
// valid row-major scale buffer that is not written in tiled mode.
func (p *Plan) AddSiluMulQuantQ8TiledAt(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64,
	qs, ds *Buffer, qsOff uint64, width, rows int64) error {
	if width <= 0 || rows <= 0 {
		return errors.New("hip: tiled SwiGLU Q8 dimensions must be positive")
	}
	if width%128 != 0 {
		return fmt.Errorf("hip: tiled SwiGLU Q8 width %d is not a multiple of 128", width)
	}
	if err := p.check(gate, up, qs, ds); err != nil {
		return err
	}
	tiled, err := Q8TiledLayoutBytes(rows, width)
	if err != nil {
		return err
	}
	f32Bytes := uint64(width) * uint64(rows) * 4
	if gateOff%16 != 0 || upOff%16 != 0 || qsOff%16 != 0 ||
		gateOff > gate.bytes || f32Bytes > gate.bytes-gateOff ||
		upOff > up.bytes || f32Bytes > up.bytes-upOff ||
		qsOff > qs.bytes || tiled > qs.bytes-qsOff ||
		ds.bytes < uint64(rows*(width/32))*8 {
		return errors.New("hip: tiled SwiGLU Q8 buffer is too small or misaligned")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_SILU_MUL_QUANT_Q8_1,
		flags: C.uint32_t(QuantFlagQ8TiledOut)}
	op.buf[0], op.off[0] = gate.ptr, C.uint64_t(gateOff)
	op.buf[1], op.off[1] = up.ptr, C.uint64_t(upOff)
	op.buf[2], op.off[2] = qs.ptr, C.uint64_t(qsOff)
	op.buf[3] = ds.ptr
	op.n[0], op.n[1] = C.uint64_t(width), C.uint64_t(rows)
	return p.add(op)
}

// AddSiluMulF16At writes F16 SiLU(gate)*up directly from FP32 gate and up
// inputs. The output is the round-to-nearest image of the FP32 SwiGLU result,
// matching AddSiluMul followed by AddCastF16At, and the three offsets are byte
// offsets into the respective buffers.
func (p *Plan) AddSiluMulF16At(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64,
	out *Buffer, outOff uint64, n int64) error {
	if n <= 0 {
		return errors.New("hip: SwiGLU F16 dimensions must be positive")
	}
	if err := p.check(gate, up, out); err != nil {
		return err
	}
	if gateOff%4 != 0 || upOff%4 != 0 || outOff%2 != 0 {
		return errors.New("hip: SwiGLU F16 offsets are misaligned")
	}
	f32Bytes := uint64(n) * 4
	if gateOff > gate.bytes || f32Bytes > gate.bytes-gateOff ||
		upOff > up.bytes || f32Bytes > up.bytes-upOff {
		return fmt.Errorf("hip: SwiGLU F16 input buffer is too small")
	}
	f16Bytes := uint64(n) * 2
	if outOff > out.bytes || f16Bytes > out.bytes-outOff {
		return fmt.Errorf("hip: SwiGLU F16 output holds %d bytes, want %d",
			out.bytes-outOff, f16Bytes)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_SILU_MUL, flags: C.uint32_t(SiluMulFlagOutF16)}
	op.buf[0], op.off[0] = gate.ptr, C.uint64_t(gateOff)
	op.buf[1], op.off[1] = up.ptr, C.uint64_t(upOff)
	op.buf[2], op.off[2] = out.ptr, C.uint64_t(outOff)
	op.n[0] = C.uint64_t(n)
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
	return p.AddGemmMmqOffPolicyAt(w, wOff, qs, qsOff, ds, dsOff, out, outOff,
		nIn, nOut, batch, dtype, 0, 0)
}

// AddGemmMmqOffPolicyAt is AddGemmMmqOffAt with explicit MMQ tuning selectors:
// tileJOverride 0 selects the measured direct tile policy and 32 or 64 forces
// that tile; swizzleOverride 0 selects the measured swizzle policy, 1 forces
// swizzle on, and 2 forces it off. The planner resolves both selectors together
// with the measured direct-shape policy into the concrete ABI fields
// n[3]=direct, u[2]=tile_j, and u[3]=swizzle before yuuka_plan_add.
func (p *Plan) AddGemmMmqOffPolicyAt(w *Buffer, wOff uint64, qs *Buffer, qsOff uint64, ds *Buffer, dsOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType, tileJOverride, swizzleOverride uint32) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	traits := DTypeTraits(dtype)
	if !traits.Int8Digits || traits.MMQKAlign <= 0 || traits.MMQNAlign <= 0 {
		return fmt.Errorf("%w: hip: int8 GEMM supports K-quants, Q8_0, IQ4_NL, and IQ4_XS, got %s", ErrUnsupported, dtype)
	}
	if nIn%traits.MMQKAlign != 0 || nOut%traits.MMQNAlign != 0 {
		return fmt.Errorf("hip: int8 GEMM shape %d->%d violates K%%%d and N%%%d alignment",
			nIn, nOut, traits.MMQKAlign, traits.MMQNAlign)
	}
	decision, err := ResolveMMQDirectDecision(dtype, nIn, nOut, batch, tileJOverride, swizzleOverride)
	if err != nil {
		return err
	}
	// The direct layout reads its weight and activation spans with 16-byte
	// vector loads, so an unaligned byte offset rules the route out. The
	// native validator enforces the same precondition and the launcher no
	// longer falls back silently.
	if decision.Direct && (wOff%MMQDirectAlign != 0 || qsOff%MMQDirectAlign != 0) {
		decision.Direct = false
	}
	if dtype == tensor.Q8_0 && !decision.Direct {
		return fmt.Errorf("%w: hip: Q8_0 MMQ requires the direct layout (rows >= 64, K%%128 and N%%128 == 0), got %d->%d at %d rows",
			ErrUnsupported, nIn, nOut, batch)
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
	op.n[OpGemmNIn] = C.uint64_t(nIn)
	op.n[OpGemmNOut] = C.uint64_t(nOut)
	op.n[OpGemmRows] = C.uint64_t(batch)
	op.n[OpGemmLayoutOrScratch] = C.uint64_t(boolU64(decision.Direct))
	op.u[OpGemmDtype] = C.uint32_t(dtype)
	op.u[OpGemmPath] = C.uint32_t(GemmMMQ)
	op.u[OpGemmTileOrSchedule] = C.uint32_t(decision.TileJ)
	op.u[OpGemmThreadsOrPool] = C.uint32_t(boolU32(decision.Swizzle))
	return p.add(op)
}

// AddGemmMmqTiledAt appends a Q8_0 int8 MMQ GEMM reading the tiled Q8
// activation layout produced by AddGemmSwigluQ8TiledAt instead of row-major
// Q8_1 digits and scales. nIn and nOut must be multiples of 128 and batch must
// be at least 64; the result is bit-identical to the row-major Q8_0 MMQ path.
func (p *Plan) AddGemmMmqTiledAt(w *Buffer, wOff uint64, xTiled *Buffer, xTiledOff uint64,
	out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.addGemmMmqTiled(w, wOff, xTiled, xTiledOff, out, outOff, nIn, nOut,
		batch, dtype, GemmFlagMMQTiledAct, 4, 4, 0)
}

// AddGemmMmqTiledLegacyAt is AddGemmMmqTiledAt with the legacy direct Q8_0
// tile selected for A/B measurement instead of the W8A8 blocked kernel.
func (p *Plan) AddGemmMmqTiledLegacyAt(w *Buffer, wOff uint64, xTiled *Buffer, xTiledOff uint64,
	out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.addGemmMmqTiled(w, wOff, xTiled, xTiledOff, out, outOff, nIn, nOut,
		batch, dtype, GemmFlagMMQTiledAct|GemmFlagMMQTiledLegacy, 4, 4, 0)
}

// AddGemmMmqHcSiluF16At appends the W8A8 Q8_0 GEMM with a fused scaled-SiLU
// F16 epilogue: out[token,n] = half_rn(silu(v * scale)), matching
// AddHCScaleSiLUAt followed by AddCastF16At bit for bit. The tiled activation
// is read from xTiled, and out must hold batch*nOut F16 values with a 16-byte
// aligned offset. The fast hyper-connection down projection uses this op.
func (p *Plan) AddGemmMmqHcSiluF16At(w *Buffer, wOff uint64, xTiled *Buffer, xTiledOff uint64,
	out *Buffer, outOff uint64, nIn, nOut, batch int64, scale float32) error {
	if batch < 96 {
		return fmt.Errorf("hip: HC SILU_F16 GEMM needs at least 96 rows, got %d", batch)
	}
	if outOff%16 != 0 {
		return errors.New("hip: HC SILU_F16 output offset is misaligned")
	}
	return p.addGemmMmqTiled(w, wOff, xTiled, xTiledOff, out, outOff, nIn, nOut,
		batch, tensor.Q8_0, GemmFlagMMQTiledAct|GemmFlagMMQSiluF16, 16, 2, scale)
}

func (p *Plan) addGemmMmqTiled(w *Buffer, wOff uint64, xTiled *Buffer, xTiledOff uint64,
	out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType,
	flags uint32, outAlign, outElementBytes uint64, scale float32) error {
	if dtype != tensor.Q8_0 {
		return fmt.Errorf("hip: tiled Q8 MMQ supports Q8_0 weights, got %s", dtype)
	}
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: tiled Q8 GEMM dimensions must be positive")
	}
	if nIn%128 != 0 || nOut%128 != 0 || batch < 64 {
		return fmt.Errorf("hip: tiled Q8 GEMM needs K%%128 and N%%128 == 0 and at least 64 rows, got %d->%d at %d rows",
			nIn, nOut, batch)
	}
	if err := p.check(w, xTiled, out); err != nil {
		return err
	}
	if wOff%16 != 0 || xTiledOff%16 != 0 || outOff%outAlign != 0 {
		return errors.New("hip: tiled Q8 GEMM offsets are misaligned")
	}
	rowBytes, err := dtype.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: tiled Q8 GEMM shape: %w", err)
	}
	if wOff > w.bytes || uint64(rowBytes)*uint64(nOut) > w.bytes-wOff {
		return fmt.Errorf("hip: tiled Q8 GEMM weight buffer holds %d bytes, want %d",
			w.bytes-wOff, uint64(rowBytes)*uint64(nOut))
	}
	tiledBytes, err := Q8TiledLayoutBytes(batch, nIn)
	if err != nil {
		return err
	}
	if xTiledOff > xTiled.bytes || tiledBytes > xTiled.bytes-xTiledOff {
		return fmt.Errorf("hip: tiled Q8 GEMM activation buffer holds %d bytes, want %d at offset %d",
			xTiled.bytes, tiledBytes, xTiledOff)
	}
	outBytes := uint64(batch) * uint64(nOut) * outElementBytes
	if outOff > out.bytes || outBytes > out.bytes-outOff {
		return fmt.Errorf("hip: tiled Q8 GEMM output buffer holds %d bytes, want %d",
			out.bytes-outOff, outBytes)
	}
	decision, err := ResolveMMQDirectDecision(dtype, nIn, nOut, batch, 0, 0)
	if err != nil {
		return err
	}
	if !decision.Direct {
		return fmt.Errorf("%w: hip: tiled Q8 GEMM requires the direct layout, got %d->%d at %d rows",
			ErrUnsupported, nIn, nOut, batch)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM, flags: C.uint32_t(flags)}
	op.buf[0], op.off[0] = w.ptr, C.uint64_t(wOff)
	op.buf[1], op.off[1] = xTiled.ptr, C.uint64_t(xTiledOff)
	op.buf[2], op.off[2] = out.ptr, C.uint64_t(outOff)
	op.n[OpGemmNIn], op.n[OpGemmNOut], op.n[OpGemmRows] =
		C.uint64_t(nIn), C.uint64_t(nOut), C.uint64_t(batch)
	op.n[OpGemmLayoutOrScratch] = C.uint64_t(boolU64(decision.Direct))
	op.u[OpGemmDtype] = C.uint32_t(dtype)
	op.u[OpGemmPath] = C.uint32_t(GemmMMQ)
	op.u[OpGemmTileOrSchedule] = C.uint32_t(decision.TileJ)
	op.u[OpGemmThreadsOrPool] = C.uint32_t(boolU32(decision.Swizzle))
	if flags&GemmFlagMMQSiluF16 != 0 {
		op.f[0] = C.float(scale)
	}
	return p.add(op)
}

// AddGemmSwigluQ8TiledAt appends the fused Q8_0 gate/up MMQ pair writing
// SiLU(gate*x)*up directly in the tiled Q8 layout consumed by
// AddGemmMmqTiledAt. Both weight matrices are Q8_0 [nOut,nIn], qs/ds are the
// row-major Q8_1 activation pair of x, and out holds the tiled Q8 result. The
// quantization and arithmetic match the split MMQ pair plus
// AddSiluMulQuantQ8_1At tile for bit-exactness.
func (p *Plan) AddGemmSwigluQ8TiledAt(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64,
	qs *Buffer, qsOff uint64, ds *Buffer, dsOff uint64, out *Buffer, outOff uint64,
	nIn, nOut, batch int64, dtype tensor.DType) error {
	if dtype != tensor.Q8_0 {
		return fmt.Errorf("hip: fused tiled SwiGLU Q8 supports Q8_0 weights, got %s", dtype)
	}
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: fused tiled SwiGLU dimensions must be positive")
	}
	if nIn%128 != 0 || nOut%64 != 0 || batch < 64 {
		return fmt.Errorf("hip: fused tiled SwiGLU needs K%%128 and N%%64 == 0 and at least 64 rows, got %d->%d at %d rows",
			nIn, nOut, batch)
	}
	if err := p.check(gate, up, qs, ds, out); err != nil {
		return err
	}
	if gateOff%2 != 0 || upOff%2 != 0 || qsOff%16 != 0 || dsOff%8 != 0 || outOff%16 != 0 {
		return errors.New("hip: fused tiled SwiGLU offsets are misaligned")
	}
	rowBytes, err := tensor.Q8_0.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: fused tiled SwiGLU shape: %w", err)
	}
	weightBytes := uint64(rowBytes) * uint64(nOut)
	if gateOff > gate.bytes || weightBytes > gate.bytes-gateOff ||
		upOff > up.bytes || weightBytes > up.bytes-upOff {
		return errors.New("hip: fused tiled SwiGLU weight buffer is too small")
	}
	digitsBytes := uint64(batch) * uint64(nIn)
	if qsOff > qs.bytes || digitsBytes > qs.bytes-qsOff {
		return errors.New("hip: fused tiled SwiGLU activation buffer is too small")
	}
	scaleBytes := uint64(batch) * uint64(nIn/32) * 8
	if dsOff > ds.bytes || scaleBytes > ds.bytes-dsOff {
		return errors.New("hip: fused tiled SwiGLU scale buffer is too small")
	}
	tiledBytes, err := Q8TiledLayoutBytes(batch, nOut)
	if err != nil {
		return err
	}
	if outOff > out.bytes || tiledBytes > out.bytes-outOff {
		return fmt.Errorf("hip: fused tiled SwiGLU output holds %d bytes, want %d",
			out.bytes-outOff, tiledBytes)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM_SWIGLU_Q8_TILED}
	op.buf[0], op.off[0] = gate.ptr, C.uint64_t(gateOff)
	op.buf[1], op.off[1] = up.ptr, C.uint64_t(upOff)
	op.buf[2], op.off[2] = qs.ptr, C.uint64_t(qsOff)
	op.buf[3], op.off[3] = ds.ptr, C.uint64_t(dsOff)
	op.buf[4], op.off[4] = out.ptr, C.uint64_t(outOff)
	op.n[0], op.n[1], op.n[2] = C.uint64_t(nIn), C.uint64_t(nOut), C.uint64_t(batch)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddGemmSwigluAt appends one fused gate/up GEMM. Both weight buffers must
// have the same dtype and [n_out, n_in] shape, x is FP32, and out receives
// silu(gate*x) * (up*x) in FP32. The kernel does not materialize the two GEMM
// intermediates.
func (p *Plan) AddGemmSwigluAt(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.addGemmSwiglu(gate, gateOff, up, upOff, x, xOff, out, outOff, nIn, nOut, batch, dtype, false)
}

// AddGemmSwigluF16At appends the fused gate/up GEMM writing its SwiGLU result
// directly as F16 into out. The bytes are the round-to-nearest image of the
// FP32 SwiGLU result, matching AddGemmSwigluAt followed by AddCastF16At.
func (p *Plan) AddGemmSwigluF16At(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType) error {
	return p.addGemmSwiglu(gate, gateOff, up, upOff, x, xOff, out, outOff, nIn, nOut, batch, dtype, true)
}

func (p *Plan) addGemmSwiglu(gate *Buffer, gateOff uint64, up *Buffer, upOff uint64, x *Buffer, xOff uint64, out *Buffer, outOff uint64, nIn, nOut, batch int64, dtype tensor.DType, outF16 bool) error {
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
	if outF16 {
		if outOff%2 != 0 {
			return errors.New("hip: fused F16 GEMM output offset is unaligned")
		}
		if outOff > out.bytes || uint64(batch*nOut)*2 > out.bytes-outOff {
			return errors.New("hip: fused F16 GEMM output buffer is too small")
		}
		op.flags = C.uint32_t(GemmSwigluFlagOutF16)
	}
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
