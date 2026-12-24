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

func (p *Plan) AddRMSNorm(src, weight, dst *Buffer, n int64, eps float32) error {
	return p.AddRMSNormAt(src, 0, weight, dst, 0, n, eps)
}

func (p *Plan) AddRMSNormAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, n int64, eps float32) error {
	if err := p.check(src, weight, dst); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_RMSNORM}
	op.buf[0] = src.ptr
	op.buf[1] = weight.ptr
	op.buf[2] = dst.ptr
	op.off[0] = C.uint64_t(srcOff)
	op.off[2] = C.uint64_t(dstOff)
	op.n[0] = C.uint64_t(n)
	op.f[0] = C.float(eps)
	return p.add(op)
}

func (p *Plan) AddL2NormAt(src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, heads, size int64, eps, scale float32) error {
	if err := p.check(src, dst); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_L2NORM}
	op.buf[0] = src.ptr
	op.buf[2] = dst.ptr
	op.off[0] = C.uint64_t(srcOff)
	op.off[2] = C.uint64_t(dstOff)
	op.n[0] = C.uint64_t(heads)
	op.n[1] = C.uint64_t(size)
	op.n[2] = C.uint64_t(size)
	op.f[0] = C.float(eps)
	op.f[1] = C.float(scale)
	return p.add(op)
}

// AddGatedRMSNorm appends a gated RMSNorm with SiLU activation.
func (p *Plan) AddGatedRMSNorm(src, weight, gate, dst *Buffer, heads, size int64, eps float32) error {
	return p.AddGatedRMSNormWithGate(src, weight, gate, dst, heads, size, eps, GateSiLU)
}

// AddGatedRMSNormWithGate selects the activation applied to the gate buffer.
func (p *Plan) AddGatedRMSNormWithGate(src, weight, gate, dst *Buffer, heads, size int64, eps float32, mode uint32) error {
	if err := p.check(src, weight, gate, dst); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GATED_RMSNORM}
	op.u[0] = C.uint32_t(mode)
	op.buf[0] = src.ptr
	op.buf[1] = weight.ptr
	op.buf[2] = gate.ptr
	op.buf[3] = dst.ptr
	op.n[0] = C.uint64_t(size)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(size)
	op.f[0] = C.float(eps)
	return p.add(op)
}

func (p *Plan) AddRMSNormHeadsAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, heads int, size, stride int64, eps float32) error {
	if err := p.check(src, weight, dst); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_RMSNORM_HEADS}
	op.buf[0] = src.ptr
	op.buf[1] = weight.ptr
	op.buf[2] = dst.ptr
	op.off[0] = C.uint64_t(srcOff)
	op.off[2] = C.uint64_t(dstOff)
	op.n[0] = C.uint64_t(size)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(stride)
	op.f[0] = C.float(eps)
	return p.add(op)
}

func (p *Plan) AddRoPE(data *Buffer, heads, stride, headDim, rotDim int, base float32) error {
	if err := p.check(data); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ROPE}
	op.buf[0] = data.ptr
	op.n[0] = C.uint64_t(heads)
	op.n[1] = C.uint64_t(stride)
	op.n[2] = C.uint64_t(headDim)
	op.n[3] = C.uint64_t(rotDim)
	op.f[0] = C.float(base)
	return p.add(op)
}

func (p *Plan) AddSiluMul(gate, up, out *Buffer, n int64) error {
	if err := p.check(gate, up, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_SILU_MUL}
	op.buf[0] = gate.ptr
	op.buf[1] = up.ptr
	op.buf[2] = out.ptr
	op.n[0] = C.uint64_t(n)
	return p.add(op)
}

func (p *Plan) Add(x, delta *Buffer, n int64) error {
	if err := p.check(x, delta); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ADD}
	op.buf[0] = x.ptr
	op.buf[1] = delta.ptr
	op.n[0] = C.uint64_t(n)
	return p.add(op)
}

func (p *Plan) AddCopy(dst, src *Buffer, n int64) error {
	return p.AddCopyAt(dst, 0, src, 0, n)
}

// AddCopyAt appends an FP32 copy at byte offsets. Ranges in the same buffer
// must be disjoint or identical.
func (p *Plan) AddCopyAt(dst *Buffer, dstOff uint64, src *Buffer, srcOff uint64, n int64) error {
	if err := p.check(dst, src); err != nil {
		return err
	}
	if n <= 0 || dstOff%4 != 0 || srcOff%4 != 0 {
		return errors.New("hip: invalid FP32 copy count or offset")
	}
	if dst.ptr == src.ptr && dstOff != srcOff && uint64(n) > (max(dstOff, srcOff)-min(dstOff, srcOff))/4 {
		return errors.New("hip: overlapping FP32 copy ranges")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_COPY}
	op.buf[0] = dst.ptr
	op.buf[1] = src.ptr
	op.off[0] = C.uint64_t(dstOff)
	op.off[1] = C.uint64_t(srcOff)
	op.n[0] = C.uint64_t(n)
	return p.add(op)
}

func (p *Plan) AddScale(x *Buffer, n int64, scale float32) error {
	if err := p.check(x); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_SCALE}
	op.buf[0] = x.ptr
	op.n[0] = C.uint64_t(n)
	op.f[0] = C.float(scale)
	return p.add(op)
}

// AddArgmax appends a row-wise lowest-index argmax over logits [rows, vocab].
// tokens receives one int32 per row and values, when non-nil, the maximum value.
// The reduction matches the host argmaxFloat32 rule: a tie keeps the lowest
// index and a NaN never replaces a finite best.
func (p *Plan) AddArgmax(logits *Buffer, logitsOff uint64, tokens *Buffer, tokensOff uint64,
	values *Buffer, valuesOff uint64, rows, vocab int64) error {
	if rows <= 0 || vocab <= 0 {
		return errors.New("hip: invalid argmax dimensions")
	}
	if logitsOff%4 != 0 || tokensOff%4 != 0 || valuesOff%4 != 0 {
		return errors.New("hip: argmax offsets must be 4-byte aligned")
	}
	buffers := []*Buffer{logits, tokens}
	if values != nil {
		buffers = append(buffers, values)
	}
	if err := p.check(buffers...); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ARGMAX}
	op.buf[0] = logits.ptr
	op.buf[1] = tokens.ptr
	if values != nil {
		op.buf[2] = values.ptr
	}
	op.off[0] = C.uint64_t(logitsOff)
	op.off[1] = C.uint64_t(tokensOff)
	op.off[2] = C.uint64_t(valuesOff)
	op.n[0] = C.uint64_t(rows)
	op.n[1] = C.uint64_t(vocab)
	return p.add(op)
}

func (p *Plan) AddEmbedding(weights, out *Buffer, cols, rowBytes int64, dtype tensor.DType) error {
	if cols <= 0 || rowBytes <= 0 {
		return fmt.Errorf("hip: invalid embedding dimensions cols=%d row_bytes=%d", cols, rowBytes)
	}
	if !DTypeTraits(dtype).HIPDense {
		return fmt.Errorf("hip: embedding dtype %s is not supported", dtype)
	}
	want, err := dtype.RowBytes(cols)
	if err != nil {
		return fmt.Errorf("hip: embedding row width %d: %w", cols, err)
	}
	if int64(want) != rowBytes {
		return fmt.Errorf("hip: embedding row bytes %d, want %d for %s", rowBytes, want, dtype)
	}
	if err := p.check(weights, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_EMBEDDING}
	op.buf[0] = weights.ptr
	op.buf[1] = out.ptr
	op.n[0] = C.uint64_t(cols)
	op.n[1] = C.uint64_t(rowBytes)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddRMSNormBatchAt appends a row-wise RMSNorm over rows rows of cols values.
func (p *Plan) AddRMSNormBatchAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, rows, cols, srcStride, dstStride int64, eps float32) error {
	if rows <= 0 || cols <= 0 || srcStride < cols || dstStride < cols {
		return errors.New("hip: invalid batch RMSNorm dimensions")
	}
	if err := p.check(src, weight, dst); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_RMSNORM, route: C.uint32_t(RouteRMSNormBatch)}
	op.buf[0] = src.ptr
	op.buf[1] = weight.ptr
	op.buf[2] = dst.ptr
	op.off[0] = C.uint64_t(srcOff)
	op.off[2] = C.uint64_t(dstOff)
	op.n[0] = C.uint64_t(cols)
	op.n[1] = C.uint64_t(rows)
	op.n[2] = C.uint64_t(srcStride)
	op.n[3] = C.uint64_t(dstStride)
	op.f[0] = C.float(eps)
	return p.add(op)
}

// AddRMSNormHeadsBatchAt appends per-head RMSNorm over a [rows, heads, stride]
// layout. The weight vector is head-sized.
func (p *Plan) AddRMSNormHeadsBatchAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, rows, heads, size, stride int64, eps float32) error {
	if rows <= 0 || heads <= 0 || size <= 0 || stride < size {
		return errors.New("hip: invalid batch head RMSNorm dimensions")
	}
	if err := p.check(src, weight, dst); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_RMSNORM_HEADS, route: C.uint32_t(RouteRMSNormHeadsBatch)}
	op.buf[0] = src.ptr
	op.buf[1] = weight.ptr
	op.buf[2] = dst.ptr
	op.off[0] = C.uint64_t(srcOff)
	op.off[2] = C.uint64_t(dstOff)
	op.n[0] = C.uint64_t(size)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(stride)
	op.n[3] = C.uint64_t(rows)
	op.f[0] = C.float(eps)
	return p.add(op)
}

// AddRoPEBatchAt appends RoPE to a [rows, heads, stride] chunk starting at the
// dynamic position supplied to Execute.
func (p *Plan) AddRoPEBatchAt(data *Buffer, dataOff uint64, rows, heads, stride, headDim, rotDim int, base float32, rowStride int64) error {
	return p.AddRoPEBatchOffsetAt(data, dataOff, rows, heads, stride, headDim, rotDim, base, rowStride, 0)
}

// AddRoPEBatchOffsetAt rotates the first row at the execution position plus
// displacement tokens. The remaining rows use consecutive positions.
func (p *Plan) AddRoPEBatchOffsetAt(data *Buffer, dataOff uint64, rows, heads, stride, headDim, rotDim int, base float32, rowStride int64, displacement uint32) error {
	if rows <= 0 || heads <= 0 || rotDim <= 0 || rotDim%2 != 0 || rotDim > headDim || stride < headDim || rowStride < int64(heads*stride) {
		return errors.New("hip: invalid batch RoPE dimensions")
	}
	if err := p.check(data); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ROPE, route: C.uint32_t(RouteRoPEBatch)}
	op.buf[0] = data.ptr
	op.off[0] = C.uint64_t(dataOff)
	op.n[0] = C.uint64_t(heads)
	op.n[1] = C.uint64_t(stride)
	op.n[2] = C.uint64_t(headDim)
	op.n[3] = C.uint64_t(rotDim)
	op.n[4] = C.uint64_t(rows)
	op.n[5] = C.uint64_t(rowStride)
	op.u[0] = C.uint32_t(displacement)
	op.f[0] = C.float(base)
	return p.add(op)
}

// AddEmbeddingBatchAt appends token-table row gathers for a prompt chunk.
func (p *Plan) AddEmbeddingBatchAt(weights, out, tokens *Buffer, outOff uint64, rows, cols, rowBytes, vocab int64, dtype tensor.DType) error {
	if rows <= 0 || cols <= 0 || rowBytes <= 0 || vocab <= 0 {
		return errors.New("hip: invalid batch embedding dimensions")
	}
	if !DTypeTraits(dtype).HIPDense {
		return fmt.Errorf("hip: batch embedding dtype %s is not supported", dtype)
	}
	if want, err := dtype.RowBytes(cols); err != nil || int64(want) != rowBytes {
		return fmt.Errorf("hip: embedding row layout does not match dtype %s", dtype)
	}
	if err := p.check(weights, out, tokens); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_EMBEDDING, route: C.uint32_t(RouteEmbeddingBatch)}
	op.buf[0] = weights.ptr
	op.buf[1] = out.ptr
	op.buf[2] = tokens.ptr
	op.off[1] = C.uint64_t(outOff)
	op.n[0] = C.uint64_t(cols)
	op.n[1] = C.uint64_t(rows)
	op.n[2] = C.uint64_t(rowBytes)
	op.n[3] = C.uint64_t(vocab)
	op.u[0] = C.uint32_t(dtype)
	return p.add(op)
}

// AddCastF16At appends an FP32-to-FP16 conversion of n contiguous elements.
func (p *Plan) AddCastF16At(src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, n int64) error {
	return p.addCast16At(C.YUUKA_OP_CAST_F16, src, srcOff, dst, dstOff, n)
}

// AddCastBF16At appends a round-to-nearest-even FP32-to-BF16 conversion.
func (p *Plan) AddCastBF16At(src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, n int64) error {
	return p.addCast16At(C.YUUKA_OP_CAST_BF16, src, srcOff, dst, dstOff, n)
}

func (p *Plan) addCast16At(code C.uint32_t, src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, n int64) error {
	if n <= 0 {
		return errors.New("hip: cast element count must be positive")
	}
	if err := p.check(src, dst); err != nil {
		return err
	}
	op := C.yuuka_op{code: code}
	op.buf[0] = src.ptr
	op.buf[1] = dst.ptr
	op.off[0] = C.uint64_t(srcOff)
	op.off[1] = C.uint64_t(dstOff)
	op.n[0] = C.uint64_t(n)
	return p.add(op)
}
