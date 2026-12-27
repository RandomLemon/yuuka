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

	"github.com/yuuka-ai/yuuka/tensor"
)

func (p *Plan) AddAttention(q, kCache, vCache, out, scores *Buffer, kvHeads, heads, headDim, kvDim, capacity int, scale float32) error {
	if err := p.check(q, kCache, vCache, out, scores); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ATTENTION}
	op.buf[0] = q.ptr
	op.buf[1] = kCache.ptr
	op.buf[2] = vCache.ptr
	op.buf[3] = out.ptr
	op.buf[4] = scores.ptr
	op.n[0] = C.uint64_t(kvHeads)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(headDim)
	op.n[3] = C.uint64_t(kvDim)
	op.u[0] = C.uint32_t(capacity)
	op.f[0] = C.float(scale)
	return p.add(op)
}

func (p *Plan) AddConv1D(state, weights, qkv, out *Buffer, channels, kernel int) error {
	if err := p.check(state, weights, qkv, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_CONV1D}
	op.buf[0] = state.ptr
	op.buf[1] = weights.ptr
	op.buf[2] = qkv.ptr
	op.buf[3] = out.ptr
	op.n[0] = C.uint64_t(channels)
	op.n[1] = C.uint64_t(kernel)
	return p.add(op)
}

func (p *Plan) AddGDNAt(state, q *Buffer, qOff uint64, k *Buffer, kOff uint64, v *Buffer, vOff uint64, alpha, beta, dt, a, out *Buffer, groups, heads, stateSize int) error {
	if err := p.check(state, q, k, v, alpha, beta, dt, a, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GDN}
	op.off[1] = C.uint64_t(qOff)
	op.off[2] = C.uint64_t(kOff)
	op.off[3] = C.uint64_t(vOff)
	op.buf[0] = state.ptr
	op.buf[1] = q.ptr
	op.buf[2] = k.ptr
	op.buf[3] = v.ptr
	op.buf[4] = alpha.ptr
	op.buf[5] = beta.ptr
	op.buf[6] = dt.ptr
	op.buf[7] = a.ptr
	op.buf[8] = out.ptr
	op.n[0] = C.uint64_t(groups)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(stateSize)
	return p.add(op)
}

// AddConvL2Norm appends the fused short convolution and L2 norm of a gated
// delta-net layer: out receives the SiLU of the convolution for every channel,
// and then its first qkChannels values are L2 normalized per group of stateSize,
// with qScale applied to the first qChannels of them. The convolution ring state
// in convState is advanced for every channel. channels and qkChannels must be
// multiples of 256 and stateSize must be 128; other shapes are rejected by the
// bridge with YUUKA_ERR_UNSUPPORTED.
func (p *Plan) AddConvL2Norm(convState, weights, qkv, out *Buffer, channels, kernel, qkChannels, qChannels, stateSize int, eps, qScale float32) error {
	if err := p.check(convState, weights, qkv, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_CONV_L2NORM}
	op.buf[0] = convState.ptr
	op.buf[1] = weights.ptr
	op.buf[2] = qkv.ptr
	op.buf[3] = out.ptr
	op.n[0] = C.uint64_t(channels)
	op.n[1] = C.uint64_t(kernel)
	op.n[2] = C.uint64_t(qkChannels)
	op.n[3] = C.uint64_t(qChannels)
	op.n[4] = C.uint64_t(stateSize)
	op.f[0] = C.float(eps)
	op.f[1] = C.float(qScale)
	return p.add(op)
}

// AddRecurrentTokenAt appends one token of a gated delta-net layer with the
// head's state held in registers. out receives the gated RMSNorm of the head,
// not the raw delta-net result: the operator fuses the decay, both S^T products,
// the rank-1 update, and the normalization, because the normalization reduces
// over the same head's values. state is [heads,stateSize,stateSize] FP32 and is
// updated in place; q and k are indexed by group, v, out, and gate by head.
// stateSize must be 128.
func (p *Plan) AddRecurrentTokenAt(state, q *Buffer, qOff uint64, k *Buffer, kOff uint64, v *Buffer, vOff uint64, alpha, beta, dt, a, out, normWeight, gate *Buffer, groups, heads, stateSize int, eps float32) error {
	return p.AddRecurrentTokenWithGate(state, q, qOff, k, kOff, v, vOff, alpha,
		beta, dt, a, out, normWeight, gate, groups, heads, stateSize, eps, GateSiLU)
}

// AddRecurrentTokenWithGate is AddRecurrentTokenAt with an explicit output gate activation.
func (p *Plan) AddRecurrentTokenWithGate(state, q *Buffer, qOff uint64, k *Buffer, kOff uint64, v *Buffer, vOff uint64, alpha, beta, dt, a, out, normWeight, gate *Buffer, groups, heads, stateSize int, eps float32, mode uint32) error {
	if err := p.check(state, q, k, v, alpha, beta, dt, a, out, normWeight, gate); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_RECURRENT_TOKEN}
	op.u[0] = C.uint32_t(mode)
	op.buf[0] = state.ptr
	op.buf[1] = q.ptr
	op.buf[2] = k.ptr
	op.buf[3] = v.ptr
	op.buf[4] = alpha.ptr
	op.buf[5] = beta.ptr
	op.buf[6] = dt.ptr
	op.buf[7] = a.ptr
	op.buf[8] = out.ptr
	op.buf[9] = normWeight.ptr
	op.buf[10] = gate.ptr
	op.off[1] = C.uint64_t(qOff)
	op.off[2] = C.uint64_t(kOff)
	op.off[3] = C.uint64_t(vOff)
	op.n[0] = C.uint64_t(groups)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(stateSize)
	op.f[0] = C.float(eps)
	return p.add(op)
}

// AddAttentionPrefillAt appends causal tiled attention for a prompt chunk.
func (p *Plan) AddAttentionPrefillAt(q *Buffer, qOff uint64, kCache, vCache, out *Buffer, outOff uint64, kvHeads, heads, headDim, kvDim, rows, capacity int, scale float32) error {
	if rows <= 0 || heads <= 0 || kvHeads <= 0 || headDim <= 0 || heads%kvHeads != 0 || kvDim != kvHeads*headDim || capacity < rows {
		return errors.New("hip: invalid prefill attention dimensions")
	}
	if headDim > 256 {
		return fmt.Errorf("hip: prefill attention head dimension %d exceeds 256: %w", headDim, ErrUnsupported)
	}
	if err := p.check(q, kCache, vCache, out); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ATTENTION_PREFILL}
	op.buf[0] = q.ptr
	op.buf[1] = kCache.ptr
	op.buf[2] = vCache.ptr
	op.buf[3] = out.ptr
	op.off[0] = C.uint64_t(qOff)
	op.off[3] = C.uint64_t(outOff)
	op.n[0] = C.uint64_t(kvHeads)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(headDim)
	op.n[3] = C.uint64_t(kvDim)
	op.n[4] = C.uint64_t(rows)
	op.u[0] = C.uint32_t(capacity)
	op.f[0] = C.float(scale)
	return p.add(op)
}

// KVRowBytes returns the stored byte size of one KV row for dtype.
func KVRowBytes(dtype tensor.DType, kvDim int64) (uint64, error) {
	if kvDim <= 0 {
		return 0, fmt.Errorf("hip: invalid KV row width %d", kvDim)
	}
	switch dtype {
	case tensor.F32:
		return uint64(kvDim) * 4, nil
	case tensor.F16:
		return uint64(kvDim) * 2, nil
	case tensor.Q8_0:
		return uint64((kvDim+31)/32) * 34, nil
	default:
		return 0, fmt.Errorf("%w: hip: unsupported KV dtype %s", ErrUnsupported, dtype)
	}
}

func checkKVDType(dtype tensor.DType, kvDim int64) error {
	_, err := KVRowBytes(dtype, kvDim)
	return err
}

// AddKVWritePagedFormatAt appends one K/V row write with an explicit pool dtype.
func (p *Plan) AddKVWritePagedFormatAt(k, v, kPool, vPool, table *Buffer, kvDim, capacity int64, blockSize int, dtype tensor.DType) error {
	return p.addKVWritePaged(k, v, kPool, vPool, table, kvDim, 1, capacity, blockSize, dtype, RouteKVWritePaged)
}

// AddKVWriteBatchPagedFormatAt appends rows K/V writes with an explicit pool
// dtype.
func (p *Plan) AddKVWriteBatchPagedFormatAt(k *Buffer, kOff uint64, v *Buffer, vOff uint64, kPool, vPool, table *Buffer, kvDim, rows, capacity int64, blockSize int, dtype tensor.DType) error {
	if kOff != 0 || vOff != 0 {
		return errors.New("hip: paged batch KV write does not take source offsets")
	}
	return p.addKVWritePaged(k, v, kPool, vPool, table, kvDim, rows, capacity, blockSize, dtype, RouteKVWritePagedBatch)
}

func (p *Plan) addKVWritePaged(k, v, kPool, vPool, table *Buffer, kvDim, rows, capacity int64, blockSize int, dtype tensor.DType, route uint32) error {
	if kvDim <= 0 || rows <= 0 || capacity < rows || blockSize <= 0 {
		return errors.New("hip: invalid paged KV write dimensions")
	}
	if int64(blockSize) > capacity {
		return errors.New("hip: paged KV block size exceeds capacity")
	}
	if err := checkKVDType(dtype, kvDim); err != nil {
		return err
	}
	if err := p.check(k, v, kPool, vPool, table); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_KV_WRITE, route: C.uint32_t(route)}
	op.buf[0] = k.ptr
	op.buf[1] = v.ptr
	op.buf[2] = kPool.ptr
	op.buf[3] = vPool.ptr
	op.buf[4] = table.ptr
	op.n[0] = C.uint64_t(kvDim)
	if route == RouteKVWritePagedBatch {
		op.n[1] = C.uint64_t(rows)
	}
	op.u[0] = C.uint32_t(blockSize)
	op.u[1] = C.uint32_t(capacity)
	op.u[2] = C.uint32_t(dtype)
	return p.add(op)
}

// AddAttentionPagedAt appends single-token attention through a block table.
// scoreStride is the per-head stride of the scores workspace (usually the
// maximum context); capacity bounds live positions. The workspace also holds the
// split-key partials, so it must be at least heads*ntiles*(headDim+2) floats with
// ntiles = ceil(scoreStride / tile); see decodeAttentionScratch in engine/gpu/qwen35.
// The pool is F32.
func (p *Plan) AddAttentionPagedAt(q, kPool, vPool, out, scores, table *Buffer, kvHeads, heads, headDim, kvDim, scoreStride, capacity, blockSize int, scale float32) error {
	return p.AddAttentionPagedFormatAt(q, kPool, vPool, out, scores, table, kvHeads, heads, headDim, kvDim, scoreStride, capacity, blockSize, scale, tensor.F32)
}

// AddAttentionPagedFormatAt appends single-token attention with an explicit
// pool dtype.
func (p *Plan) AddAttentionPagedFormatAt(q, kPool, vPool, out, scores, table *Buffer, kvHeads, heads, headDim, kvDim, scoreStride, capacity, blockSize int, scale float32, dtype tensor.DType) error {
	return p.addAttentionPaged(q, kPool, vPool, out, scores, table, kvHeads, heads,
		headDim, kvDim, scoreStride, capacity, blockSize, scale, dtype, false)
}

func (p *Plan) addAttentionPaged(q, kPool, vPool, out, scores, table *Buffer, kvHeads, heads, headDim, kvDim, scoreStride, capacity, blockSize int, scale float32, dtype tensor.DType, dense bool) error {
	if heads <= 0 || kvHeads <= 0 || headDim <= 0 || heads%kvHeads != 0 ||
		kvDim != kvHeads*headDim || capacity <= 0 ||
		blockSize <= 0 || blockSize > capacity || scoreStride < capacity {
		return errors.New("hip: invalid paged attention dimensions")
	}
	if headDim > 256 {
		return fmt.Errorf("hip: paged attention head dimension %d exceeds 256: %w", headDim, ErrUnsupported)
	}
	if err := checkKVDType(dtype, int64(kvDim)); err != nil {
		return err
	}
	if err := p.check(q, kPool, vPool, out, scores, table); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ATTENTION, route: C.uint32_t(RouteAttentionPaged)}
	op.buf[0] = q.ptr
	op.buf[1] = kPool.ptr
	op.buf[2] = vPool.ptr
	op.buf[3] = out.ptr
	op.buf[4] = scores.ptr
	op.buf[5] = table.ptr
	op.n[0] = C.uint64_t(kvHeads)
	op.n[1] = C.uint64_t(heads)
	op.n[2] = C.uint64_t(headDim)
	op.n[3] = C.uint64_t(kvDim)
	op.n[4] = C.uint64_t(scoreStride)
	op.u[0] = C.uint32_t(blockSize)
	op.u[1] = C.uint32_t(capacity)
	op.u[2] = C.uint32_t(dtype)
	if dense {
		op.u[3] = 1
	}
	op.f[0] = C.float(scale)
	return p.add(op)
}

// AddAttentionPrefillPagedAt appends causal tiled attention over a prompt chunk
// through a block table. The pool is F32.
func (p *Plan) AddAttentionPrefillPagedAt(q *Buffer, qOff uint64, kPool, vPool, out *Buffer, outOff uint64, table *Buffer, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize int, scale float32) error {
	return p.AddAttentionPrefillPagedFormatAt(q, qOff, kPool, vPool, out, outOff, table, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize, scale, tensor.F32)
}

// AddAttentionPrefillPagedBlasOffsetFormatAt selects the experimental FP16 KV
// attention path starting at the execution position plus displacement tokens.
func (p *Plan) AddAttentionPrefillPagedBlasOffsetFormatAt(q *Buffer, qOff uint64, kPool, vPool, out *Buffer, outOff uint64, table, scratch *Buffer, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize int, scale float32, displacement uint32) error {
	if rows <= 0 || heads <= 0 || kvHeads <= 0 || headDim <= 0 ||
		heads%kvHeads != 0 || kvDim != kvHeads*headDim || capacity < rows ||
		blockSize <= 0 || blockSize > capacity || headDim > 256 {
		return errors.New("hip: invalid BLAS attention shape")
	}
	if err := p.check(q, kPool, vPool, out, table, scratch); err != nil {
		return err
	}
	qElems := uint64(heads) * uint64(rows) * uint64(headDim)
	kvElems := uint64(kvHeads) * uint64(capacity) * uint64(headDim)
	scoreElems := uint64(heads) * uint64(rows) * uint64(capacity)
	want := 6*qElems + 4*kvElems + 6*scoreElems
	if scratch.bytes < want {
		return fmt.Errorf("hip: BLAS attention scratch %d < %d", scratch.bytes, want)
	}
	// The plan declares both routes: rocBLAS when the prefix threshold in f[2]
	// is met, and the tiled route otherwise. Declaring the fallback keeps the
	// dispatch from choosing a route the plan never asked for.
	op := C.yuuka_op{code: C.YUUKA_OP_ATTENTION_PREFILL, route: C.uint32_t(RouteAttentionPrefillPaged),
		flags: C.YUUKA_OP_FLAG_PREFILL_BLAS | C.YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED}
	op.buf[0], op.buf[1], op.buf[2], op.buf[3], op.buf[4], op.buf[5] =
		q.ptr, kPool.ptr, vPool.ptr, out.ptr, table.ptr, scratch.ptr
	op.off[0], op.off[3] = C.uint64_t(qOff), C.uint64_t(outOff)
	op.n[0], op.n[1], op.n[2], op.n[3], op.n[4] =
		C.uint64_t(kvHeads), C.uint64_t(heads), C.uint64_t(headDim), C.uint64_t(kvDim), C.uint64_t(rows)
	op.n[5] = C.uint64_t(displacement)
	op.u[0], op.u[1], op.u[2] = C.uint32_t(blockSize), C.uint32_t(capacity), C.uint32_t(tensor.F16)
	op.f[0] = C.float(scale)
	op.f[2] = C.float(AttentionPrefillBLASMinPrefix)
	return p.add(op)
}

// AddAttentionPrefillPagedFormatAt appends causal tiled attention with an
// explicit pool dtype.
func (p *Plan) AddAttentionPrefillPagedFormatAt(q *Buffer, qOff uint64, kPool, vPool, out *Buffer, outOff uint64, table *Buffer, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize int, scale float32, dtype tensor.DType) error {
	return p.addAttentionPrefillPaged(q, qOff, kPool, vPool, out, outOff, table,
		kvHeads, heads, headDim, kvDim, rows, capacity, blockSize, scale, dtype, false)
}

// AddAttentionPrefillPagedOffsetFormatAt appends gated attention starting at
// execution position plus displacement. It preserves dispatch for the parent
// chunk of displacement+rows and can force the scalar tiled implementation.
func (p *Plan) AddAttentionPrefillPagedOffsetFormatAt(q *Buffer, qOff uint64, kPool, vPool, out *Buffer, outOff uint64, table *Buffer, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize int, scale float32, dtype tensor.DType, displacement uint32, tiled bool) error {
	return p.addAttentionPrefillPagedFlag(q, qOff, kPool, vPool, out, outOff, table, nil,
		kvHeads, heads, headDim, kvDim, rows, capacity, blockSize, scale, dtype, displacement, false, tiled, 0)
}

// AddAttentionPrefillPagedSplitTypedAt appends gated prefill attention with
// borrowed split scratch and the storage dtype of both KV buffers. position is
// the execution position of the first query row and displacement is added to
// it; the Go planner resolves the measured split policy from those values and
// writes the concrete split flag before yuuka_plan_add. When the policy does
// not select the split route, the op carries the explicit single-pass flag
// value 0 and the borrowed scratch remains unused.
func (p *Plan) AddAttentionPrefillPagedSplitTypedAt(q *Buffer, qOff uint64, kPool, vPool, out *Buffer, outOff uint64, table, partial *Buffer, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize int, scale float32, dtype tensor.DType, position int64, displacement uint32) error {
	if partial == nil {
		return errors.New("hip: split attention scratch is nil")
	}
	splitFlag, err := attentionPrefillSplitFlag(AttentionPrefillSplitCount(int64(rows), dtype, position+int64(displacement), true))
	if err != nil {
		return err
	}
	return p.addAttentionPrefillPagedFlag(q, qOff, kPool, vPool, out, outOff, table, partial,
		kvHeads, heads, headDim, kvDim, rows, capacity, blockSize, scale, dtype, displacement, false, false, splitFlag)
}

// attentionPrefillSplitFlag maps a concrete split count to the ABI flag word.
// Zero splits means the explicit single-pass route (flag word 0); 1, 2, and 4
// select the corresponding PREFILL_SPLIT_* value.
func attentionPrefillSplitFlag(splits int) (uint32, error) {
	switch splits {
	case 0:
		return 0, nil
	case 1:
		return uint32(C.YUUKA_OP_FLAG_PREFILL_SPLIT_1), nil
	case 2:
		return uint32(C.YUUKA_OP_FLAG_PREFILL_SPLIT_2), nil
	case 4:
		return uint32(C.YUUKA_OP_FLAG_PREFILL_SPLIT_4), nil
	default:
		return 0, fmt.Errorf("hip: attention prefill split count %d is not 0, 1, 2, or 4", splits)
	}
}

func (p *Plan) addAttentionPrefillPaged(q *Buffer, qOff uint64, kPool, vPool, out *Buffer, outOff uint64, table *Buffer, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize int, scale float32, dtype tensor.DType, dense bool) error {
	return p.addAttentionPrefillPagedFlag(q, qOff, kPool, vPool, out, outOff, table, nil,
		kvHeads, heads, headDim, kvDim, rows, capacity, blockSize, scale, dtype, 0, dense, false, 0)
}

func (p *Plan) addAttentionPrefillPagedFlag(q *Buffer, qOff uint64, kPool, vPool, out *Buffer, outOff uint64, table, partial *Buffer, kvHeads, heads, headDim, kvDim, rows, capacity, blockSize int, scale float32, dtype tensor.DType, displacement uint32, dense, tiled bool, splitFlag uint32) error {
	if rows <= 0 || heads <= 0 || kvHeads <= 0 || headDim <= 0 || heads%kvHeads != 0 ||
		kvDim != kvHeads*headDim || capacity < rows ||
		blockSize <= 0 || blockSize > capacity {
		return errors.New("hip: invalid paged prefill attention dimensions")
	}
	if headDim > 256 {
		return fmt.Errorf("hip: paged prefill attention head dimension %d exceeds 256: %w", headDim, ErrUnsupported)
	}
	if err := checkKVDType(dtype, int64(kvDim)); err != nil {
		return err
	}
	if err := p.check(q, kPool, vPool, out, table); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_ATTENTION_PREFILL, route: C.uint32_t(RouteAttentionPrefillPaged), flags: C.uint32_t(splitFlag)}
	op.buf[0] = q.ptr
	op.buf[1] = kPool.ptr
	op.buf[2] = vPool.ptr
	op.buf[3] = out.ptr
	op.buf[4] = table.ptr
	if partial != nil {
		if err := p.check(partial); err != nil {
			return err
		}
		op.buf[6] = partial.ptr
	}
	op.off[0] = C.uint64_t(qOff)
	op.off[3] = C.uint64_t(outOff)
	op.n[OpAttentionPrefillKvHeads] = C.uint64_t(kvHeads)
	op.n[OpAttentionPrefillHeads] = C.uint64_t(heads)
	op.n[OpAttentionPrefillHeadDim] = C.uint64_t(headDim)
	op.n[OpAttentionPrefillKvDim] = C.uint64_t(kvDim)
	op.n[OpAttentionPrefillRows] = C.uint64_t(rows)
	op.n[5] = C.uint64_t(displacement)
	op.u[0] = C.uint32_t(blockSize)
	op.u[1] = C.uint32_t(capacity)
	op.u[2] = C.uint32_t(dtype)
	if dense {
		op.u[3] = 1
	}
	// The planner resolves the WMMA route: a caller-forced tiled route, or a
	// geometry the FP16 MMA kernel does not cover, sets the tiled flag. The
	// position thresholds the dispatch compares against the execution position
	// travel in f[1..3], so no measured constant stays in native code.
	if tiled || !AttentionPrefillWMMAEligible(int64(heads), int64(kvHeads), int64(headDim),
		int64(blockSize), dtype, false) {
		op.flags |= C.YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED
	}
	minRows, minPrefix, q8MinPosition := AttentionPrefillWMMAThresholds(dtype,
		int64(rows)+int64(displacement))
	op.f[0] = C.float(scale)
	op.f[1] = C.float(minRows)
	op.f[2] = C.float(minPrefix)
	op.f[3] = C.float(q8MinPosition)
	return p.add(op)
}

// GDNVariant selects the RECURRENT_CHUNK route for a 128-wide recurrence.
type GDNVariant uint32

const (
	// GDNDefault keeps the existing chunkwise (scratch), prepared, and
	// split-register selection.
	GDNDefault GDNVariant = 0
	// GDNRowSplit runs the fused per-value-head row-split kernel with its
	// windowed LDS prefetch and fused gated RMSNorm epilogue.
	GDNRowSplit GDNVariant = GDNVariant(RouteGDNRowSplit)
)

// RecurrentChunkArgs groups the per-layer tensors used by a gated delta-net
// prompt chunk.
type RecurrentChunkArgs struct {
	ConvState   *Buffer
	State       *Buffer
	QKV         *Buffer
	QKVOff      uint64
	Z           *Buffer
	ZOff        uint64
	Alpha       *Buffer
	Beta        *Buffer
	ConvWeights *Buffer
	DT          *Buffer
	A           *Buffer
	Norm        *Buffer
	Conv        *Buffer
	Out         *Buffer
	OutOff      uint64
	// Scratch holds two chunk x chunk matrices per 32-token chunk and head for
	// the chunkwise path. It is mutually exclusive with Prepared.
	Scratch *Buffer
	// Prepared holds FP32 Q, K, decay and beta during a 128-state recurrence.
	// With no scratch buffers, preparation runs inside the per-token core.
	Prepared *Buffer
	// Variant selects the row-split route. The default keeps the existing
	// chunk/prepared/split-register selection; GDNRowSplit runs the fused
	// per-value-head kernel and cannot be combined with Scratch or Prepared.
	Variant GDNVariant
	// DisableRowPairConv disables the K4 row-pair depthwise convolution path in
	// favor of the plain per-channel convolution (A/B opt-out; default false).
	DisableRowPairConv bool
	// ConvApplied reports that QKV holds the fused SSM projection's output:
	// every row is already convolved except the first three of each 32-token
	// tile, which stay raw, and Conv holds the convolved rows. The op patches
	// those tiles and updates the carry state from the raw rows instead of
	// running the standalone convolution. Kernel must be 4.
	ConvApplied bool

	Rows      int64
	Groups    int64
	Heads     int64
	StateSize int64
	ConvDim   int64
	Inner     int64
	Kernel    int64
	Eps       float32
	QScale    float32
}

// AddRecurrentChunkAt appends the fused convolution, gated delta-net state
// update, L2 normalization, and gated RMSNorm for one chunk. Rows must be
// positive and StateSize must be a power of two no larger than 1024.
func (p *Plan) AddRecurrentChunkAt(a RecurrentChunkArgs) error {
	return p.AddRecurrentChunkWithGate(a, GateSiLU)
}

// AddRecurrentChunkWithGate is AddRecurrentChunkAt with an explicit output gate activation.
func (p *Plan) AddRecurrentChunkWithGate(a RecurrentChunkArgs, mode uint32) error {
	if a.Rows <= 0 || a.Groups <= 0 || a.Heads <= 0 || a.StateSize <= 0 || a.Kernel < 2 ||
		a.Inner != a.Heads*a.StateSize || a.ConvDim != 2*a.Groups*a.StateSize+a.Inner ||
		a.StateSize&(a.StateSize-1) != 0 || a.StateSize > 1024 {
		return errors.New("hip: invalid recurrent chunk dimensions")
	}
	switch a.Variant {
	case GDNDefault:
	case GDNRowSplit:
		if a.StateSize != 128 {
			return errors.New("hip: row-split recurrent chunk requires a 128-wide state")
		}
		if a.Scratch != nil || a.Prepared != nil {
			return errors.New("hip: row-split recurrent chunk cannot use scratch or prepared buffers")
		}
	default:
		return fmt.Errorf("hip: unknown recurrent chunk variant %d", a.Variant)
	}
	if a.ConvState == nil || a.State == nil || a.QKV == nil || a.Z == nil || a.Alpha == nil ||
		a.Beta == nil || a.ConvWeights == nil || a.DT == nil || a.A == nil || a.Norm == nil ||
		a.Conv == nil || a.Out == nil {
		return errors.New("hip: recurrent chunk buffer is nil")
	}
	if a.ConvApplied && (a.Kernel != 4 || a.ConvDim%4 != 0) {
		return errors.New("hip: convolved recurrent chunk needs the four-tap kernel and a 4-aligned width")
	}
	if a.ConvApplied && (a.QKVOff%16 != 0 || a.OutOff%16 != 0) {
		return errors.New("hip: convolved recurrent chunk spans must be 16-byte aligned")
	}
	if err := p.check(a.ConvState, a.State, a.QKV, a.Z, a.Alpha, a.Beta, a.ConvWeights, a.DT, a.A, a.Norm, a.Conv, a.Out); err != nil {
		return err
	}
	if a.Scratch != nil {
		// Two chunk x chunk matrices per 32-token chunk of every head.
		chunks := (a.Rows + 31) / 32
		if got := int64(a.Scratch.Bytes() / 4); got < chunks*2*32*32*a.Heads {
			return fmt.Errorf("hip: recurrent chunk scratch holds %d elements, want %d",
				got, chunks*2*32*32*a.Heads)
		}
	}
	if a.Prepared != nil {
		if err := p.check(a.Prepared); err != nil {
			return err
		}
	}
	op := C.yuuka_op{code: C.YUUKA_OP_RECURRENT_CHUNK}
	op.route = C.uint32_t(a.Variant)
	op.u[1] = C.uint32_t(mode)
	if a.ConvApplied {
		op.flags |= C.YUUKA_OP_FLAG_SSM_CONV_APPLIED
	}
	op.buf[0] = a.ConvState.ptr
	op.buf[1] = a.State.ptr
	op.buf[2] = a.QKV.ptr
	op.buf[3] = a.Z.ptr
	op.buf[4] = a.Alpha.ptr
	op.buf[5] = a.Beta.ptr
	op.buf[6] = a.ConvWeights.ptr
	op.buf[7] = a.DT.ptr
	op.buf[8] = a.A.ptr
	op.buf[9] = a.Norm.ptr
	op.buf[10] = a.Out.ptr
	op.buf[11] = a.Conv.ptr
	op.off[2] = C.uint64_t(a.QKVOff)
	op.off[3] = C.uint64_t(a.ZOff)
	op.off[10] = C.uint64_t(a.OutOff)
	if a.Scratch != nil {
		op.buf[12] = a.Scratch.ptr
	}
	if a.Prepared != nil {
		op.buf[13] = a.Prepared.ptr
	}
	op.n[0] = C.uint64_t(a.Rows)
	op.n[1] = C.uint64_t(a.Groups)
	op.n[2] = C.uint64_t(a.Heads)
	op.n[3] = C.uint64_t(a.StateSize)
	op.n[4] = C.uint64_t(a.ConvDim)
	op.n[5] = C.uint64_t(a.Inner)
	op.u[0] = C.uint32_t(a.Kernel)
	if a.DisableRowPairConv {
		op.u[2] = 1
	}
	op.f[0] = C.float(a.Eps)
	op.f[1] = C.float(a.QScale)
	return p.add(op)
}
