//go:build hip && linux

package hip

import (
	"errors"

	"github.com/yuuka-ai/yuuka/tensor"
)

func (p *Plan) AddRMSNorm(src, weight, dst *Buffer, n int64, eps float32) error {
	return p.AddRMSNormAt(src, 0, weight, dst, 0, n, eps)
}

func (p *Plan) AddRMSNormAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, n int64, eps float32) error {
	return p.AddOp(RMSNormSpec{
		Cols: uint64(n),
		Eps:  eps,
		Slots: [3]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: weight},
			{Buf: dst, Off: dstOff},
		},
	})
}

func (p *Plan) AddL2NormAt(src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, heads, size int64, eps, scale float32) error {
	return p.AddOp(L2NormSpec{
		Heads:      uint64(heads),
		Size:       uint64(size),
		Stride:     uint64(size),
		Eps:        eps,
		ExtraScale: scale,
		// Slot 1 is not part of the L2NORM row, so it stays unbound.
		Slots: [3]BufferSlot{
			{Buf: src, Off: srcOff},
			{},
			{Buf: dst, Off: dstOff},
		},
	})
}

// AddGatedRMSNorm appends a gated RMSNorm with SiLU activation.
func (p *Plan) AddGatedRMSNorm(src, weight, gate, dst *Buffer, heads, size int64, eps float32) error {
	return p.AddGatedRMSNormWithGate(src, weight, gate, dst, heads, size, eps, GateSiLU)
}

// AddGatedRMSNormWithGate selects the activation applied to the gate buffer.
func (p *Plan) AddGatedRMSNormWithGate(src, weight, gate, dst *Buffer, heads, size int64, eps float32, mode uint32) error {
	return p.AddOp(GatedRMSNormSpec{
		Size:     uint64(size),
		Heads:    uint64(heads),
		Stride:   uint64(size),
		GateMode: mode,
		Eps:      eps,
		Slots: [4]BufferSlot{
			{Buf: src},
			{Buf: weight},
			{Buf: gate},
			{Buf: dst},
		},
	})
}

func (p *Plan) AddRMSNormHeadsAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, heads int, size, stride int64, eps float32) error {
	return p.AddOp(RMSNormHeadsSpec{
		Size:   uint64(size),
		Heads:  uint64(heads),
		Stride: uint64(stride),
		Eps:    eps,
		Slots: [3]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: weight},
			{Buf: dst, Off: dstOff},
		},
	})
}

func (p *Plan) AddRoPE(data *Buffer, heads, stride, headDim, rotDim int, base float32) error {
	return p.AddOp(RoPESpec{
		Heads:    uint64(heads),
		Stride:   uint64(stride),
		HeadDim:  uint64(headDim),
		RotDim:   uint64(rotDim),
		RopeBase: base,
		Slots:    [1]BufferSlot{{Buf: data}},
	})
}

func (p *Plan) AddSiluMul(gate, up, out *Buffer, n int64) error {
	return p.AddOp(SiluMulSpec{
		Elements: uint64(n),
		Slots: [3]BufferSlot{
			{Buf: gate},
			{Buf: up},
			{Buf: out},
		},
	})
}

func (p *Plan) Add(x, delta *Buffer, n int64) error {
	return p.AddOp(AddSpec{
		Elements: uint64(n),
		Slots: [2]BufferSlot{
			{Buf: x},
			{Buf: delta},
		},
	})
}

func (p *Plan) AddCopy(dst, src *Buffer, n int64) error {
	return p.AddCopyAt(dst, 0, src, 0, n)
}

// AddCopyAt appends an FP32 copy at byte offsets. Ranges in the same buffer
// must be disjoint or identical.
func (p *Plan) AddCopyAt(dst *Buffer, dstOff uint64, src *Buffer, srcOff uint64, n int64) error {
	// The native validator rejects a zero or overflowing count; it is checked
	// here as well because the overlap test below needs a sane count, and the
	// offsets must be FP32-aligned, which no native check covers.
	if n <= 0 || dstOff%4 != 0 || srcOff%4 != 0 {
		return errors.New("hip: invalid FP32 copy count or offset")
	}
	if dst.ptr == src.ptr && dstOff != srcOff && uint64(n) > (max(dstOff, srcOff)-min(dstOff, srcOff))/4 {
		return errors.New("hip: overlapping FP32 copy ranges")
	}
	return p.AddOp(CopySpec{
		Elements: uint64(n),
		Slots: [2]BufferSlot{
			{Buf: dst, Off: dstOff},
			{Buf: src, Off: srcOff},
		},
	})
}

func (p *Plan) AddScale(x *Buffer, n int64, scale float32) error {
	return p.AddOp(ScaleSpec{
		Elements: uint64(n),
		Scale:    scale,
		Slots:    [1]BufferSlot{{Buf: x}},
	})
}

// AddArgmax appends a row-wise lowest-index argmax over logits [rows, vocab].
// tokens receives one int32 per row and values, when non-nil, the maximum value.
// The reduction matches the host argmaxFloat32 rule: a tie keeps the lowest
// index and a NaN never replaces a finite best.
func (p *Plan) AddArgmax(logits *Buffer, logitsOff uint64, tokens *Buffer, tokensOff uint64,
	values *Buffer, valuesOff uint64, rows, vocab int64) error {
	return p.AddOp(ArgmaxSpec{
		Rows:  uint64(rows),
		Vocab: uint64(vocab),
		Slots: [3]BufferSlot{
			{Buf: logits, Off: logitsOff},
			{Buf: tokens, Off: tokensOff},
			{Buf: values, Off: valuesOff},
		},
	})
}

func (p *Plan) AddEmbedding(weights, out *Buffer, cols, rowBytes int64, dtype tensor.DType) error {
	return p.AddOp(EmbeddingSpec{
		Cols:     uint64(cols),
		RowBytes: uint64(rowBytes),
		Dtype:    dtype,
		Slots: [2]BufferSlot{
			{Buf: weights},
			{Buf: out},
		},
	})
}

// AddRMSNormBatchAt appends a row-wise RMSNorm over rows rows of cols values.
func (p *Plan) AddRMSNormBatchAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, rows, cols, srcStride, dstStride int64, eps float32) error {
	return p.AddOp(RMSNormBatchSpec{
		Cols:      uint64(cols),
		Rows:      uint64(rows),
		SrcStride: uint64(srcStride),
		DstStride: uint64(dstStride),
		Eps:       eps,
		Slots: [3]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: weight},
			{Buf: dst, Off: dstOff},
		},
	})
}

// AddRMSNormHeadsBatchAt appends per-head RMSNorm over a [rows, heads, stride]
// layout. The weight vector is head-sized.
func (p *Plan) AddRMSNormHeadsBatchAt(src *Buffer, srcOff uint64, weight *Buffer, dst *Buffer, dstOff uint64, rows, heads, size, stride int64, eps float32) error {
	return p.AddOp(RMSNormHeadsBatchSpec{
		Size:   uint64(size),
		Heads:  uint64(heads),
		Stride: uint64(stride),
		Rows:   uint64(rows),
		Eps:    eps,
		Slots: [3]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: weight},
			{Buf: dst, Off: dstOff},
		},
	})
}

// AddRoPEBatchAt appends RoPE to a [rows, heads, stride] chunk starting at the
// dynamic position supplied to Execute.
func (p *Plan) AddRoPEBatchAt(data *Buffer, dataOff uint64, rows, heads, stride, headDim, rotDim int, base float32, rowStride int64) error {
	return p.AddRoPEBatchOffsetAt(data, dataOff, rows, heads, stride, headDim, rotDim, base, rowStride, 0)
}

// AddRoPEBatchOffsetAt rotates the first row at the execution position plus
// displacement tokens. The remaining rows use consecutive positions.
func (p *Plan) AddRoPEBatchOffsetAt(data *Buffer, dataOff uint64, rows, heads, stride, headDim, rotDim int, base float32, rowStride int64, displacement uint32) error {
	return p.AddOp(RoPEBatchSpec{
		Heads:        uint64(heads),
		Stride:       uint64(stride),
		HeadDim:      uint64(headDim),
		RotDim:       uint64(rotDim),
		Rows:         uint64(rows),
		RowStride:    uint64(rowStride),
		Displacement: displacement,
		RopeBase:     base,
		Slots:        [1]BufferSlot{{Buf: data, Off: dataOff}},
	})
}

// AddEmbeddingBatchAt appends token-table row gathers for a prompt chunk.
func (p *Plan) AddEmbeddingBatchAt(weights, out, tokens *Buffer, outOff uint64, rows, cols, rowBytes, vocab int64, dtype tensor.DType) error {
	return p.AddOp(EmbeddingBatchSpec{
		Cols:     uint64(cols),
		Rows:     uint64(rows),
		RowBytes: uint64(rowBytes),
		Vocab:    uint64(vocab),
		Dtype:    dtype,
		Slots: [3]BufferSlot{
			{Buf: weights},
			{Buf: out, Off: outOff},
			{Buf: tokens},
		},
	})
}

// AddCastF16At appends an FP32-to-FP16 conversion of n contiguous elements.
func (p *Plan) AddCastF16At(src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, n int64) error {
	return p.AddOp(CastF16Spec{
		Elements: uint64(n),
		Slots: [2]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: dst, Off: dstOff},
		},
	})
}

// AddCastBF16At appends a round-to-nearest-even FP32-to-BF16 conversion.
func (p *Plan) AddCastBF16At(src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, n int64) error {
	return p.AddOp(CastBF16Spec{
		Elements: uint64(n),
		Slots: [2]BufferSlot{
			{Buf: src, Off: srcOff},
			{Buf: dst, Off: dstOff},
		},
	})
}
