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

// AddPLEDequantAt unpacks staged PLE rows in IQ4_NL, Q8_0, BF16, F16, or F32 to FP32.
func (p *Plan) AddPLEDequantAt(src, dst *Buffer, srcOff, dstOff uint64, cols, rows int64, dtype tensor.DType) error {
	if cols <= 0 || rows <= 0 {
		return errors.New("hip: invalid PLE packed row dimensions")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_PLE_DEQUANT}
	op.n[0], op.n[1], op.u[0] = C.uint64_t(cols), C.uint64_t(rows), C.uint32_t(dtype)
	return p.addWithBuffers(op, []uint64{srcOff, dstOff}, src, dst)
}

// AddPLEGateMulAt broadcasts the values through a signed-square-root sigmoid
// gate computed independently for each row and stream.
func (p *Plan) AddPLEGateMulAt(keys, queries, values, out *Buffer, keyOff, queryOff, valueOff, outOff uint64, hidden, streams, rows int64) error {
	if hidden <= 0 || streams <= 0 || rows <= 0 {
		return errors.New("hip: invalid PLE gate dimensions")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_PLE_GATE_MUL}
	op.n[0], op.n[1], op.n[2] = C.uint64_t(hidden), C.uint64_t(streams), C.uint64_t(rows)
	return p.addWithBuffers(op, []uint64{keyOff, queryOff, valueOff, outOff}, keys, queries, values, out)
}

// PLEConvArgs describes a causal depthwise convolution and its in-place
// residual and history. Offsets are byte offsets into the associated buffers.
type PLEConvArgs struct {
	Residual, Gated, Input, History, Weights *Buffer
	ResidualOff, GatedOff, InputOff          uint64
	HistoryOff, WeightOff                    uint64
	Width, Rows, Kernel, Dilation            int64
	WeightDType                              tensor.DType
}

// AddPLEConvAddAt adds both the gated values and the SiLU convolution output
// to the residual and advances the time-major history.
func (p *Plan) AddPLEConvAddAt(a PLEConvArgs) error {
	if a.Width <= 0 || a.Rows <= 0 || a.Kernel < 2 || a.Dilation <= 0 {
		return errors.New("hip: invalid PLE convolution dimensions")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_PLE_CONV_ADD}
	op.n[0], op.n[1] = C.uint64_t(a.Width), C.uint64_t(a.Rows)
	op.n[2], op.n[3] = C.uint64_t(a.Kernel), C.uint64_t(a.Dilation)
	op.u[0] = C.uint32_t(a.WeightDType)
	return p.addWithBuffers(op, []uint64{a.ResidualOff, a.GatedOff, a.InputOff, a.HistoryOff, a.WeightOff},
		a.Residual, a.Gated, a.Input, a.History, a.Weights)
}

// QSAPaging describes a pool's logical token capacity and common block table
// geometry. PositionOffset is added to the runtime token position.
type QSAPaging struct {
	BlockSize, Capacity uint32
	PositionOffset      uint32
	Ratio               int64
	DType               tensor.DType
}

// QSAIndexerWriteArgs describes raw indexer keys and the persistent tail and
// pool. Offsets are byte offsets into the associated buffers.
type QSAIndexerWriteArgs struct {
	RawK, Norm, Tail, Pool, Table *Buffer
	RawOff, NormOff, TailOff      uint64
	PoolOff, TableOff             uint64
	Dim, RotDim, Rows             int64
	Epsilon, RoPEBase             float32
	Paging                        QSAPaging
}

// AddQSAIndexerWrite appends indexer block compression and tail maintenance.
func (p *Plan) AddQSAIndexerWrite(a QSAIndexerWriteArgs) error {
	if a.Dim <= 0 || a.RotDim <= 0 || a.Rows <= 0 || a.Paging.Ratio < 2 {
		return errors.New("hip: invalid QSA indexer dimensions")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_QSA_INDEXER_WRITE}
	op.n[0], op.n[1] = C.uint64_t(a.Dim), C.uint64_t(a.RotDim)
	op.n[2], op.n[3] = C.uint64_t(a.Paging.Ratio), C.uint64_t(a.Rows)
	op.n[4] = C.uint64_t(a.Paging.PositionOffset)
	setQSAPaging(&op, a.Paging)
	op.f[0], op.f[1] = C.float(a.Epsilon), C.float(a.RoPEBase)
	return p.addWithBuffers(op, []uint64{a.RawOff, a.NormOff, a.TailOff, a.PoolOff, a.TableOff},
		a.RawK, a.Norm, a.Tail, a.Pool, a.Table)
}

// QSASelectArgs describes normalized, rotated indexer queries and the
// selection output. A zero StripRows uses min(Rows, 16).
type QSASelectArgs struct {
	Query, Pool, Table, Selected, Scratch *Buffer
	QueryOff, PoolOff, TableOff           uint64
	SelectedOff, ScratchOff               uint64
	Heads, Dim, Budget, Rows              int64
	StripRows                             uint32
	Paging                                QSAPaging
}

// AddQSASelect appends deterministic block selection. Scratch holds
// StripRows*Capacity/Ratio floats for the current strip of indexer scores.
func (p *Plan) AddQSASelect(a QSASelectArgs) error {
	if a.Heads <= 0 || a.Dim <= 0 || a.Budget <= 0 || a.Rows <= 0 || a.Paging.Ratio <= 0 {
		return errors.New("hip: invalid QSA selection dimensions")
	}
	strip := a.StripRows
	if strip == 0 {
		strip = uint32(min(a.Rows, 16))
	}
	op := C.yuuka_op{code: C.YUUKA_OP_QSA_SELECT}
	op.n[0], op.n[1] = C.uint64_t(a.Heads), C.uint64_t(a.Dim)
	op.n[2], op.n[3] = C.uint64_t(a.Paging.Ratio), C.uint64_t(a.Budget)
	op.n[4], op.n[5] = C.uint64_t(a.Rows), C.uint64_t(a.Paging.PositionOffset)
	setQSAPaging(&op, a.Paging)
	op.u[3] = C.uint32_t(strip)
	return p.addWithBuffers(op, []uint64{a.QueryOff, a.PoolOff, a.TableOff, a.SelectedOff, a.ScratchOff},
		a.Query, a.Pool, a.Table, a.Selected, a.Scratch)
}

// QSADecodeSplits is the number of partial softmax results in split decode.
const QSADecodeSplits = C.YUUKA_QSA_DECODE_SPLITS

// QSAVariant selects the fast-tier 8:1 F16 256-wide attention implementation.
type QSAVariant uint32

const (
	// QSADefault selects the P5.3 software-pipelined dense and sparse packed
	// tiles on the fast route.
	QSADefault QSAVariant = 0
	// QSALegacy keeps the pre-P5.3 dense WMMA route and four-query sparse tile
	// for A/B measurement.
	QSALegacy QSAVariant = QSAVariant(C.YUUKA_ROUTE_QSA_LEGACY)
	// QSAPipeUnsplit keeps the P5.3 software-pipelined dense and sparse packed
	// tiles but disables the pre-budget dense split for A/B measurement.
	QSAPipeUnsplit QSAVariant = QSAVariant(C.YUUKA_ROUTE_QSA_PIPE_UNSPLIT)
)

// QSAAttentionArgs describes interleaved queries and output gates plus main
// KV and the selected logical blocks. Non-nil Scratch enables single-row
// split decode and stores QSADecodeSplits*Heads*(Dim+2) floats. Fast selects
// the measured sparse WMMA prefill tile where the head group and position allow
// it; the default keeps the scalar kernel that the bitwise reference uses.
// SingleRow keeps the single-row sparse tile for the 8:1 group instead of the
// four-query packed tile (A/B measurement only). Variant selects the P5.3
// software-pipelined fast route or the pre-P5.3 legacy route.
type QSAAttentionArgs struct {
	Query, KeyPool, ValuePool, Output, Table, Selected, Scratch *Buffer
	QueryOff, KeyOff, ValueOff, OutputOff                       uint64
	TableOff, SelectedOff, ScratchOff                           uint64
	KVHeads, Heads, Dim, Budget, Rows                           int64
	Scale                                                       float32
	Paging                                                      QSAPaging
	Fast                                                        bool
	SingleRow                                                   bool
	Variant                                                     QSAVariant
}

// AddQSAAttention appends gated sparse paged attention over the selected
// completed blocks and the visible open tail.
func (p *Plan) AddQSAAttention(a QSAAttentionArgs) error {
	if a.KVHeads <= 0 || a.Heads <= 0 || a.Dim <= 0 || a.Budget <= 0 || a.Rows <= 0 || a.Paging.Ratio <= 0 {
		return errors.New("hip: invalid QSA attention dimensions")
	}
	switch a.Variant {
	case QSADefault, QSALegacy, QSAPipeUnsplit:
	default:
		return fmt.Errorf("hip: unknown QSA attention variant %d", a.Variant)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_QSA_ATTENTION}
	op.route = C.uint32_t(a.Variant)
	op.n[0], op.n[1], op.n[2] = C.uint64_t(a.KVHeads), C.uint64_t(a.Heads), C.uint64_t(a.Dim)
	op.n[3], op.n[4], op.n[5] = C.uint64_t(a.Paging.Ratio), C.uint64_t(a.Budget), C.uint64_t(a.Rows)
	setQSAPaging(&op, a.Paging)
	op.u[3] = C.uint32_t(a.Paging.PositionOffset)
	op.f[0] = C.float(a.Scale)
	if a.Fast {
		op.f[1] = 1
	}
	if a.SingleRow {
		op.flags = C.YUUKA_OP_FLAG_QSA_SINGLE_ROW
	}
	buffers := []*Buffer{a.Query, a.KeyPool, a.ValuePool, a.Output, a.Table, a.Selected}
	offsets := []uint64{a.QueryOff, a.KeyOff, a.ValueOff, a.OutputOff, a.TableOff, a.SelectedOff}
	if a.Scratch != nil {
		buffers = append(buffers, a.Scratch)
		offsets = append(offsets, a.ScratchOff)
	}
	return p.addWithBuffers(op, offsets, buffers...)
}

func setQSAPaging(op *C.yuuka_op, paging QSAPaging) {
	op.u[0], op.u[1], op.u[2] = C.uint32_t(paging.BlockSize), C.uint32_t(paging.Capacity), C.uint32_t(paging.DType)
}
