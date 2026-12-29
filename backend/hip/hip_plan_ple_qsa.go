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
	return p.AddOp(QSAIndexerWriteSpec{
		IdxDim:       uint64(a.Dim),
		RotDim:       uint64(a.RotDim),
		Ratio:        uint64(a.Paging.Ratio),
		Rows:         uint64(a.Rows),
		Displacement: uint64(a.Paging.PositionOffset),
		BlockSize:    a.Paging.BlockSize,
		Capacity:     a.Paging.Capacity,
		PoolDtype:    a.Paging.DType,
		Eps:          a.Epsilon,
		RopeBase:     a.RoPEBase,
		Slots: [5]BufferSlot{
			{Buf: a.RawK, Off: a.RawOff},
			{Buf: a.Norm, Off: a.NormOff},
			{Buf: a.Tail, Off: a.TailOff},
			{Buf: a.Pool, Off: a.PoolOff},
			{Buf: a.Table, Off: a.TableOff},
		},
	})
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
	return p.AddOp(QSASelectSpec{
		IdxHeads:     uint64(a.Heads),
		IdxDim:       uint64(a.Dim),
		Ratio:        uint64(a.Paging.Ratio),
		Budget:       uint64(a.Budget),
		Rows:         uint64(a.Rows),
		Displacement: uint64(a.Paging.PositionOffset),
		BlockSize:    a.Paging.BlockSize,
		Capacity:     a.Paging.Capacity,
		PoolDtype:    a.Paging.DType,
		StripRows:    strip,
		Slots: [5]BufferSlot{
			{Buf: a.Query, Off: a.QueryOff},
			{Buf: a.Pool, Off: a.PoolOff},
			{Buf: a.Table, Off: a.TableOff},
			{Buf: a.Selected, Off: a.SelectedOff},
			{Buf: a.Scratch, Off: a.ScratchOff},
		},
	})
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
// completed blocks and the visible open tail. The variant selects the base row
// or one of the two A/B route rows, and every row has a generated spec.
func (p *Plan) AddQSAAttention(a QSAAttentionArgs) error {
	if a.KVHeads <= 0 || a.Heads <= 0 || a.Dim <= 0 || a.Budget <= 0 || a.Rows <= 0 || a.Paging.Ratio <= 0 {
		return errors.New("hip: invalid QSA attention dimensions")
	}
	var flags uint32
	if a.SingleRow {
		flags = uint32(C.YUUKA_OP_FLAG_QSA_SINGLE_ROW)
	}
	var fast float32
	if a.Fast {
		fast = 1
	}
	slots := [7]BufferSlot{
		{Buf: a.Query, Off: a.QueryOff},
		{Buf: a.KeyPool, Off: a.KeyOff},
		{Buf: a.ValuePool, Off: a.ValueOff},
		{Buf: a.Output, Off: a.OutputOff},
		{Buf: a.Table, Off: a.TableOff},
		{Buf: a.Selected, Off: a.SelectedOff},
		{Buf: a.Scratch, Off: a.ScratchOff},
	}
	switch a.Variant {
	case QSADefault:
		return p.AddOp(QSAAttentionSpec{
			KvHeads:      uint64(a.KVHeads),
			Heads:        uint64(a.Heads),
			HeadDim:      uint64(a.Dim),
			Ratio:        uint64(a.Paging.Ratio),
			Budget:       uint64(a.Budget),
			Rows:         uint64(a.Rows),
			BlockSize:    a.Paging.BlockSize,
			Capacity:     a.Paging.Capacity,
			PoolDtype:    a.Paging.DType,
			Displacement: a.Paging.PositionOffset,
			Scale:        a.Scale,
			FastFlag:     fast,
			Slots:        slots,
			Flags:        flags,
		})
	case QSALegacy:
		return p.AddOp(QSAAttentionLegacySpec{
			KvHeads:      uint64(a.KVHeads),
			Heads:        uint64(a.Heads),
			HeadDim:      uint64(a.Dim),
			Ratio:        uint64(a.Paging.Ratio),
			Budget:       uint64(a.Budget),
			Rows:         uint64(a.Rows),
			BlockSize:    a.Paging.BlockSize,
			Capacity:     a.Paging.Capacity,
			PoolDtype:    a.Paging.DType,
			Displacement: a.Paging.PositionOffset,
			Scale:        a.Scale,
			FastFlag:     fast,
			Slots:        slots,
			Flags:        flags,
		})
	case QSAPipeUnsplit:
		return p.AddOp(QSAAttentionPipeUnsplitSpec{
			KvHeads:      uint64(a.KVHeads),
			Heads:        uint64(a.Heads),
			HeadDim:      uint64(a.Dim),
			Ratio:        uint64(a.Paging.Ratio),
			Budget:       uint64(a.Budget),
			Rows:         uint64(a.Rows),
			BlockSize:    a.Paging.BlockSize,
			Capacity:     a.Paging.Capacity,
			PoolDtype:    a.Paging.DType,
			Displacement: a.Paging.PositionOffset,
			Scale:        a.Scale,
			FastFlag:     fast,
			Slots:        slots,
			Flags:        flags,
		})
	default:
		return fmt.Errorf("hip: unknown QSA attention variant %d", a.Variant)
	}
}
