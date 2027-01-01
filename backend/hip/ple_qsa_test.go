//go:build hip && linux

package hip

import (
	"bytes"
	"encoding/binary"
	"errors"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestPLEPlan(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	const hidden, streams, rows = 4, 2, 1
	packed := testFloats(t, dev, []float32{1, 2, 3, 4})
	values := testBuffer(t, dev, hidden*4)
	qk := testFloats(t, dev, make([]float32, hidden*streams))
	gated := testBuffer(t, dev, hidden*streams*4)
	residual := testFloats(t, dev, make([]float32, hidden*streams))
	weights := testFloats(t, dev, make([]float32, hidden*streams*2))
	history := testFloats(t, dev, make([]float32, hidden*streams))
	inputValues := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	input := testFloats(t, dev, inputValues)
	p, err := dev.NewPlan()
	mustHIP(t, err)
	defer p.Close()
	mustHIP(t, p.AddOp(PLEDequantSpec{
		Cols: uint64(hidden), Rows: uint64(rows), Dtype: tensor.F32,
		Slots: [2]BufferSlot{{Buf: packed}, {Buf: values}},
	}))
	mustHIP(t, p.AddOp(PLEGateMulSpec{
		Hidden: uint64(hidden), Streams: uint64(streams), Rows: uint64(rows),
		Slots: [4]BufferSlot{{Buf: qk}, {Buf: qk}, {Buf: values}, {Buf: gated}},
	}))
	mustHIP(t, p.AddOp(PLEConvAddSpec{
		Width: uint64(hidden * streams), Rows: uint64(rows), Kernel: 2, Dilation: 1,
		WeightDtype: tensor.F32,
		Slots: [5]BufferSlot{
			{Buf: residual}, {Buf: gated}, {Buf: input}, {Buf: history}, {Buf: weights},
		},
	}))
	mustHIP(t, p.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())
	checkHIPFloats(t, dev, residual, []float32{0.5, 1, 1.5, 2, 0.5, 1, 1.5, 2}, 0)
	checkHIPFloats(t, dev, history, inputValues, 0)
}

func TestQSAPlan(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	const dim, rows, ratio, block = 2, 2, 2, 4
	raw := testFloats(t, dev, []float32{2, 0, 4, 0})
	norm := testFloats(t, dev, []float32{1, 1})
	tail := testBuffer(t, dev, (ratio-1)*dim*4)
	table := testInts(t, dev, []int32{0})
	indexPool := testFloats(t, dev, make([]float32, block/ratio*dim))
	p, err := dev.NewPlan()
	mustHIP(t, err)
	defer p.Close()
	paging := QSAPaging{BlockSize: block, Capacity: block, Ratio: ratio, DType: tensor.F32}
	mustHIP(t, p.AddQSAIndexerWrite(QSAIndexerWriteArgs{
		RawK: raw, Norm: norm, Tail: tail, Pool: indexPool, Table: table,
		Dim: dim, RotDim: dim, Rows: rows, Epsilon: 1e-6, RoPEBase: 1e7, Paging: paging,
	}))

	// Logical capacity may be shorter than one physical page. A selector
	// configured for that span still shares the same page with attention.
	paging.Capacity = rows
	selected := testInts(t, dev, []int32{-1, -1, -1})
	scores := testBuffer(t, dev, rows*rows/ratio*4)
	mustHIP(t, p.AddQSASelect(QSASelectArgs{
		Query: testFloats(t, dev, make([]float32, rows*dim)),
		Pool:  indexPool, Table: table, Selected: selected, Scratch: scores,
		Heads: 1, Dim: dim, Budget: 1, Rows: rows, SelectedOff: 4, Paging: paging,
	}))
	out := testBuffer(t, dev, rows*dim*4)
	mustHIP(t, p.AddQSAAttention(QSAAttentionArgs{
		Query:     testFloats(t, dev, make([]float32, rows*2*dim)),
		KeyPool:   testFloats(t, dev, make([]float32, block*dim)),
		ValuePool: testFloats(t, dev, []float32{2, 4, 6, 8, -99, -99, -99, -99}),
		Output:    out, Table: table, Selected: selected,
		KVHeads: 1, Heads: 1, Dim: dim, Budget: 1, Rows: rows,
		SelectedOff: 4, Scale: 1, Paging: paging,
	}))
	dynamic := testBuffer(t, dev, 8)
	if graph, err := p.CaptureGraph(stream, dynamic, true); !errors.Is(err, ErrUnsupported) {
		if graph != nil {
			mustHIP(t, graph.Close())
		}
		t.Fatalf("CaptureGraph error = %v, want ErrUnsupported", err)
	}
	mustHIP(t, p.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())
	checkHIPFloats(t, dev, indexPool, []float32{1.4142134, 0, 0, 0}, 1e-6)
	checkHIPFloats(t, dev, out, []float32{1, 2, 2, 3}, 1e-6)
}

// TestQSAVariantPlan pins the ABI 46/48 QSA_ATTENTION route selector: the
// production, legacy, and unsplit variants marshal to routes 0, 1, and 2, and
// an unknown variant is rejected before plan insertion.
func TestQSAVariantPlan(t *testing.T) {
	dev := openTestDevice(t)
	const dim, rows, ratio, block = 2, 2, 2, 4
	table := testInts(t, dev, []int32{0})
	selected := testInts(t, dev, []int32{0, 0})
	query := testFloats(t, dev, make([]float32, rows*2*dim))
	kpool := testFloats(t, dev, make([]float32, block*dim))
	vpool := testFloats(t, dev, make([]float32, block*dim))
	out := testBuffer(t, dev, rows*dim*4)
	paging := QSAPaging{BlockSize: block, Capacity: rows, Ratio: ratio, DType: tensor.F32}
	args := QSAAttentionArgs{
		Query: query, KeyPool: kpool, ValuePool: vpool, Output: out,
		Table: table, Selected: selected, KVHeads: 1, Heads: 1, Dim: dim,
		Budget: 1, Rows: rows, Scale: 1, Paging: paging,
	}
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	mustHIP(t, plan.AddQSAAttention(args))
	args.Variant = QSALegacy
	mustHIP(t, plan.AddQSAAttention(args))
	args.Variant = QSAPipeUnsplit
	mustHIP(t, plan.AddQSAAttention(args))
	ops := plan.Ops()
	if len(ops) != 3 || ops[0].Code != opinfo.OpQSAAttention || ops[0].Route != 0 ||
		ops[1].Code != opinfo.OpQSAAttention || ops[1].Route != opinfo.RouteQSALegacy ||
		ops[2].Code != opinfo.OpQSAAttention || ops[2].Route != opinfo.RouteQSAPipeUnsplit {
		t.Fatalf("unexpected QSA variant ops: %+v", ops)
	}
	args.Variant = QSAVariant(7)
	if err := plan.AddQSAAttention(args); err == nil {
		t.Fatal("AddQSAAttention accepted an unknown variant")
	}
}

func TestQSAPrefillStripPreservesTies(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()

	const rows, heads, dim, budget, position = 129, 4, 128, 5, 64
	const ratio, block, capacity = 4, 16, 256
	tableData := make([]int32, capacity/block)
	for i := range tableData {
		tableData[i] = int32(i)
	}
	table := testInts(t, dev, tableData)
	pool := testBuffer(t, dev, capacity/ratio*dim*2)
	poolData := make([]byte, capacity/ratio*dim*2)
	for i := 0; i < len(poolData); i += 2 {
		binary.LittleEndian.PutUint16(poolData[i:], 0x3c00)
	}
	mustHIP(t, dev.Upload(pool, poolData))
	queryData := make([]float32, rows*heads*dim)
	for i := 0; i < len(queryData); i += dim {
		// The FP32 accumulation loses the first 1 before cancellation.
		copy(queryData[i:], []float32{1 << 25, 1, -(1 << 25), 1})
	}
	query := testFloats(t, dev, queryData)
	for _, strip := range []uint32{16, 64, 128} {
		selected := testBuffer(t, dev, rows*budget*4)
		poison := make([]byte, rows*budget*4)
		for i := range poison {
			poison[i] = 0xff
		}
		mustHIP(t, dev.Upload(selected, poison))
		scratch := testBuffer(t, dev, int(strip)*capacity/ratio*4)
		plan, err := dev.NewPlan()
		mustHIP(t, err)
		defer plan.Close()
		mustHIP(t, plan.AddQSASelect(QSASelectArgs{
			Query: query, Pool: pool, Table: table, Selected: selected, Scratch: scratch,
			Heads: heads, Dim: dim, Budget: budget, Rows: rows, StripRows: strip,
			Paging: QSAPaging{BlockSize: block, Capacity: capacity, Ratio: ratio, DType: tensor.F16},
		}))
		mustHIP(t, plan.Execute(stream, 0, position, true, nil))
		mustHIP(t, stream.Synchronize())
		got := make([]byte, rows*budget*4)
		mustHIP(t, dev.Download(got, selected))
		for i := 0; i < rows*budget; i++ {
			if id := binary.LittleEndian.Uint32(got[i*4:]); id != uint32(i%budget) {
				t.Fatalf("strip %d row %d slot %d selected %d", strip, i/budget, i%budget, id)
			}
		}
	}
}

func TestQSAScoreWaveMatchesSingleRows(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	const rows, heads, dim, ratio = 39, 4, 128, 4
	const budget, block, capacity = 512, 16, 8192
	const stride = capacity / ratio
	pages := make([]int32, capacity/block)
	for i := range pages {
		pages[i] = int32(len(pages) - 1 - i)
	}
	table := testInts(t, dev, pages)
	keys := make([]byte, stride*dim*2)
	for i := 0; i < len(keys)/2; i++ {
		value := float32((73*i+i/17)%251-125) / 64
		binary.LittleEndian.PutUint16(keys[2*i:], tensor.Float32ToFloat16(value))
	}
	pool := testBuffer(t, dev, len(keys))
	mustHIP(t, dev.Upload(pool, keys))
	q := make([]float32, rows*heads*dim)
	for i := range q {
		if i/(heads*dim)%7 != 0 {
			q[i] = float32((37*i+i/19)%211-105) / 53
		}
	}
	query := testFloats(t, dev, q)
	for _, pos := range []uint32{2030, 7680} {
		run := func(batch int) []byte {
			t.Helper()
			scoreInit := bytes.Repeat([]byte{0xff}, rows*stride*4)
			idInit := bytes.Repeat([]byte{0xff}, rows*budget*4)
			scores := testBuffer(t, dev, len(scoreInit))
			ids := testBuffer(t, dev, len(idInit))
			mustHIP(t, dev.Upload(scores, scoreInit))
			mustHIP(t, dev.Upload(ids, idInit))
			plan, err := dev.NewPlan()
			mustHIP(t, err)
			defer plan.Close()
			for first := 0; first < rows; first += batch {
				mustHIP(t, plan.AddQSASelect(QSASelectArgs{
					Query: query, Pool: pool, Table: table, Selected: ids, Scratch: scores,
					Heads: heads, Dim: dim, Budget: budget, Rows: int64(batch), StripRows: uint32(batch),
					QueryOff: uint64(first * heads * dim * 4), SelectedOff: uint64(first * budget * 4),
					ScratchOff: uint64(first * stride * 4),
					Paging: QSAPaging{BlockSize: block, Capacity: capacity, Ratio: ratio,
						DType: tensor.F16, PositionOffset: uint32(first)},
				}))
			}
			mustHIP(t, plan.Execute(stream, 0, pos, true, nil))
			mustHIP(t, stream.Synchronize())
			mustHIP(t, dev.Download(scoreInit, scores))
			mustHIP(t, dev.Download(idInit, ids))
			// A zero query ties every visible block and picks the lowest IDs.
			for id := range min(budget, int(pos+1)/ratio) {
				if got := binary.LittleEndian.Uint32(idInit[4*id:]); got != uint32(id) {
					t.Fatalf("position %d batch %d tied slot %d got %d", pos, batch, id, got)
				}
			}
			return append(scoreInit, idInit...)
		}
		if !bytes.Equal(run(1), run(rows)) {
			t.Fatalf("position %d: batched scores, selected IDs or padding differ from single rows", pos)
		}
	}
}
