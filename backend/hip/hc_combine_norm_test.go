//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestHCWriteNormQuantPlan pins the ABI 39 fused HC_WRITE_NORM_QUANT_Q8 plan
// marshalling: dimensions, inject dtype, stage selector, nine buffer slots,
// and offsets, plus client-side dimension and dtype rejection.
func TestHCWriteNormQuantPlan(t *testing.T) {
	dev := openTestDevice(t)
	const hidden, streams, rows = int64(128), int64(4), int64(1)
	width := hidden * streams
	rowBytes, err := tensor.Q8_0.RowBytes(width)
	mustHIP(t, err)
	residual := testBuffer(t, dev, int(rows*width*4)+16)
	subOut := testBuffer(t, dev, int(rows*hidden*4))
	inject := testBuffer(t, dev, int(rows*streams*4))
	normWeight := testBuffer(t, dev, int(streams*hidden*4))
	injectW := testBuffer(t, dev, int(4*rowBytes))
	injectOut := testBuffer(t, dev, int(rows*streams*4)+16)
	scales := testBuffer(t, dev, int(rows*streams*4))
	qs := testBuffer(t, dev, int(rows*width))
	ds := testBuffer(t, dev, int(rows*(width/32)*8))

	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	base := HCWriteNormQuantArgs{
		Residual:   BufferSlot{Buf: residual, Off: 16},
		SubOut:     BufferSlot{Buf: subOut},
		Inject:     BufferSlot{Buf: inject},
		NormWeight: BufferSlot{Buf: normWeight}, InjectW: BufferSlot{Buf: injectW},
		InjectOut: BufferSlot{Buf: injectOut, Off: 16}, Scales: BufferSlot{Buf: scales},
		QS: BufferSlot{Buf: qs}, DS: BufferSlot{Buf: ds},
		Hidden: hidden, Streams: streams, Rows: rows, Eps: 1e-6, InjectDType: tensor.Q8_0,
		Layout: Q8RowMajorLayout, Stage: HCReReadRow,
	}
	if err := plan.AddHCWriteNormQuantQ8(base); err != nil {
		t.Fatal(err)
	}
	badStreams := base
	badStreams.Streams = 2
	badStreams.Stage = HCStageRowLDS
	if err := plan.AddHCWriteNormQuantQ8(badStreams); err == nil {
		t.Fatal("fused HC write/norm/quant accepted a non-four-stream shape")
	}
	badDType := base
	badDType.InjectDType = tensor.F16
	badDType.Stage = HCStageRowLDS
	if err := plan.AddHCWriteNormQuantQ8(badDType); err == nil {
		t.Fatal("fused HC write/norm/quant accepted an unsupported inject dtype")
	}
	ops := plan.Ops()
	if len(ops) != 1 {
		t.Fatalf("plan holds %d operations, want 1", len(ops))
	}
	op := ops[0]
	if op.Code != opinfo.OpHCWriteNormQuantQ8 || op.N[0] != hidden || op.N[1] != streams ||
		op.N[2] != rows || op.U[0] != uint32(tensor.Q8_0) || op.U[1] != 1 {
		t.Fatalf("unexpected fused HC write/norm/quant op: %+v", op)
	}
	for i, want := range []uint64{16, 0, 0, 0, 0, 16, 0, 0, 0} {
		if op.Slots[i] == 0 || op.Offsets[i] != want {
			t.Fatalf("fused HC write/norm/quant slot %d = %+v, want offset %d", i, op.Slots, want)
		}
	}
}
