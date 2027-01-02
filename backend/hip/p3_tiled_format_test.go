//go:build hip && linux

package hip

import (
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestP3TiledFormatPlan pins the ABI 42 plan helpers: tiled Q8 quantizers,
// the legacy and SILU_F16 tiled consumers, the tiled HC/MoE producers, and the
// F16 low-rank up/read-mix input. Each case checks the recorded fields, flags,
// slots, offsets, and client-side rejections.
func TestP3TiledFormatPlan(t *testing.T) {
	dev := openTestDevice(t)
	const rows, width, streams, rank, hidden = int64(64), int64(512), int64(4), int64(128), int64(128)
	tiledBytes, err := Q8TiledLayoutBytes(rows, width)
	mustHIP(t, err)
	rowBytes, err := tensor.Q8_0.RowBytes(width)
	mustHIP(t, err)
	injectBytes, err := tensor.Q8_0.RowBytes(width)
	mustHIP(t, err)
	upBytes, err := tensor.Q8_0.RowBytes(rank)
	mustHIP(t, err)
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	x := testBuffer(t, dev, int(rows*width*4))
	shortX := testBuffer(t, dev, int(rows*width*4-4))
	qs := testBuffer(t, dev, int(tiledBytes))
	shortTiled := testBuffer(t, dev, int(tiledBytes-1))
	ds := testBuffer(t, dev, int(rows*(width/32)*8))
	shortDS := testBuffer(t, dev, int(rows*(width/32)*8-8))
	if err := plan.AddQuantizeQ8TiledAt(x, 0, qs, ds, width, rows); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[0]; op.Code != opinfo.OpQuantQ8_1 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.N[0] != width || op.N[1] != rows || op.Slots[0] != x.ID() ||
		op.Slots[1] != qs.ID() || op.Slots[2] != ds.ID() {
		t.Fatalf("unexpected tiled quantize op: %+v", op)
	}
	for name, fn := range map[string]func() error{
		"unaligned width": func() error { return plan.AddQuantizeQ8TiledAt(x, 0, qs, ds, 192, rows) },
		"misaligned source": func() error {
			return plan.AddQuantizeQ8TiledAt(x, 1, qs, ds, width, rows)
		},
		"short source": func() error { return plan.AddQuantizeQ8TiledAt(shortX, 0, qs, ds, width, rows) },
		"short tiled":  func() error { return plan.AddQuantizeQ8TiledAt(x, 0, shortTiled, ds, width, rows) },
		"short scales": func() error { return plan.AddQuantizeQ8TiledAt(x, 0, qs, shortDS, width, rows) },
	} {
		t.Run("quant "+name, func(t *testing.T) {
			if err := fn(); err == nil {
				t.Fatalf("AddQuantizeQ8TiledAt accepted %s", name)
			}
		})
	}

	if err := plan.AddSiluMulQuantQ8TiledAt(x, 0, x, 0, qs, ds, 0, width, rows); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[1]; op.Code != opinfo.OpSiluMulQuantQ8_1 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.N[0] != width || op.N[1] != rows || op.Slots[2] != qs.ID() || op.Slots[3] != ds.ID() {
		t.Fatalf("unexpected tiled SwiGLU quant op: %+v", op)
	}
	if err := plan.AddSiluMulQuantQ8TiledAt(x, 0, x, 0, shortTiled, ds, 0, width, rows); err == nil {
		t.Fatal("AddSiluMulQuantQ8TiledAt accepted a short tiled output")
	}
	if err := plan.AddSiluMulQuantQ8TiledAt(x, 0, x, 0, qs, ds, 8, width, rows); err == nil {
		t.Fatal("AddSiluMulQuantQ8TiledAt accepted a misaligned tiled offset")
	}

	w := testBuffer(t, dev, int(uint64(rowBytes)*uint64(hidden)))
	out := testBuffer(t, dev, int(rows*hidden*4))
	tiledBig, err := Q8TiledLayoutBytes(128, width)
	mustHIP(t, err)
	qsBig := testBuffer(t, dev, int(tiledBig))
	outF16 := testBuffer(t, dev, int(128*hidden*2+16))
	decision, derr := route.ResolveMMQDirectDecision(tensor.Q8_0, width, hidden, rows, 0, 0)
	if derr != nil {
		t.Fatal(derr)
	}
	if err := plan.AddGemmMmqTiledLegacyAt(w, 0, qs, 0, out, 0, width, hidden, rows, tensor.Q8_0, decision); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[2]; op.Code != opinfo.OpGemm || op.Flags&GemmFlagMMQTiledAct == 0 ||
		op.Flags&GemmFlagMMQTiledLegacy == 0 {
		t.Fatalf("unexpected legacy tiled MMQ op: %+v", op)
	}
	hcDecision := func(batch int64) route.MMQDirectDecision {
		d, err := route.ResolveMMQDirectDecision(tensor.Q8_0, width, hidden, batch, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 0, width, hidden, 128, 0.25, hcDecision(128)); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[3]; op.Code != opinfo.OpGemm || op.Flags&GemmFlagMMQTiledAct == 0 ||
		op.Flags&GemmFlagMMQSiluF16 == 0 {
		t.Fatalf("unexpected HC SILU_F16 op: %+v", op)
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 0, width, hidden, 95, 0.25, hcDecision(95)); err == nil {
		t.Fatal("AddGemmMmqHcSiluF16At accepted fewer than 96 rows")
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 16, width, hidden, 128, 0.25, hcDecision(128)); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 1, width, hidden, 128, 0.25, hcDecision(128)); err == nil {
		t.Fatal("AddGemmMmqHcSiluF16At accepted a misaligned output")
	}

	inject := testBuffer(t, dev, int(uint64(injectBytes)*4))
	residual := testBuffer(t, dev, int(rows*width*4))
	normW := testBuffer(t, dev, int(rows*width*4))
	injectOut := testBuffer(t, dev, int(rows*streams*4))
	scales := testBuffer(t, dev, int(rows*streams*4))
	if err := plan.AddHCNormQuantQ8TiledAt(residual, w, inject, injectOut, scales, qs, ds,
		[7]uint64{}, hidden, streams, rows, 1e-6, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[5]; op.Code != opinfo.OpHCNormQuantQ8 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.Slots[5] != qs.ID() {
		t.Fatalf("unexpected tiled HC norm/quant op: %+v", op)
	}
	if err := plan.AddHCNormQuantQ8TiledAt(residual, w, inject, injectOut, scales, shortTiled, ds,
		[7]uint64{}, hidden, streams, rows, 1e-6, tensor.Q8_0); err == nil {
		t.Fatal("AddHCNormQuantQ8TiledAt accepted a short tiled buffer")
	}
	subOut := testBuffer(t, dev, int(rows*hidden*4))
	if err := plan.AddHCWriteNormQuantQ8(HCWriteNormQuantArgs{
		Residual: BufferSlot{Buf: residual}, SubOut: BufferSlot{Buf: subOut},
		Inject: BufferSlot{Buf: injectOut}, NormWeight: BufferSlot{Buf: normW},
		InjectW: BufferSlot{Buf: inject}, InjectOut: BufferSlot{Buf: injectOut},
		Scales: BufferSlot{Buf: scales}, QS: BufferSlot{Buf: qs}, DS: BufferSlot{Buf: ds},
		Hidden: hidden, Streams: streams, Rows: rows, Eps: 1e-6, InjectDType: tensor.Q8_0,
		Layout: Q8TiledLayout, Stage: HCStageRowLDS,
	}); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[6]; op.Code != opinfo.OpHCWriteNormQuantQ8 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.Slots[7] != qs.ID() {
		t.Fatalf("unexpected tiled HC write/norm/quant op: %+v", op)
	}
	up := testBuffer(t, dev, int(uint64(upBytes)*uint64(streams*hidden)))
	residualHi := testBuffer(t, dev, int(rows*width*4))
	upOut := testBuffer(t, dev, int(rows*hidden*4))
	xF16 := testBuffer(t, dev, int(rows*rank*2))
	xF16Short := testBuffer(t, dev, int(rows*rank*2-1))
	upMixBase := HCUpReadMixArgs{
		Out: BufferSlot{Buf: upOut}, X: BufferSlot{Buf: xF16}, Weight: BufferSlot{Buf: up},
		Residual: BufferSlot{Buf: residualHi}, Scales: BufferSlot{Buf: scales}, NormWeight: BufferSlot{Buf: normW},
		Rank: rank, Hidden: hidden, Streams: streams, Rows: rows, DType: tensor.Q8_0,
		Variant: HCMixDefault, Input: HCUpMixInputF16,
	}
	if err := plan.AddHCUpReadMixQ8(upMixBase); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[7]; op.Code != opinfo.OpHCUpReadMixQ8 || op.Flags&HCFlagInputF16 == 0 ||
		op.Slots[1] != xF16.ID() {
		t.Fatalf("unexpected F16-input HC up/mix op: %+v", op)
	}
	shortF16 := upMixBase
	shortF16.X.Buf = xF16Short
	if err := plan.AddHCUpReadMixQ8(shortF16); err == nil {
		t.Fatal("HCUpReadMixArgs F16 input accepted a short F16 input")
	}
}

// TestHCMixRetilePlan pins the ABI 45 HC_UP_READ_MIX_Q8 route/input-mode
// contract: the production staged epilogue, the legacy lane-shuffle route, the
// fused scaled-SiLU input mode, and the client-side rejections for an unknown
// variant or mode, F16 plus scaled SiLU, and a non-finite scale.
func TestHCMixRetilePlan(t *testing.T) {
	dev := openTestDevice(t)
	const rows, hidden, streams, rank = int64(128), int64(128), int64(4), int64(64)
	upRowBytes, err := tensor.Q8_0.RowBytes(rank)
	mustHIP(t, err)
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	x := testBuffer(t, dev, int(rows*rank*4))
	shortXF16 := testBuffer(t, dev, int(rows*rank*2-1))
	up := testBuffer(t, dev, int(uint64(upRowBytes)*uint64(streams*hidden)))
	residual := testBuffer(t, dev, int(rows*streams*hidden*4))
	scales := testBuffer(t, dev, int(rows*streams*4))
	normW := testBuffer(t, dev, int(streams*hidden*4))
	out := testBuffer(t, dev, int(rows*hidden*4))
	mixBase := HCUpReadMixArgs{
		Out: BufferSlot{Buf: out}, X: BufferSlot{Buf: x}, Weight: BufferSlot{Buf: up},
		Residual: BufferSlot{Buf: residual}, Scales: BufferSlot{Buf: scales}, NormWeight: BufferSlot{Buf: normW},
		Rank: rank, Hidden: hidden, Streams: streams, Rows: rows, DType: tensor.Q8_0,
		Variant: HCMixDefault, Input: HCUpMixInputFP32,
	}
	if err := plan.AddHCUpReadMixQ8(mixBase); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[0]; op.Code != opinfo.OpHCUpReadMixQ8 || op.Route != 0 ||
		op.U[0] != uint32(tensor.Q8_0) || op.U[1] != 0 || op.Flags&HCFlagInputF16 != 0 {
		t.Fatalf("unexpected default HC up/mix op: %+v", op)
	}
	mixLegacy := mixBase
	mixLegacy.Variant = HCMixLegacy
	mixLegacy.Input = HCUpMixInputFP32ScaledSilu
	mixLegacy.Scale = 0.25
	if err := plan.AddHCUpReadMixQ8(mixLegacy); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[1]; op.Code != opinfo.OpHCUpReadMixQ8 || op.Route != opinfo.RouteHCMixLegacy ||
		op.U[1] != uint32(HCMixInputScaledSilu) || op.Flags&HCFlagInputF16 != 0 {
		t.Fatalf("unexpected legacy scaled-SiLU HC up/mix op: %+v", op)
	}
	reject := func(name string, fn func() error) {
		t.Helper()
		if err := fn(); err == nil {
			t.Fatalf("HC up/mix accepted %s", name)
		}
	}
	reject("unknown variant", func() error {
		a := mixBase
		a.Variant = HCMixVariant(7)
		return plan.AddHCUpReadMixQ8(a)
	})
	reject("unknown input enum", func() error {
		a := mixBase
		a.Input = HCUpReadMixInput(7)
		return plan.AddHCUpReadMixQ8(a)
	})
	reject("NaN scale", func() error {
		a := mixBase
		a.Input = HCUpMixInputFP32ScaledSilu
		a.Scale = float32(math.NaN())
		return plan.AddHCUpReadMixQ8(a)
	})
	reject("infinite scale", func() error {
		a := mixBase
		a.Input = HCUpMixInputFP32ScaledSilu
		a.Scale = float32(math.Inf(1))
		return plan.AddHCUpReadMixQ8(a)
	})
	reject("short F16 input", func() error {
		a := mixBase
		a.Input = HCUpMixInputF16
		a.X.Buf = shortXF16
		return plan.AddHCUpReadMixQ8(a)
	})
}
