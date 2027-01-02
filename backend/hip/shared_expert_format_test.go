//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestSharedExpertFormatPlan pins the ABI 41 shared-expert plan helpers: the
// fused Q8_0 SwiGLU opcode, the tiled-activation MMQ consumer, the F16 output
// forms of GEMM_SWIGLU and SILU_MUL, and their client-side shape and offset
// rejections.
func TestSharedExpertFormatPlan(t *testing.T) {
	tiled64, err := Q8TiledLayoutBytes(64, 64)
	if err != nil || tiled64 != 4608 {
		t.Fatalf("Q8TiledLayoutBytes(64,64) = %d, %v; want 4608", tiled64, err)
	}
	if got, err := Q8TiledLayoutBytes(65, 64); err != nil || got != 5*2*576 {
		t.Fatalf("Q8TiledLayoutBytes(65,64) = %d, %v; want %d", got, err, 5*2*576)
	}
	if _, err := Q8TiledLayoutBytes(64, 48); err == nil {
		t.Fatal("Q8TiledLayoutBytes accepted a width that is not a multiple of 32")
	}
	if _, err := Q8TiledLayoutBytes(0, 64); err == nil {
		t.Fatal("Q8TiledLayoutBytes accepted zero rows")
	}

	dev := openTestDevice(t)
	const nIn, nOut, rows = int64(128), int64(64), int64(64)
	rowBytes, err := tensor.Q8_0.RowBytes(nIn)
	mustHIP(t, err)
	gate := testBuffer(t, dev, int(rowBytes*uint64(nOut)))
	up := testBuffer(t, dev, int(rowBytes*uint64(nOut)))
	digits := testBuffer(t, dev, int(rows*nIn))
	scales := testBuffer(t, dev, int(rows*(nIn/32)*8))
	tiled := testBuffer(t, dev, int(tiled64))
	shortTiled := testBuffer(t, dev, int(tiled64-1))
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	if err := plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 0, scales, 0,
		tiled, 0, nIn, nOut, rows, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	rejects := map[string]func() error{
		"wrong dtype": func() error {
			return plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 0, scales, 0,
				tiled, 0, nIn, nOut, rows, tensor.F16)
		},
		"unaligned K": func() error {
			return plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 0, scales, 0,
				tiled, 0, 64, nOut, rows, tensor.Q8_0)
		},
		"unaligned N": func() error {
			return plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 0, scales, 0,
				tiled, 0, nIn, 96, rows, tensor.Q8_0)
		},
		"short rows": func() error {
			return plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 0, scales, 0,
				tiled, 0, nIn, nOut, 63, tensor.Q8_0)
		},
		"short output": func() error {
			return plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 0, scales, 0,
				shortTiled, 0, nIn, nOut, rows, tensor.Q8_0)
		},
		"misaligned output": func() error {
			return plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 0, scales, 0,
				tiled, 8, nIn, nOut, rows, tensor.Q8_0)
		},
		"misaligned digits": func() error {
			return plan.AddGemmSwigluQ8TiledAt(gate, 0, up, 0, digits, 4, scales, 0,
				tiled, 0, nIn, nOut, rows, tensor.Q8_0)
		},
	}
	for name, fn := range rejects {
		t.Run(name, func(t *testing.T) {
			if err := fn(); err == nil {
				t.Fatalf("AddGemmSwigluQ8TiledAt accepted %s", name)
			}
		})
	}

	downRowBytes, err := tensor.Q8_0.RowBytes(nIn)
	mustHIP(t, err)
	downW := testBuffer(t, dev, int(downRowBytes*128))
	tiledDown, err := Q8TiledLayoutBytes(rows, nIn)
	mustHIP(t, err)
	tiledDownBuf := testBuffer(t, dev, int(tiledDown))
	out := testBuffer(t, dev, int(rows*128*4))
	tiledDecision := func(dtype tensor.DType, in, rowCount int64) route.MMQDirectDecision {
		d, err := route.ResolveMMQDirectDecision(dtype, in, 128, rowCount, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	if err := plan.AddGemmMmqTiledAt(downW, 0, tiledDownBuf, 0, out, 0,
		nIn, 128, rows, tensor.Q8_0, tiledDecision(tensor.Q8_0, nIn, rows)); err != nil {
		t.Fatal(err)
	}
	for name, fn := range map[string]func() error{
		"mmq tiled wrong dtype": func() error {
			return plan.AddGemmMmqTiledAt(downW, 0, tiledDownBuf, 0, out, 0,
				nIn, 128, rows, tensor.F16, tiledDecision(tensor.F16, nIn, rows))
		},
		"mmq tiled unaligned K": func() error {
			return plan.AddGemmMmqTiledAt(downW, 0, tiledDownBuf, 0, out, 0,
				64, 128, rows, tensor.Q8_0, tiledDecision(tensor.Q8_0, 64, rows))
		},
		"mmq tiled short rows": func() error {
			return plan.AddGemmMmqTiledAt(downW, 0, tiledDownBuf, 0, out, 0,
				nIn, 128, 63, tensor.Q8_0, tiledDecision(tensor.Q8_0, nIn, 63))
		},
		"mmq tiled short activation": func() error {
			return plan.AddGemmMmqTiledAt(downW, 0, shortTiled, 0, out, 0,
				nIn, 128, rows, tensor.Q8_0, tiledDecision(tensor.Q8_0, nIn, rows))
		},
		"mmq tiled misaligned input": func() error {
			return plan.AddGemmMmqTiledAt(downW, 0, tiledDownBuf, 8, out, 0,
				nIn, 128, rows, tensor.Q8_0, tiledDecision(tensor.Q8_0, nIn, rows))
		},
	} {
		t.Run(name, func(t *testing.T) {
			if err := fn(); err == nil {
				t.Fatalf("AddGemmMmqTiledAt accepted %s", name)
			}
		})
	}

	x := testBuffer(t, dev, int(nIn*rows*4))
	f16Out := testBuffer(t, dev, int(nIn*rows*2))
	if err := plan.AddGemmSwigluF16At(gate, 0, up, 0, x, 0, f16Out, 0,
		nIn, nOut, rows, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddGemmSwigluF16At(gate, 0, up, 0, x, 0, f16Out, 1,
		nIn, nOut, rows, tensor.Q8_0); err == nil {
		t.Fatal("AddGemmSwigluF16At accepted an odd output offset")
	}
	if err := plan.AddGemmSwigluF16At(gate, 0, up, 0, x, 0, shortTiled, 0,
		nIn, nOut, rows, tensor.Q8_0); err == nil {
		t.Fatal("AddGemmSwigluF16At accepted a short F16 output buffer")
	}
	if err := plan.AddSiluMulF16At(x, 0, x, 0, f16Out, 0, nIn*rows); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddSiluMulF16At(x, 0, x, 0, f16Out, 1, nIn*rows); err == nil {
		t.Fatal("AddSiluMulF16At accepted an odd output offset")
	}
	if err := plan.AddSiluMulF16At(x, 0, x, 0, shortTiled, 0, nIn*rows); err == nil {
		t.Fatal("AddSiluMulF16At accepted a short F16 output buffer")
	}

	ops := plan.Ops()
	if len(ops) != 4 {
		t.Fatalf("plan holds %d successful operations, want 4", len(ops))
	}
	if ops[0].Code != opinfo.OpGemmSwigluQ8Tiled || ops[0].N[0] != nIn || ops[0].N[1] != nOut ||
		ops[0].N[2] != rows || ops[0].U[0] != uint32(tensor.Q8_0) ||
		ops[0].Bufs[0] != gate.ID() || ops[0].Bufs[1] != up.ID() ||
		ops[0].Slots[4] != tiled.ID() {
		t.Fatalf("unexpected fused shared SwiGLU op: %+v", ops[0])
	}
	if ops[1].Code != opinfo.OpGemm || ops[1].Flags != GemmFlagMMQTiledAct ||
		ops[1].U[0] != uint32(tensor.Q8_0) || ops[1].U[1] != uint32(route.GemmMMQ) ||
		ops[1].N[0] != nIn || ops[1].N[1] != 128 || ops[1].N[2] != rows ||
		ops[1].Bufs[0] != downW.ID() || ops[1].Bufs[1] != tiledDownBuf.ID() ||
		ops[1].Bufs[2] != out.ID() || ops[1].Slots[3] != 0 {
		t.Fatalf("unexpected tiled MMQ op: %+v", ops[1])
	}
	if ops[2].Code != opinfo.OpGemmSwiglu || ops[2].Flags != GemmSwigluFlagOutF16 ||
		ops[2].Slots[3] != f16Out.ID() || ops[2].N[0] != nIn || ops[2].N[1] != nOut {
		t.Fatalf("unexpected fused F16 SwiGLU op: %+v", ops[2])
	}
	if ops[3].Code != opinfo.OpSiluMul || ops[3].Flags != SiluMulFlagOutF16 ||
		ops[3].Slots[2] != f16Out.ID() || ops[3].N[0] != nIn*rows {
		t.Fatalf("unexpected F16 SILU_MUL op: %+v", ops[3])
	}
}
