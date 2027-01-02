//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestRouterTileFlag pins the ABI 38 legacy-router flag on the F32 2048->256
// GEMM path, including its accepted plan operation and rejected combinations.
func TestRouterTileFlag(t *testing.T) {
	dev := openTestDevice(t)
	const nIn, nOut, rows = int64(2048), int64(256), int64(64)
	weights := testBuffer(t, dev, int(nIn*nOut*4))
	input := testBuffer(t, dev, int(nIn*rows*4))
	out := testBuffer(t, dev, int(nOut*rows*4))
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	schedule := route.SelectF32RouterSchedule(nIn, nOut, rows, false, 0)
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		nIn, nOut, rows, tensor.F32, route.GemmF32Native, 0, schedule); err != nil {
		t.Fatal(err)
	}
	legacySchedule := route.SelectF32RouterSchedule(nIn, nOut, rows, true, 0)
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		nIn, nOut, rows, tensor.F32, route.GemmF32Native, GemmFlagRouterLegacy, legacySchedule); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		nIn, nOut, rows, tensor.F32, route.GemmF32Native, 0x400000, schedule); err == nil {
		t.Fatal("GEMM accepted an unknown flag")
	}
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		nIn, nOut, rows, tensor.F16, route.GemmWMMA, GemmFlagRouterLegacy, 0); err == nil {
		t.Fatal("legacy router flag accepted F16 weights")
	}
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		1024, nOut, rows, tensor.F32, route.GemmF32Native, GemmFlagRouterLegacy,
		route.SelectF32RouterSchedule(1024, nOut, rows, true, 0)); err == nil {
		t.Fatal("legacy router flag accepted a wrong input width")
	}
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		nIn, 128, rows, tensor.F32, route.GemmF32Native, GemmFlagRouterLegacy,
		route.SelectF32RouterSchedule(nIn, 128, rows, true, 0)); err == nil {
		t.Fatal("legacy router flag accepted a wrong output width")
	}
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		nIn, nOut, 4097, tensor.F32, route.GemmF32Native, GemmFlagRouterLegacy,
		route.SelectF32RouterSchedule(nIn, nOut, 4097, true, 0)); err == nil {
		t.Fatal("legacy router flag accepted more than 4096 rows")
	}
	if err := plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0,
		nIn, nOut, rows, tensor.F32, route.GemmMMQ, GemmFlagRouterLegacy, 0); err == nil {
		t.Fatal("legacy router flag accepted the MMQ path")
	}
	ops := plan.Ops()
	if len(ops) != 2 {
		t.Fatalf("plan holds %d operations, want 2", len(ops))
	}
	if ops[0].Code != opinfo.OpGemm || ops[0].Flags != 0 {
		t.Fatalf("unexpected default router op: %+v", ops[0])
	}
	if ops[1].Code != opinfo.OpGemm || ops[1].Flags != GemmFlagRouterLegacy {
		t.Fatalf("unexpected legacy router op: %+v", ops[1])
	}
}
