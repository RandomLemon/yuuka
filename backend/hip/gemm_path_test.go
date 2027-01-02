//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestGemmPathIsAlwaysExplicit pins that a plan never carries the AUTO path:
// SelectGemmPath resolves the measured implementation for a weight dtype, and
// every builder that accepts GemmAuto writes the resolved value into u[1].
func TestGemmPathIsAlwaysExplicit(t *testing.T) {
	for dtype, want := range map[tensor.DType]route.GemmPath{
		tensor.F32:   route.GemmF32Native,
		tensor.BF16:  route.GemmBF16Native,
		tensor.F16:   route.GemmWMMA,
		tensor.Q4_K:  route.GemmWMMA,
		tensor.Q8_0:  route.GemmWMMA,
		tensor.IQ4XS: route.GemmWMMA,
	} {
		if got := route.SelectGemmPath(dtype); got != want {
			t.Errorf("SelectGemmPath(%s) = %d, want %d", dtype, got, want)
		}
	}

	dev := openTestDevice(t)
	const nIn, nOut, rows = int64(256), int64(256), int64(8)
	weights := testBuffer(t, dev, int(nIn*nOut*4))
	input := testBuffer(t, dev, int(nIn*rows*4))
	out := testBuffer(t, dev, int(nOut*rows*4))
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	// The planner resolves the path and the F32 router schedule; the builders
	// write the resolved values.
	f32Schedule := route.SelectF32RouterSchedule(nIn, nOut, rows, false, 0)
	mustHIP(t, plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32, route.SelectGemmPath(tensor.F32), 0, f32Schedule))
	mustHIP(t, plan.AddGemmPathFlagsScheduleAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32, route.SelectGemmPath(tensor.F32), 0, f32Schedule))
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.BF16, route.SelectGemmPath(tensor.BF16)))
	// An explicit path is written as given.
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32, route.GemmWMMA))

	ops := plan.Ops()
	if len(ops) != 4 {
		t.Fatalf("plan holds %d operations, want 4", len(ops))
	}
	for i, want := range []route.GemmPath{route.GemmF32Native, route.GemmF32Native, route.GemmBF16Native, route.GemmWMMA} {
		if got := route.GemmPath(ops[i].U[1]); got != want {
			t.Errorf("op %d path = %d, want %d", i, got, want)
		}
		if route.GemmPath(ops[i].U[1]) == route.GemmAuto {
			t.Errorf("op %d carries the AUTO path", i)
		}
	}
}

func TestWideF16TileIsAlwaysExplicit(t *testing.T) {
	for _, tc := range []struct {
		nOut        int64
		wantTile    uint32
		wantThreads uint32
	}{
		{256, 256, 512},
		{512, 256, 512},
		{128, 128, 256},
		{384, 128, 256},
	} {
		tile := route.SelectWideF16Tile(tc.nOut)
		if tile != tc.wantTile || route.SelectWideF16Threads(tile) != tc.wantThreads {
			t.Errorf("nOut=%d: tile=%d threads=%d, want %d/%d",
				tc.nOut, tile, route.SelectWideF16Threads(tile), tc.wantTile, tc.wantThreads)
		}
	}

	dev := openTestDevice(t)
	const nIn, rows = int64(256), int64(128)
	weights := testBuffer(t, dev, int(nIn*512*4))
	x16 := testBuffer(t, dev, int(nIn*rows*2))
	xb := testBuffer(t, dev, int(nIn*rows*4))
	out := testBuffer(t, dev, int(512*rows*4))
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	// The planner resolves the measured pair for a 256-aligned width.
	tile256 := route.SelectWideF16Tile(256)
	mustHIP(t, plan.AddGemmF16ActAt(weights, 0, x16, 0, out, 0, nIn, 256, rows,
		tensor.Q8_0, tile256, route.SelectWideF16Threads(tile256), GemmF16Default))
	// The wave layout follows an explicit 128-channel tile.
	mustHIP(t, plan.AddGemmF16ActAt(weights, 0, x16, 0, out, 0, nIn, 256, rows,
		tensor.Q8_0, 128, route.SelectWideF16Threads(128), GemmF16Default))
	// The FP32-activation reference form names its fixed tile.
	mustHIP(t, plan.AddGemmPathAt(weights, 0, xb, 0, out, 0, nIn, 256, rows, tensor.Q8_0, route.GemmF16))

	ops := plan.Ops()
	if len(ops) != 3 {
		t.Fatalf("plan holds %d operations, want 3", len(ops))
	}
	for i, want := range [][2]uint32{{256, 512}, {128, 256}, {128, 256}} {
		if ops[i].U[2] != want[0] || ops[i].U[3] != want[1] {
			t.Errorf("op %d tile/threads = %d/%d, want %d/%d",
				i, ops[i].U[2], ops[i].U[3], want[0], want[1])
		}
	}
}
