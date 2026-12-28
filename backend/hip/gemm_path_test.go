//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestGemmPathIsAlwaysExplicit pins that a plan never carries the AUTO path:
// SelectGemmPath resolves the measured implementation for a weight dtype, and
// every builder that accepts GemmAuto writes the resolved value into u[1].
func TestGemmPathIsAlwaysExplicit(t *testing.T) {
	for dtype, want := range map[tensor.DType]GemmPath{
		tensor.F32:   GemmF32Native,
		tensor.BF16:  GemmBF16Native,
		tensor.F16:   GemmWMMA,
		tensor.Q4_K:  GemmWMMA,
		tensor.Q8_0:  GemmWMMA,
		tensor.IQ4XS: GemmWMMA,
	} {
		if got := SelectGemmPath(dtype); got != want {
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

	// The implicit builder and the explicit GemmAuto request both resolve.
	mustHIP(t, plan.AddGemmAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32))
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32, GemmAuto))
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.BF16, GemmAuto))
	// An explicit path is written as given.
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32, GemmWMMA))

	ops := plan.Ops()
	if len(ops) != 4 {
		t.Fatalf("plan holds %d operations, want 4", len(ops))
	}
	for i, want := range []GemmPath{GemmF32Native, GemmF32Native, GemmBF16Native, GemmWMMA} {
		if got := GemmPath(ops[i].U[1]); got != want {
			t.Errorf("op %d path = %d, want %d", i, got, want)
		}
		if GemmPath(ops[i].U[1]) == GemmAuto {
			t.Errorf("op %d carries the AUTO path", i)
		}
	}
}

// TestSelectF32RouterSchedulePinsTheMeasuredForms pins the resolution the
// launcher used to perform: the scalar kernel outside the measured router cell,
// the wide tile from its row floor, and the 64x64 tile below it with the grid
// order that keeps the cold operand resident. legacy keeps the 64x64 tile for
// the whole range, and the order override forces one grid for an A/B run.
func TestSelectF32RouterSchedulePinsTheMeasuredForms(t *testing.T) {
	for _, tc := range []struct {
		name            string
		nIn, nOut, rows int64
		legacy          bool
		order           int
		want            F32RouterSchedule
	}{
		{"not the router cell", 1024, 256, 512, false, 0, F32ScheduleScalar},
		{"wrong output width", 2048, 128, 512, false, 0, F32ScheduleScalar},
		{"no rows", 2048, 256, 0, false, 0, F32ScheduleScalar},
		{"above the row cap", 2048, 256, 16385, false, 0, F32ScheduleScalar},
		{"row cap", 2048, 256, 16384, false, 0, F32ScheduleWide104},
		{"wide floor", 2048, 256, 256, false, 0, F32ScheduleWide104},
		{"below the wide floor", 2048, 256, 255, false, 0, F32ScheduleTile64RowFirst},
		{"above the wide floor keeps the wide tile", 2048, 256, 513, false, 0, F32ScheduleWide104},
		// The measured order cutoff only applies to the 64x64 tile, which
		// without the legacy flag serves rows below the wide floor.
		{"legacy keeps the tile above the cutoff", 2048, 256, 2048, true, 0, F32ScheduleTile64ColumnFirst},
		{"legacy keeps the tile at the cutoff", 2048, 256, 512, true, 0, F32ScheduleTile64RowFirst},
		{"forced row-major", 2048, 256, 255, false, 1, F32ScheduleTile64RowFirst},
		{"forced column-major", 2048, 256, 64, false, 2, F32ScheduleTile64ColumnFirst},
		// An order override chooses a grid, never a tile.
		{"override cannot select the wide tile", 2048, 256, 2048, false, 1, F32ScheduleWide104},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := SelectF32RouterSchedule(tc.nIn, tc.nOut, tc.rows, tc.legacy, tc.order)
			if got != tc.want {
				t.Fatalf("SelectF32RouterSchedule(%d, %d, %d, legacy=%v, order=%d) = %d, want %d",
					tc.nIn, tc.nOut, tc.rows, tc.legacy, tc.order, got, tc.want)
			}
		})
	}
}
