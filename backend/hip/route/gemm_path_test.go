//go:build hip && linux

package route

import (
	"testing"
)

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

// TestWideF16TileIsAlwaysExplicit pins that a wide F16 plan names its channel
// tile and wave layout: the builders resolve a zero request to the measured
// pair, and the FP32-activation reference form names its fixed 128-channel tile.
