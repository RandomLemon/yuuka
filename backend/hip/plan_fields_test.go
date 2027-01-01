//go:build hip && linux

package hip

import (
	"reflect"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/tensor"
)

// wantOp is the hand-filled form of one plan operation: the same code, flags,
// shape fields, selector fields, buffer slots and offsets the pre-marshaller
// methods wrote out one assignment at a time. It is the reference side of the
// differential check below.
func wantOp(code, route uint32, n [6]int64, u [4]uint32, flags uint32, bufs [16]*Buffer, offsets [16]uint64) opinfo.OpInfo {
	want := opinfo.OpInfo{
		Code:  code,
		Flags: flags,
		Route: route,
		N:     n,
		U:     u,
		Roles: opinfo.OpRoles(code, route),
	}
	for i, buf := range bufs {
		if buf == nil {
			continue
		}
		want.Slots[i] = buf.ID()
		want.Offsets[i] = offsets[i]
		if i < len(want.Bufs) {
			want.Bufs[i] = buf.ID()
		}
	}
	return want
}

// TestMoEMarshalMatchesHandFilled is the differential check for the shared
// marshaller the MoE add methods now use. Each subtest builds the operation
// through the method and compares the plan shadow against the hand-filled field
// block the method wrote before the refactor: every buffer slot, the shape and
// selector fields, and the flags.
func TestMoEMarshalMatchesHandFilled(t *testing.T) {
	dev := openTestDevice(t)
	const hidden, ffn, rows, experts, used = 2048, 512, 32, 2, 1

	t.Run("q8 gate up", func(t *testing.T) {
		b := allocQ8MoEBuffers(t, dev, hidden, ffn, rows, experts, used)
		plan, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		defer plan.Close()
		if err := plan.AddMoEGateUpQ8(b.normQ8, b.normDS, b.gateW, b.upW,
			b.counts, b.assignRows, b.assignSlots, b.gate, b.up,
			hidden, ffn, rows, experts, used, tensor.IQ2XXS); err != nil {
			t.Fatal(err)
		}
		var bufs [16]*Buffer
		copy(bufs[:], []*Buffer{b.normQ8, b.normDS, b.gateW, b.upW, b.counts,
			b.assignRows, b.assignSlots, b.gate, b.up})
		want := wantOp(opinfo.OpMoEGateUp, opinfo.RouteMoEQ8,
			[6]int64{hidden, ffn, rows, experts, used, 0},
			[4]uint32{uint32(tensor.IQ2XXS), 0, 0, 0}, 0, bufs, [16]uint64{})
		got := plan.Ops()
		if len(got) != 1 || !reflect.DeepEqual(got[0], want) {
			t.Fatalf("Q8 gate/up shadow differs from the hand-filled form:\ngot  %+v\nwant %+v", got, want)
		}
	})

	t.Run("mmq down with offsets and tiles", func(t *testing.T) {
		b := allocMMQMoEBuffers(t, dev, hidden, ffn, rows, experts, used)
		offsets, err := dev.Alloc(uint64(experts * 4))
		if err != nil {
			t.Fatal(err)
		}
		defer offsets.Close()
		tilesBytes, err := MoETilesBytes(rows, experts, used)
		if err != nil {
			t.Fatal(err)
		}
		tiles, err := dev.Alloc(tilesBytes)
		if err != nil {
			t.Fatal(err)
		}
		defer tiles.Close()

		plan, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		defer plan.Close()
		if err := plan.AddMoEDownMMQCompactTilesFlags(b.actQ8, b.actDS, b.downW,
			b.counts, b.assignRows, b.assignSlots, b.down, offsets, tiles,
			ffn, hidden, rows, experts, used, 16, tensor.Q6_K, 0); err != nil {
			t.Fatal(err)
		}
		var bufs [16]*Buffer
		copy(bufs[:], []*Buffer{b.actQ8, b.actDS, b.downW, b.counts,
			b.assignRows, b.assignSlots, b.down, offsets, tiles})
		want := wantOp(opinfo.OpMoEDown, opinfo.RouteMoEMMQ,
			[6]int64{ffn, hidden, rows, experts, used, 16},
			[4]uint32{uint32(tensor.Q6_K), 0, 0, 0}, 0, bufs, [16]uint64{})
		got := plan.Ops()
		if len(got) != 1 || !reflect.DeepEqual(got[0], want) {
			t.Fatalf("MMQ down shadow differs from the hand-filled form:\ngot  %+v\nwant %+v", got, want)
		}
	})

	t.Run("f16 gate up with flags", func(t *testing.T) {
		b := allocMMQMoEBuffers(t, dev, hidden, ffn, rows, experts, used)
		plan, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		defer plan.Close()
		normF16, err := dev.Alloc(uint64(rows * hidden * 2))
		if err != nil {
			t.Fatal(err)
		}
		defer normF16.Close()
		outF16, err := dev.Alloc(uint64(rows * used * ffn * 2))
		if err != nil {
			t.Fatal(err)
		}
		defer outF16.Close()
		if err := plan.AddMoEGateUpF16(normF16, b.gateW, b.upW, b.counts,
			b.assignRows, outF16, b.counts, hidden, ffn, rows, experts, used,
			tensor.Q4_K, MoEF16FlagReference); err != nil {
			t.Fatal(err)
		}
		var bufs [16]*Buffer
		copy(bufs[:], []*Buffer{normF16, b.gateW, b.upW, b.counts,
			b.assignRows, outF16, b.counts})
		want := wantOp(opinfo.OpMoEGateUp, opinfo.RouteMoEF16,
			[6]int64{hidden, ffn, rows, experts, used, 0},
			[4]uint32{uint32(tensor.Q4_K), 0, 0, 0}, MoEF16FlagReference, bufs, [16]uint64{})
		got := plan.Ops()
		if len(got) != 1 || !reflect.DeepEqual(got[0], want) {
			t.Fatalf("F16 gate/up shadow differs from the hand-filled form:\ngot  %+v\nwant %+v", got, want)
		}
	})
}
