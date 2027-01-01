//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestMoEF16TileLayout pins the ABI 37 packed-bucket sizing, the F16 work-tile
// descriptor layout, and the plan marshalling of the tiled F16 route and
// expert ops. The padded assignment count is the largest bucket total any
// assignment distribution can produce, and the descriptor capacity covers every
// occupied 128-row tile of the 16-row-padded buckets.
func TestMoEF16TileLayout(t *testing.T) {
	const rows, experts, used = int64(129), int64(4), int64(2)
	slots := rows * used
	padded, err := MoEPaddedRows(rows, experts, used)
	mustHIP(t, err)
	if want := slots + 15*experts; padded != want {
		t.Fatalf("MoEPaddedRows = %d, want %d", padded, want)
	}
	bytes, err := MoEF16TilesBytes(rows, experts, used)
	mustHIP(t, err)
	const wantTilesBytes = 16 + 80 // 16-byte header + 16-byte-aligned 6 descriptors
	if bytes != wantTilesBytes {
		t.Fatalf("MoEF16TilesBytes = %d, want %d", bytes, wantTilesBytes)
	}
	if _, err := MoEPaddedRows(0, experts, used); err == nil {
		t.Fatal("MoEPaddedRows accepted zero rows")
	}
	if _, err := MoEF16TilesBytes(rows, experts, used+experts); err == nil {
		t.Fatal("MoEF16TilesBytes accepted more slots than experts")
	}

	dev := openTestDevice(t)
	const hidden, ffn = int64(256), int64(256)
	rowBytes, err := tensor.Q4_K.RowBytes(hidden)
	mustHIP(t, err)
	downRowBytes, err := tensor.Q4_K.RowBytes(ffn)
	mustHIP(t, err)
	logits := testBuffer(t, dev, int(rows*experts*4))
	ids := testBuffer(t, dev, int(slots*4))
	weights := testBuffer(t, dev, int(slots*4))
	counts := testBuffer(t, dev, int(experts*4))
	offsets := testBuffer(t, dev, int(experts*4))
	assignRows := testBuffer(t, dev, int(padded*4))
	assignSlots := testBuffer(t, dev, int(padded*4))
	assignWeights := testBuffer(t, dev, int(padded*4))
	tiles := testBuffer(t, dev, int(bytes))
	norm := testBuffer(t, dev, int(rows*hidden*2))
	gate := testBuffer(t, dev, int(uint64(experts*ffn)*rowBytes))
	up := testBuffer(t, dev, int(uint64(experts*ffn)*rowBytes))
	down := testBuffer(t, dev, int(uint64(experts*hidden)*downRowBytes))
	act := testBuffer(t, dev, int(padded*ffn*2))
	out := testBuffer(t, dev, int(slots*hidden*4))
	shortAct := testBuffer(t, dev, int(act.Bytes()-2))

	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	if err := plan.AddMoERouteCompactF16Tiles(logits, ids, weights, counts,
		assignRows, assignSlots, assignWeights, offsets, nil, 0, rows, experts, used); err == nil {
		t.Fatal("F16 tile route accepted a nil descriptor buffer")
	}
	mmqTiles := testBuffer(t, dev, int(bytes))
	if err := plan.AddMoERouteCompactF16Tiles(logits, ids, weights, counts,
		assignRows, assignSlots, assignWeights, offsets, tiles, 0, rows, experts, used); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddMoERouteCompactTilesFlags(logits, ids, weights, counts,
		assignRows, assignSlots, assignWeights, offsets, mmqTiles, MoEFlagF16Tiles, rows, experts, used); err == nil {
		t.Fatal("MMQ tile form accepted the F16 tiles flag")
	}
	if err := plan.AddMoEGateUpF16Tiles(norm, gate, up, counts, assignRows, act,
		offsets, tiles, hidden, ffn, rows, experts, used, tensor.Q4_K, 0); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddMoEDownF16Tiles(act, down, counts, assignRows, assignSlots,
		out, offsets, tiles, ffn, hidden, rows, experts, used, tensor.Q4_K, 0); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddMoEGateUpF16(norm, gate, up, counts, assignRows, act,
		offsets, hidden, ffn, rows, experts, used, tensor.Q4_K, MoEFlagF16Tiles); err == nil {
		t.Fatal("F16 gate/up accepted the tiles flag without a descriptor buffer")
	}
	if err := plan.AddMoEGateUpF16Tiles(norm, gate, up, counts, assignRows, act,
		offsets, tiles, hidden, ffn, rows, experts, used, tensor.Q4_K,
		MoEF16FlagReference); err == nil {
		t.Fatal("F16 gate/up accepted tiles together with the reference route")
	}
	if err := plan.AddMoEGateUpF16(norm, gate, up, counts, assignRows, act,
		offsets, hidden, ffn, rows, experts, used, tensor.Q4_K,
		MoEF16FlagWide); err == nil {
		t.Fatal("F16 gate/up accepted the wide route without tiles")
	}
	if err := plan.AddMoEDownF16Tiles(act, down, counts, assignRows, assignSlots,
		out, offsets, tiles, ffn, hidden, rows, experts, used, tensor.Q4_K,
		MoEF16FlagReference); err == nil {
		t.Fatal("F16 down accepted tiles together with the reference route")
	}
	if err := plan.AddMoEDownF16(act, down, counts, assignRows, assignSlots,
		out, offsets, ffn, hidden, rows, experts, used, tensor.Q4_K,
		MoEF16FlagWide); err == nil {
		t.Fatal("F16 down accepted the wide route without tiles")
	}
	if err := plan.AddMoEDownF16Tiles(act, down, counts, assignRows, assignSlots,
		out, offsets, tiles, ffn, 128, rows, experts, used, tensor.Q4_K,
		MoEF16FlagWide); err == nil {
		t.Fatal("F16 down accepted a 128-aligned hidden width for the wide route")
	}
	if err := plan.AddMoEDownF16Tiles(shortAct, down, counts, assignRows, assignSlots,
		out, offsets, tiles, ffn, hidden, rows, experts, used, tensor.Q4_K, 0); err == nil {
		t.Fatal("F16 down accepted an undersized padded activation tile")
	}
	if err := plan.AddMoEGateUpF16Tiles(norm, gate, up, counts, assignRows, act,
		offsets, tiles, hidden, ffn, rows, experts, used, tensor.Q4_K,
		MoEF16FlagWide); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddMoEDownF16Tiles(act, down, counts, assignRows, assignSlots,
		out, offsets, tiles, ffn, hidden, rows, experts, used, tensor.Q4_K,
		MoEF16FlagWide); err != nil {
		t.Fatal(err)
	}

	ops := plan.Ops()
	if len(ops) != 5 {
		t.Fatalf("plan holds %d operations, want 5", len(ops))
	}
	if ops[0].Code != opinfo.OpMoERoute || ops[0].Flags&MoEFlagF16Tiles == 0 ||
		ops[0].Slots[9] != tiles.ID() {
		t.Fatalf("unexpected F16 tile route op: %+v", ops[0])
	}
	if ops[1].Code != opinfo.OpMoEGateUp || ops[1].Route != opinfo.RouteMoEF16 ||
		ops[1].Flags&MoEFlagF16Tiles == 0 || ops[1].Slots[7] != tiles.ID() {
		t.Fatalf("unexpected tiled F16 gate/up op: %+v", ops[1])
	}
	if ops[2].Code != opinfo.OpMoEDown || ops[2].Route != opinfo.RouteMoEF16 ||
		ops[2].Flags&MoEFlagF16Tiles == 0 || ops[2].Slots[7] != tiles.ID() {
		t.Fatalf("unexpected tiled F16 down op: %+v", ops[2])
	}
	if ops[3].Code != opinfo.OpMoEGateUp || ops[3].Flags&MoEF16FlagWide == 0 {
		t.Fatalf("unexpected wide F16 gate/up op: %+v", ops[3])
	}
	if ops[4].Code != opinfo.OpMoEDown || ops[4].Flags&MoEF16FlagWide == 0 {
		t.Fatalf("unexpected wide F16 down op: %+v", ops[4])
	}
}
