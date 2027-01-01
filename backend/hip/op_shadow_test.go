//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
)

// TestOpShadowInfoDerivesDiagnosticFields pins what Plan.Ops materializes from
// a stored record: the submission index, the roles of the (code, route) pair,
// and the first three slot identities are derived, while an unbound slot inside
// the recorded prefix keeps the zero identity and zero offset the shadow has
// always reported for it.
func TestOpShadowInfoDerivesDiagnosticFields(t *testing.T) {
	bufs := []uintptr{0xdead, 0, 0x3000, 0x4000}
	offsets := []uint64{64, 8, 32, 48}
	rec := opShadow{
		code:      opinfo.OpGemv,
		flags:     opinfo.OpFlagTail,
		n:         [6]int64{1, 2, 3, 4, 5, 6},
		u:         [4]uint32{7, 8, 9, 10},
		slotStart: 1,
		slotLen:   3,
	}

	got := rec.info(7, bufs, offsets)
	want := opinfo.OpInfo{
		Index: 7,
		Code:  opinfo.OpGemv,
		Flags: opinfo.OpFlagTail,
		N:     rec.n,
		U:     rec.u,
		Roles: opinfo.OpRoles(opinfo.OpGemv, 0),
	}
	want.Slots[1] = 0x3000
	want.Offsets[1] = 32
	want.Bufs[1] = 0x3000
	want.Slots[2] = 0x4000
	want.Offsets[2] = 48
	want.Bufs[2] = 0x4000
	if got != want {
		t.Fatalf("materialized shadow differs:\ngot  %+v\nwant %+v", got, want)
	}
	if !got.Tail() || got.Name() != opinfo.OpRouteName(opinfo.OpGemv, 0) {
		t.Fatalf("derived tail or name is wrong: tail=%v name=%q", got.Tail(), got.Name())
	}
}

// TestPlanShadowStoresBoundPrefixOnly pins the compact storage: a plan records
// only the bound slot prefix of each operation, keeps the plan-wide slot arrays
// contiguous in submission order, and leaves both untouched when an operation
// is rejected.
func TestPlanShadowStoresBoundPrefixOnly(t *testing.T) {
	dev := openTestDevice(t)
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()

	dst := testBuffer(t, dev, 64)
	src := testBuffer(t, dev, 64)

	if err := plan.AddOp(CopySpec{
		Elements: 4,
		Slots:    [2]BufferSlot{{Buf: dst, Off: 16}, {Buf: src}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddOp(CopySpec{
		Elements: 4,
		Slots:    [2]BufferSlot{{Buf: src}, {Buf: dst}},
	}); err != nil {
		t.Fatal(err)
	}

	if len(plan.ops) != 2 {
		t.Fatalf("stored records = %d, want 2", len(plan.ops))
	}
	for i, rec := range plan.ops {
		if rec.slotStart != 2*i || rec.slotLen != 2 {
			t.Fatalf("record %d covers slots [%d,%d), want [%d,%d)",
				i, rec.slotStart, rec.slotStart+rec.slotLen, 2*i, 2*i+2)
		}
	}
	if len(plan.slotBufs) != 4 || len(plan.slotOffs) != 4 {
		t.Fatalf("slot arrays hold %d identities and %d offsets, want 4 and 4",
			len(plan.slotBufs), len(plan.slotOffs))
	}
	if plan.slotBufs[0] != dst.ID() || plan.slotBufs[1] != src.ID() ||
		plan.slotBufs[2] != src.ID() || plan.slotBufs[3] != dst.ID() {
		t.Fatalf("stored identities do not match the bound buffers: %v", plan.slotBufs)
	}
	if plan.slotOffs[0] != 16 || plan.slotOffs[1] != 0 {
		t.Fatalf("stored offsets = %v, want [16 0 ...]", plan.slotOffs)
	}

	ops := plan.Ops()
	if len(ops) != 2 {
		t.Fatalf("Ops() = %d records, want 2", len(ops))
	}
	for i, op := range ops {
		if op.Index != i {
			t.Fatalf("op %d reports index %d", i, op.Index)
		}
	}
	if ops[0].Slots[0] != dst.ID() || ops[0].Offsets[0] != 16 ||
		ops[0].Bufs[0] != dst.ID() || ops[0].Bufs[1] != src.ID() {
		t.Fatalf("first materialized op is wrong: %+v", ops[0])
	}
	if ops[1].Slots[0] != src.ID() || ops[1].Offsets[0] != 0 ||
		ops[1].Bufs[1] != dst.ID() {
		t.Fatalf("second materialized op is wrong: %+v", ops[1])
	}
	if again := plan.Ops(); again[0] != ops[0] || again[1] != ops[1] {
		t.Fatalf("materialization is not stable across calls:\n%v\n%v", again, ops)
	}

	if err := plan.AddOp(CopySpec{
		Elements: 0,
		Slots:    [2]BufferSlot{{Buf: dst}, {Buf: src}},
	}); err == nil {
		t.Fatal("a zero-element copy was accepted")
	}
	if len(plan.ops) != 2 || len(plan.slotBufs) != 4 || len(plan.slotOffs) != 4 {
		t.Fatalf("a rejected operation changed the shadow: %d records, %d identities, %d offsets",
			len(plan.ops), len(plan.slotBufs), len(plan.slotOffs))
	}
}
