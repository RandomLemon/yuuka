//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestPlanOpShadow checks that the Go-side shadow records what the plan was
// given: code, dimensions, dtype selector, buffer identity, and the role of
// each slot.
func TestPlanOpShadow(t *testing.T) {
	dev := openTestDevice(t)
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if got := plan.Ops(); len(got) != 0 || plan.OpCount() != 0 {
		t.Fatalf("new plan holds %d operations", len(got))
	}

	// A Q4_K row at 256 values is 144 bytes, so four output rows are 576.
	w, err := dev.Alloc(4 * 144)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	x, err := dev.Alloc(256 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	out, err := dev.Alloc(4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if err := plan.AddGemv(w, x, out, 256, 4, tensor.Q4_K); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddCopy(out, x, 4); err != nil {
		t.Fatal(err)
	}
	if err := plan.Add(out, x, 4); err != nil {
		t.Fatal(err)
	}
	plan.MarkTail()
	if err := plan.AddScale(out, 4, 0.5); err != nil {
		t.Fatal(err)
	}

	ops := plan.Ops()
	if len(ops) != 4 || plan.OpCount() != 4 {
		t.Fatalf("plan holds %d operations, want 4", len(ops))
	}
	gemv := ops[0]
	if gemv.Index != 0 || gemv.Code != opinfo.OpGemv || gemv.Name() != "gemv" {
		t.Fatalf("gemv shadow: %+v", gemv)
	}
	if gemv.N[0] != 256 || gemv.N[1] != 4 {
		t.Fatalf("gemv dimensions: %v", gemv.N)
	}
	if gemv.U[0] != uint32(tensor.Q4_K) {
		t.Fatalf("gemv dtype selector %d, want %d", gemv.U[0], tensor.Q4_K)
	}
	if gemv.Bufs[0] != w.ID() || gemv.Bufs[1] != x.ID() || gemv.Bufs[2] != out.ID() {
		t.Fatalf("gemv buffers %v do not identify the added buffers", gemv.Bufs)
	}
	if gemv.Roles[0] != opinfo.RoleWeight || gemv.Roles[1] != opinfo.RoleActivation ||
		gemv.Roles[2] != opinfo.RoleOutput {
		t.Fatalf("gemv roles: %v", gemv.Roles)
	}
	if gemv.Tail() {
		t.Fatal("operation before MarkTail is marked as tail")
	}
	if copyOp := ops[1]; copyOp.Name() != "copy" || copyOp.Bufs[0] != out.ID() ||
		copyOp.Roles[0] != opinfo.RoleOutput {
		t.Fatalf("copy shadow: %+v", copyOp)
	}
	if addOp := ops[2]; addOp.Name() != "add" || addOp.Roles[0] != opinfo.RoleAccumulator {
		t.Fatalf("add shadow: %+v", addOp)
	}
	scale := ops[3]
	if !scale.Tail() || scale.Index != 3 || scale.Name() != "scale" {
		t.Fatalf("tail shadow: %+v", scale)
	}
	// Ops returns a copy: mutating it must not change the plan's record.
	ops[0].Code = 0
	if plan.Ops()[0].Code != opinfo.OpGemv {
		t.Fatal("Ops returned an aliased slice")
	}
}

// TestProfiledTailAlignment checks the property ExecuteProfiled documents: with
// runTail=false the returned times line up with a prefix of the shadow.
func TestProfiledTailAlignment(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()
	x, err := dev.Alloc(4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	y, err := dev.Alloc(4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer y.Close()
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if err := plan.AddCopy(y, x, 4); err != nil {
		t.Fatal(err)
	}
	plan.MarkTail()
	if err := plan.AddScale(y, 4, 2); err != nil {
		t.Fatal(err)
	}
	if len(plan.Ops()) != 2 {
		t.Fatalf("plan holds %d operations, want 2", len(plan.Ops()))
	}
	times, err := plan.ExecuteProfiled(stream, 0, 0, false, event)
	if err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	if len(times) != 1 {
		t.Fatalf("profiled %d operations without the tail, want 1", len(times))
	}
	if times[0].Code != opinfo.OpCopy {
		t.Fatalf("profiled operation %d (%s), want copy", times[0].Code, opinfo.OpName(times[0].Code))
	}
	full, err := plan.ExecuteProfiled(stream, 0, 0, true, event)
	if err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	if len(full) != len(plan.Ops()) {
		t.Fatalf("profiled %d operations with the tail, plan holds %d", len(full),
			len(plan.Ops()))
	}
	for i, info := range plan.Ops() {
		if full[i].Code != info.Code {
			t.Fatalf("operation %d: profiled code %d, shadow code %d", i, full[i].Code,
				info.Code)
		}
	}
}
