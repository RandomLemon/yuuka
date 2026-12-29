//go:build hip && linux

package hip

import (
	"strings"
	"testing"
)

// TestPlanBoundBufferClosedAfterSubmit pins the constant-time bound-buffer
// check: a plan that already validated its buffers must still reject a
// submission after one of them is closed, and it must accept the submissions
// in between.
func TestPlanBoundBufferClosedAfterSubmit(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	src, err := dev.Alloc(64)
	if err != nil {
		t.Fatal(err)
	}
	dst, err := dev.Alloc(64)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()

	if err := p.AddOp(CopySpec{
		Elements: 4,
		Slots:    [2]BufferSlot{{Buf: dst}, {Buf: src}},
	}); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		if err := p.Execute(stream, 0, 0, false, nil); err != nil {
			t.Fatalf("execute %d before the close: %v", i, err)
		}
	}
	if err := src.Close(); err != nil {
		t.Fatal(err)
	}
	err = p.Execute(stream, 0, 0, false, nil)
	if err == nil {
		t.Fatal("execute after closing a bound buffer was accepted")
	}
	if !strings.Contains(err.Error(), "bound buffer is closed") {
		t.Fatalf("unexpected error after the close: %v", err)
	}
}
