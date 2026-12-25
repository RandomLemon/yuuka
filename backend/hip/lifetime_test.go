//go:build hip && linux

package hip

import (
	"encoding/binary"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestDynamicSetStreamOrder(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	s, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	dyn, err := dev.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	defer dyn.Close()
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.AddDynamicAdvance(7); err != nil {
		t.Fatal(err)
	}
	g, err := p.CaptureGraph(s, dyn, true)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	for i := uint32(0); i < 16; i++ {
		pos := 0xf0000000 + i*100
		if err := dev.SetDynamic(s, dyn, 5, pos-1); err != nil {
			t.Fatal(err)
		}
		if err := dev.SetDynamic(s, dyn, 9, pos); err != nil {
			t.Fatal(err)
		}
		if err := g.Replay(s, nil); err != nil {
			t.Fatal(err)
		}
		if err := s.Synchronize(); err != nil {
			t.Fatal(err)
		}
		raw := make([]byte, 8)
		if err := dev.Download(raw, dyn); err != nil {
			t.Fatal(err)
		}
		if got := binary.LittleEndian.Uint32(raw[0:4]); got != 9 {
			t.Fatalf("token = %d, want 9", got)
		}
		if got := binary.LittleEndian.Uint32(raw[4:8]); got != pos+7 {
			t.Fatalf("position = %#x, want %#x", got, pos+7)
		}
	}
}

func TestParallelRuntimeErrorRecordsCompletion(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	side, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer side.Close()
	ev, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer ev.Close()

	src, err := dev.Alloc(256)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	out, err := dev.Alloc(256)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	kvPool, err := dev.Alloc(16 * 4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer kvPool.Close()
	vPool, err := dev.Alloc(16 * 4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer vPool.Close()
	table, err := dev.Alloc(64)
	if err != nil {
		t.Fatal(err)
	}
	defer table.Close()
	// Block table entries index KV pool blocks; initialize them explicitly so
	// recycled device memory cannot hold out-of-range block IDs.
	if err := dev.Memset(stream, table, 0, table.Bytes()); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}

	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if err := p.AddCopy(out, src, 32); err != nil {
		t.Fatal(err)
	}
	if err := p.AddKVWritePagedFormatAt(src, src, kvPool, vPool, table,
		16, 4, 4, tensor.F32); err != nil {
		t.Fatal(err)
	}
	if err := p.AddCopy(out, src, 4); err != nil {
		t.Fatal(err)
	}
	if err := p.AddParallel(0, 1, 2); err != nil {
		t.Fatal(err)
	}
	// Position 16 exceeds capacity 4 -> runtime dispatch failure after side fork.
	if err := p.ExecuteParallel(stream, side, 0, 16, false, ev); err == nil {
		t.Fatal("ExecuteParallel with out-of-range KV position succeeded")
	}
	if err := ev.Wait(); err != nil {
		t.Fatalf("completion event must be waitable after failed submission: %v", err)
	}
	// Subsequent valid execution on the same plan and streams succeeds.
	if err := p.ExecuteParallel(stream, side, 0, 0, false, ev); err != nil {
		t.Fatalf("ExecuteParallel after failure: %v", err)
	}
	if err := ev.Wait(); err != nil {
		t.Fatal(err)
	}
}

func TestABI52AndCloseContracts(t *testing.T) {
	if RequiredABI != 54 || ABIVersion() != RequiredABI {
		t.Fatalf("ABI mismatch: RequiredABI=%d library=%d", RequiredABI, ABIVersion())
	}
	if err := checkABI(RequiredABI - 1); err == nil ||
		!strings.Contains(err.Error(), "shared library ABI") {
		t.Fatalf("ABI mismatch check must fail explicitly, got %v", err)
	}
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	s, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	ev, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	b, err := dev.Alloc(64)
	if err != nil {
		t.Fatal(err)
	}
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	for i, closer := range []interface{ Close() error }{b, p, ev, s, dev} {
		for attempt := 0; attempt < 2; attempt++ {
			if err := closer.Close(); err != nil {
				t.Fatalf("closer %d close %d failed: %v", i, attempt, err)
			}
		}
	}
}

func TestPlanAndGraphClosedBufferLifetime(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	dyn, err := dev.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	defer dyn.Close()

	newPlan := func() (*Plan, *Buffer, *Buffer) {
		src, err := dev.Alloc(64)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := dev.Alloc(64)
		if err != nil {
			t.Fatal(err)
		}
		p, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		if err := p.AddCopy(dst, src, 4); err != nil {
			t.Fatal(err)
		}
		return p, src, dst
	}

	// Closing a bound buffer after plan creation rejects Execute and
	// CaptureGraph, and Plan.Close is idempotent and clears shadow state.
	p, src, dst := newPlan()
	defer src.Close()
	defer dst.Close()
	g, err := p.CaptureGraph(stream, dyn, false)
	if err != nil {
		t.Fatalf("capture graph: %v", err)
	}
	if err := src.Close(); err != nil {
		t.Fatal(err)
	}
	if err := src.Close(); err != nil {
		t.Fatalf("second Buffer.Close must be idempotent: %v", err)
	}
	if err := p.Execute(stream, 0, 0, false, nil); err == nil {
		t.Fatal("Execute with closed bound buffer succeeded")
	}
	if _, err := p.CaptureGraph(stream, dyn, false); err == nil {
		t.Fatal("CaptureGraph with closed bound buffer succeeded")
	}
	if err := g.Replay(stream, nil); err == nil {
		t.Fatal("Graph.Replay with closed bound buffer succeeded")
	}
	// Native plan and graph refs keep memory alive until their own Close.
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if p.OpCount() != 0 || len(p.Ops()) != 0 || len(p.ParallelRanges()) != 0 {
		t.Fatal("Plan.Close did not clear shadow state")
	}
	if err := p.Execute(stream, 0, 0, false, nil); err == nil {
		t.Fatal("Execute on closed plan succeeded")
	}
	// Graph still rejects replay until closed, then closes cleanly.
	if err := g.Replay(stream, nil); err == nil {
		t.Fatal("Graph.Replay after bound buffer close succeeded")
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if err := dst.Close(); err != nil {
		t.Fatal(err)
	}

	// Closing the dynamic buffer rejects Graph.Replay.
	p2, src2, dst2 := newPlan()
	defer src2.Close()
	defer dst2.Close()
	defer p2.Close()
	g2, err := p2.CaptureGraph(stream, dyn, false)
	if err != nil {
		t.Fatal(err)
	}
	defer g2.Close()
	if err := dyn.Close(); err != nil {
		t.Fatal(err)
	}
	if err := g2.Replay(stream, nil); err == nil {
		t.Fatal("Graph.Replay with closed dynamic buffer succeeded")
	}

	// Two plans sharing a buffer reject after Close and release cleanly in
	// either order.
	shared, err := dev.Alloc(64)
	if err != nil {
		t.Fatal(err)
	}
	out, err := dev.Alloc(64)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	pa, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	pb, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	if err := pa.AddCopy(out, shared, 4); err != nil {
		t.Fatal(err)
	}
	if err := pb.AddCopy(out, shared, 4); err != nil {
		t.Fatal(err)
	}
	if err := shared.Close(); err != nil {
		t.Fatal(err)
	}
	if err := pa.Execute(stream, 0, 0, false, nil); err == nil {
		t.Fatal("shared plan pa Execute succeeded after Close")
	}
	if err := pb.Execute(stream, 0, 0, false, nil); err == nil {
		t.Fatal("shared plan pb Execute succeeded after Close")
	}
	if err := pb.Close(); err != nil {
		t.Fatal(err)
	}
	if err := pa.Close(); err != nil {
		t.Fatal(err)
	}
}
