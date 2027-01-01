//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
)

// TestPlanParallelSchedule pins the ABI 49 Go plan API: side-stream ranges
// marshal and inspect, serial and parallel execution are bit-identical, the
// profiled side-stream path keeps plan order, graph capture supports both
// schedules, and invalid ranges are rejected before execution.
func TestPlanParallelSchedule(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	side, err := dev.NewStream()
	mustHIP(t, err)
	defer side.Close()
	event, err := dev.NewEvent()
	mustHIP(t, err)
	defer event.Close()
	a := testFloats(t, dev, []float32{1})
	b := testFloats(t, dev, []float32{2})
	c := testFloats(t, dev, []float32{3})
	main0 := testBuffer(t, dev, 4)
	s1 := testBuffer(t, dev, 4)
	m1 := testBuffer(t, dev, 4)
	combined := testBuffer(t, dev, 4)
	tailOut := testBuffer(t, dev, 4)
	p, err := dev.NewPlan()
	mustHIP(t, err)
	defer func() { mustHIP(t, p.Close()) }()
	mustHIP(t, p.AddCopy(main0, a, 1))            // 0 main
	mustHIP(t, p.AddCopy(s1, c, 1))               // 1 side begin
	mustHIP(t, p.AddScale(s1, 1, 2))              // 2 side end
	mustHIP(t, p.AddCopy(m1, b, 1))               // 3 main
	mustHIP(t, p.AddSiluMul(s1, m1, combined, 1)) // 4 join: silu(c*2)*b
	p.MarkTail()
	mustHIP(t, p.AddCopy(tailOut, combined, 1)) // 5 tail

	if p.HasParallel() || len(p.ParallelRanges()) != 0 {
		t.Fatal("plan has parallel ranges before registration")
	}
	if err := p.AddParallel(1, 3, 4); err != nil {
		t.Fatal(err)
	}
	if !p.HasParallel() {
		t.Fatal("plan does not report its parallel range")
	}
	ranges := p.ParallelRanges()
	if len(ranges) != 1 || ranges[0] != (ParallelRange{Begin: 1, End: 3, Join: 4}) {
		t.Fatalf("parallel ranges = %+v", ranges)
	}

	readTail := func() float32 {
		t.Helper()
		got := make([]float32, 1)
		mustHIP(t, dev.DownloadFloats(got, tailOut))
		return got[0]
	}
	readCombined := func() float32 {
		t.Helper()
		got := make([]float32, 1)
		mustHIP(t, dev.DownloadFloats(got, combined))
		return got[0]
	}

	// Serial execution with and without the tail is the oracle.
	mustHIP(t, dev.UploadFloats(tailOut, []float32{0}))
	mustHIP(t, p.Execute(stream, 0, 0, false, event))
	mustHIP(t, event.Wait())
	serialCombined := readCombined()
	if serialCombined == 0 || readTail() != 0 {
		t.Fatalf("serial skip: combined=%g tail=%g", serialCombined, readTail())
	}
	mustHIP(t, dev.UploadFloats(tailOut, []float32{0}))
	mustHIP(t, p.Execute(stream, 0, 0, true, event))
	mustHIP(t, event.Wait())
	serialTail := readTail()
	if serialTail != serialCombined {
		t.Fatalf("serial tail=%g want combined=%g", serialTail, serialCombined)
	}

	// Parallel execution matches serial execution bit for bit and repeats.
	for _, runTail := range []bool{false, true} {
		mustHIP(t, dev.UploadFloats(tailOut, []float32{0}))
		mustHIP(t, p.ExecuteParallel(stream, side, 0, 0, runTail, event))
		mustHIP(t, event.Wait())
		if readCombined() != serialCombined {
			t.Fatalf("parallel tail=%t combined=%g want %g",
				runTail, readCombined(), serialCombined)
		}
		wantTail := float32(0)
		if runTail {
			wantTail = serialTail
		}
		if got := readTail(); got != wantTail {
			t.Fatalf("parallel tail=%t tail=%g want %g", runTail, got, wantTail)
		}
		mustHIP(t, p.ExecuteParallel(stream, side, 0, 0, runTail, event))
		mustHIP(t, event.Wait())
		if readCombined() != serialCombined || readTail() != wantTail {
			t.Fatalf("parallel repeat tail=%t output differs", runTail)
		}
	}

	// Profiled side-stream execution returns plan-order codes and both tail
	// lengths.
	times, err := p.ExecuteProfiledParallel(stream, side, 0, 0, true, nil)
	mustHIP(t, err)
	if len(times) != 6 {
		t.Fatalf("profiled parallel returned %d timings, want 6", len(times))
	}
	wantCodes := []uint32{opinfo.OpCopy, opinfo.OpCopy, opinfo.OpScale, opinfo.OpCopy, opinfo.OpSiluMul, opinfo.OpCopy}
	for i, tm := range times {
		if tm.Code != wantCodes[i] {
			t.Fatalf("timing %d code=%d want %d", i, tm.Code, wantCodes[i])
		}
	}
	times, err = p.ExecuteProfiledParallel(stream, side, 0, 0, false, nil)
	mustHIP(t, err)
	if len(times) != 5 {
		t.Fatalf("profiled parallel without tail returned %d timings, want 5", len(times))
	}
	times, err = p.ExecuteProfiled(stream, 0, 0, true, nil)
	mustHIP(t, err)
	if len(times) != 6 {
		t.Fatalf("profiled serial returned %d timings, want 6", len(times))
	}

	// Graph capture supports the serial fallback and the parallel schedule.
	dynamic := testBuffer(t, dev, 8)
	serialGraph, err := p.CaptureGraph(stream, dynamic, true)
	mustHIP(t, err)
	defer serialGraph.Close()
	mustHIP(t, dev.UploadFloats(tailOut, []float32{0}))
	mustHIP(t, serialGraph.Replay(stream, event))
	mustHIP(t, event.Wait())
	if readTail() != serialTail {
		t.Fatalf("serial graph replay=%g want %g", readTail(), serialTail)
	}
	parallelGraph, err := p.CaptureGraphParallel(stream, side, dynamic, true)
	mustHIP(t, err)
	defer parallelGraph.Close()
	mustHIP(t, dev.UploadFloats(tailOut, []float32{0}))
	mustHIP(t, parallelGraph.Replay(stream, event))
	mustHIP(t, event.Wait())
	if readTail() != serialTail {
		t.Fatalf("parallel graph replay=%g want %g", readTail(), serialTail)
	}

	// Rejections.
	if err := p.AddParallel(1, 1, 4); err == nil {
		t.Fatal("empty parallel range accepted")
	}
	if err := p.AddParallel(1, 3, 2); err == nil {
		t.Fatal("join before range end accepted")
	}
	if err := p.AddParallel(1, 3, 6); err == nil {
		t.Fatal("join past plan end accepted")
	}
	if err := p.AddParallel(4, 5, 5); err == nil {
		t.Fatal("range overlapping previous join accepted")
	}
	if err := p.AddParallel(-1, 1, 2); err == nil {
		t.Fatal("negative parallel range accepted")
	}
	if err := p.ExecuteParallel(stream, nil, 0, 0, true, nil); err == nil {
		t.Fatal("parallel execute accepted a nil side stream")
	}
	if err := p.ExecuteParallel(nil, side, 0, 0, true, nil); err == nil {
		t.Fatal("parallel execute accepted a nil main stream")
	}
	if _, err := p.ExecuteProfiledParallel(stream, nil, 0, 0, true, nil); err == nil {
		t.Fatal("profiled parallel accepted a nil side stream")
	}
	if _, err := p.CaptureGraphParallel(stream, side, nil, true); err == nil {
		t.Fatal("parallel graph capture accepted a nil dynamic buffer")
	}
}
