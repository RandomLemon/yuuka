//go:build hip && linux

package hip

import (
	"encoding/binary"
	"strings"
	"testing"
	"time"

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

func TestABIAndCloseContracts(t *testing.T) {
	if RequiredABI != 57 || ABIVersion() != RequiredABI {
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

// closeMustNotFinishWhileCallsAreInFlight fails when a close that was started
// while calls are admitted returns, or destroys the handle, before the test
// releases them.
func closeMustNotFinishWhileCallsAreInFlight(t *testing.T, closed <-chan error, destroyed <-chan struct{}) {
	t.Helper()
	select {
	case err := <-closed:
		t.Fatalf("close finished while a call was in flight: %v", err)
	case <-destroyed:
		t.Fatal("close destroyed the handle while a call was in flight")
	case <-time.After(100 * time.Millisecond):
	}
}

// lockMustStayFreeWhileCloseWaits fails when the handle lock is held while
// close waits for in-flight calls, which would stall every closed-handle check
// on the same handle.
func lockMustStayFreeWhileCloseWaits(t *testing.T, gate *handleGate) {
	t.Helper()
	lockFree := make(chan struct{})
	go func() {
		gate.mu.Lock()
		gate.mu.Unlock()
		close(lockFree)
	}()
	select {
	case <-lockFree:
	case <-time.After(2 * time.Second):
		t.Fatal("close held the handle lock while it waited for in-flight calls")
	}
}

func TestHandleGateCloseWaitsForInFlightCall(t *testing.T) {
	var gate handleGate
	if !gate.acquire() {
		t.Fatal("an open gate must admit a call")
	}

	destroyed := make(chan struct{})
	closed := make(chan error, 1)
	started := make(chan struct{})
	go func() {
		close(started)
		closed <- gate.close(func() error {
			close(destroyed)
			return nil
		})
	}()
	<-started

	closeMustNotFinishWhileCallsAreInFlight(t, closed, destroyed)
	lockMustStayFreeWhileCloseWaits(t, &gate)

	gate.release()

	select {
	case err := <-closed:
		if err != nil {
			t.Fatalf("close: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("close did not finish after the in-flight call ended")
	}
	if gate.acquire() {
		t.Fatal("a closed gate admitted a call")
	}
	if err := gate.close(func() error {
		t.Error("a second close destroyed the handle again")
		return nil
	}); err != nil {
		t.Fatalf("second close: %v", err)
	}
}

func TestHandleGateCloseWaitsForEveryInFlightCall(t *testing.T) {
	var gate handleGate
	for i := 0; i < 3; i++ {
		if !gate.acquire() {
			t.Fatalf("an open gate must admit call %d", i)
		}
	}

	destroyed := make(chan struct{})
	closed := make(chan error, 1)
	started := make(chan struct{})
	go func() {
		close(started)
		closed <- gate.close(func() error {
			close(destroyed)
			return nil
		})
	}()
	<-started

	closeMustNotFinishWhileCallsAreInFlight(t, closed, destroyed)
	lockMustStayFreeWhileCloseWaits(t, &gate)

	gate.release()
	gate.release()
	closeMustNotFinishWhileCallsAreInFlight(t, closed, destroyed)

	gate.release()
	select {
	case err := <-closed:
		if err != nil {
			t.Fatalf("close: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("close did not finish after the last in-flight call ended")
	}
}

// TestStreamSynchronizeConcurrentWithClose races a stream synchronize against
// Close. Neither order may crash, Close must report success, and a synchronize
// that starts after Close must still fail explicitly. The completion event
// recorded with the copy proves the queued work finished before the buffers
// are freed, whichever side of the race won.
func TestStreamSynchronizeConcurrentWithClose(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	const bytes = 4 << 20
	for i := 0; i < 8; i++ {
		stream, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		src, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		ev, err := dev.NewEvent()
		if err != nil {
			t.Fatal(err)
		}
		if err := dev.CopyBuffer(stream, dst, 0, src, 0, bytes, ev); err != nil {
			t.Fatal(err)
		}

		synced := make(chan error, 1)
		go func() { synced <- stream.Synchronize() }()
		if err := stream.Close(); err != nil {
			t.Fatalf("close: %v", err)
		}
		if err := <-synced; err != nil && !strings.Contains(err.Error(), "stream is closed") {
			t.Fatalf("synchronize concurrent with close: %v", err)
		}
		if err := ev.Wait(); err != nil {
			t.Fatalf("completion event after close: %v", err)
		}
		if err := stream.Synchronize(); err == nil ||
			!strings.Contains(err.Error(), "stream is closed") {
			t.Fatalf("synchronize after close = %v, want a closed-stream error", err)
		}
		if err := ev.Close(); err != nil {
			t.Fatal(err)
		}
		if err := src.Close(); err != nil {
			t.Fatal(err)
		}
		if err := dst.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// TestEventWaitConcurrentWithClose races an event wait against Close on an
// event that already has a recorded completion. The stream stays open, so the
// queued work can be synchronized before the buffers are freed.
func TestEventWaitConcurrentWithClose(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	const bytes = 4 << 20
	for i := 0; i < 8; i++ {
		stream, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		src, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		ev, err := dev.NewEvent()
		if err != nil {
			t.Fatal(err)
		}
		if err := dev.CopyBuffer(stream, dst, 0, src, 0, bytes, ev); err != nil {
			t.Fatal(err)
		}

		waited := make(chan error, 1)
		go func() { waited <- ev.Wait() }()
		if err := ev.Close(); err != nil {
			t.Fatalf("close: %v", err)
		}
		if err := <-waited; err != nil && !strings.Contains(err.Error(), "event is closed") {
			t.Fatalf("wait concurrent with close: %v", err)
		}
		if err := ev.Wait(); err == nil || !strings.Contains(err.Error(), "event is closed") {
			t.Fatalf("wait after close = %v, want a closed-event error", err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		if err := stream.Close(); err != nil {
			t.Fatal(err)
		}
		if err := src.Close(); err != nil {
			t.Fatal(err)
		}
		if err := dst.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// TestDeviceAllocConcurrentWithClose races device allocation against Close. An
// allocation either completes before the handle is destroyed or reports a
// closed device, and an allocation that starts after Close must fail.
func TestDeviceAllocConcurrentWithClose(t *testing.T) {
	const bytes = 8 << 20
	for i := 0; i < 4; i++ {
		dev, err := Open(0)
		if err != nil {
			t.Skipf("no HIP device: %v", err)
		}
		results := make(chan error, 2)
		for j := 0; j < 2; j++ {
			go func() {
				buf, err := dev.Alloc(bytes)
				if err == nil {
					err = buf.Close()
				}
				results <- err
			}()
		}
		if err := dev.Close(); err != nil {
			t.Fatalf("device close: %v", err)
		}
		for j := 0; j < 2; j++ {
			if err := <-results; err != nil && !strings.Contains(err.Error(), "device is closed") {
				t.Fatalf("alloc concurrent with close: %v", err)
			}
		}
		if _, err := dev.Alloc(1024); err == nil ||
			!strings.Contains(err.Error(), "device is closed") {
			t.Fatalf("alloc after close = %v, want a closed-device error", err)
		}
	}
}

// TestSubmissionConcurrentWithStreamClose races plan execution, graph replay,
// and a buffered copy against Close on the stream they submit to. Every
// submission in the loop records the completion event, so waiting on that event
// afterwards proves the queued work finished before the buffers are freed; the
// stream is destroyed by then and cannot be synchronized.
func TestSubmissionConcurrentWithStreamClose(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	const bytes = 1 << 20
	for round := 0; round < 8; round++ {
		stream, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		ev, err := dev.NewEvent()
		if err != nil {
			t.Fatal(err)
		}
		src, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		dyn, err := dev.Alloc(8)
		if err != nil {
			t.Fatal(err)
		}
		p, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		// AddCopy counts FP32 elements, not bytes.
		if err := p.AddCopy(dst, src, int64(bytes/4)); err != nil {
			t.Fatal(err)
		}
		g, err := p.CaptureGraph(stream, dyn, false)
		if err != nil {
			t.Fatalf("capture graph: %v", err)
		}

		done := make(chan error, 1)
		go func() {
			for i := 0; i < 64; i++ {
				if err := dev.CopyBuffer(stream, dst, 0, src, 0, bytes, ev); err != nil {
					done <- err
					return
				}
				if err := p.Execute(stream, 0, 0, false, ev); err != nil {
					done <- err
					return
				}
				if err := g.Replay(stream, ev); err != nil {
					done <- err
					return
				}
			}
			done <- nil
		}()

		if err := stream.Close(); err != nil {
			t.Fatalf("stream close: %v", err)
		}
		if err := <-done; err != nil && !strings.Contains(err.Error(), "stream is closed") {
			t.Fatalf("submission concurrent with stream close: %v", err)
		}
		if err := ev.Wait(); err != nil {
			t.Fatalf("completion event after stream close: %v", err)
		}

		// A submission that starts after Close must still fail explicitly.
		for name, submit := range map[string]func() error{
			"memset":      func() error { return dev.Memset(stream, dst, 0, bytes) },
			"copy":        func() error { return dev.CopyBuffer(stream, dst, 0, src, 0, bytes, ev) },
			"set dynamic": func() error { return dev.SetDynamic(stream, dyn, 1, 1) },
			"execute":     func() error { return p.Execute(stream, 0, 0, false, ev) },
			"replay":      func() error { return g.Replay(stream, ev) },
		} {
			if err := submit(); err == nil || !strings.Contains(err.Error(), "stream is closed") {
				t.Fatalf("%s after stream close = %v, want a closed-stream error", name, err)
			}
		}

		if err := g.Close(); err != nil {
			t.Fatal(err)
		}
		if err := p.Close(); err != nil {
			t.Fatal(err)
		}
		if err := ev.Close(); err != nil {
			t.Fatal(err)
		}
		if err := src.Close(); err != nil {
			t.Fatal(err)
		}
		if err := dst.Close(); err != nil {
			t.Fatal(err)
		}
		if err := dyn.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// TestSubmissionConcurrentWithEventClose races plan execution against Close on
// the completion event it records. The stream stays open, so its synchronize
// proves the queued work finished before the buffers are freed.
func TestSubmissionConcurrentWithEventClose(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	const bytes = 1 << 20
	for round := 0; round < 8; round++ {
		stream, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		ev, err := dev.NewEvent()
		if err != nil {
			t.Fatal(err)
		}
		src, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		p, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		// AddCopy counts FP32 elements, not bytes.
		if err := p.AddCopy(dst, src, int64(bytes/4)); err != nil {
			t.Fatal(err)
		}

		done := make(chan error, 1)
		go func() {
			for i := 0; i < 64; i++ {
				if err := p.Execute(stream, 0, 0, false, ev); err != nil {
					done <- err
					return
				}
			}
			done <- nil
		}()

		if err := ev.Close(); err != nil {
			t.Fatalf("event close: %v", err)
		}
		if err := <-done; err != nil && !strings.Contains(err.Error(), "event is closed") {
			t.Fatalf("submission concurrent with event close: %v", err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		if err := p.Execute(stream, 0, 0, false, ev); err == nil ||
			!strings.Contains(err.Error(), "event is closed") {
			t.Fatalf("execute after event close = %v, want a closed-event error", err)
		}
		if err := dev.CopyBuffer(stream, dst, 0, src, 0, bytes, ev); err == nil ||
			!strings.Contains(err.Error(), "event is closed") {
			t.Fatalf("copy after event close = %v, want a closed-event error", err)
		}

		if err := p.Close(); err != nil {
			t.Fatal(err)
		}
		if err := stream.Close(); err != nil {
			t.Fatal(err)
		}
		if err := src.Close(); err != nil {
			t.Fatal(err)
		}
		if err := dst.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
