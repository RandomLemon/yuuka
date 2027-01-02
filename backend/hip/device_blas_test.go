//go:build hip && linux

package hip

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestClosedEventAndCrossDevicePrechecks(t *testing.T) {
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
	ev, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	if err := ev.Close(); err != nil {
		t.Fatal(err)
	}
	// Closed non-nil Event must fail with an explicit "event is closed" error.
	if err := ev.Wait(); err == nil {
		t.Fatal("Wait on closed event succeeded")
	}

	src, err := dev.Alloc(1024)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	dst, err := dev.Alloc(1024)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()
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
	if err := p.AddCopy(dst, src, 4); err != nil {
		t.Fatal(err)
	}
	if err := p.Execute(s, 0, 0, true, ev); err == nil ||
		!errors.Is(err, ErrInvalidArgument) || !strings.Contains(err.Error(), "event is closed") {
		t.Fatalf("Execute with closed event = %v, want ErrInvalidArgument mentioning closed event", err)
	}
	if err := dev.CopyBuffer(s, dst, 0, src, 0, 4, ev); err == nil ||
		!strings.Contains(err.Error(), "event is closed") {
		t.Fatalf("CopyBuffer with closed event = %v, want event is closed", err)
	}

	g, err := p.CaptureGraph(s, dyn, false)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if err := g.Replay(s, ev); err == nil || !strings.Contains(err.Error(), "event is closed") {
		t.Fatalf("Replay with closed event = %v, want event is closed", err)
	}

	// White-box Go wrapper device mismatch branches.
	fakeOther := &Device{}
	origStreamDev := s.device
	s.device = fakeOther
	if err := p.Execute(s, 0, 0, true, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Execute on mismatched-device stream error = %v, want ErrInvalidArgument", err)
	}
	s.device = origStreamDev

	origGraphDev := g.device
	g.device = fakeOther
	if err := g.Replay(s, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Replay on mismatched-device graph error = %v, want ErrInvalidArgument", err)
	}
	g.device = origGraphDev

	if err := dev.SetDynamic(s, dyn, 1, 1); err != nil {
		t.Fatalf("SetDynamic after restoring stream device failed: %v", err)
	}
	origDynDev := dyn.device
	dyn.device = fakeOther
	if err := dev.SetDynamic(s, dyn, 1, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("SetDynamic mismatched dynamic device error = %v, want ErrInvalidArgument", err)
	}
	dyn.device = origDynDev
}

func TestConcurrentF16BLASPerStreamHandles(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	const nIn, nOut, batch = 128, 128, 64
	const nStreams = 4

	type lane struct {
		stream *Stream
		event  *Event
		plan   *Plan
		out    *Buffer
		ref    []float32
	}
	lanes := make([]*lane, nStreams)
	for i := range lanes {
		s, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		ev, err := dev.NewEvent()
		if err != nil {
			t.Fatal(err)
		}
		wBytes := make([]byte, nIn*nOut*2)
		xBytes := make([]byte, batch*nIn*2)
		for c := 0; c < nOut; c++ {
			for k := 0; k < nIn; k++ {
				v := float32((c*31+k*17+i*23)%23-11) * 0.125
				binary.LittleEndian.PutUint16(wBytes[(c*nIn+k)*2:], tensor.Float32ToFloat16(v))
			}
		}
		for r := 0; r < batch; r++ {
			for k := 0; k < nIn; k++ {
				v := float32((r*13+k*29+i*41)%17-8) * 0.125
				binary.LittleEndian.PutUint16(xBytes[(r*nIn+k)*2:], tensor.Float32ToFloat16(v))
			}
		}
		w := mustAllocUpload(t, dev, wBytes)
		x := mustAllocUpload(t, dev, xBytes)
		out16, err := dev.Alloc(nOut * batch * 2)
		if err != nil {
			t.Fatal(err)
		}
		out, err := dev.Alloc(nOut * batch * 4)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		if err := plan.AddGemmBlasAt(w, 0, x, out16, out, 0, nIn, nOut, batch); err != nil {
			t.Fatalf("AddGemmBlasAt stream %d: %v", i, err)
		}
		// Reference: sum over K of x[r,k]*w[c,k], rounded once to FP16 like out16.
		ref := make([]float32, batch*nOut)
		for r := 0; r < batch; r++ {
			for c := 0; c < nOut; c++ {
				sum := float32(0)
				for k := 0; k < nIn; k++ {
					xv := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(xBytes[(r*nIn+k)*2:]))
					wv := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(wBytes[(c*nIn+k)*2:]))
					sum += xv * wv
				}
				ref[r*nOut+c] = tensor.Float16ToFloat32(tensor.Float32ToFloat16(sum))
			}
		}
		lanes[i] = &lane{stream: s, event: ev, plan: plan, out: out, ref: ref}
		t.Cleanup(func() {
			_ = plan.Close()
			_ = out.Close()
			_ = out16.Close()
			_ = w.Close()
			_ = x.Close()
			_ = ev.Close()
			_ = s.Close()
		})
	}

	// Interleave asynchronous submissions across all 4 streams, then wait all
	// completion events and verify each lane's result independently.
	for iter := 0; iter < 48; iter++ {
		for _, l := range lanes {
			if err := l.plan.Execute(l.stream, 0, 0, true, l.event); err != nil {
				t.Fatalf("F16 BLAS submit iter %d: %v", iter, err)
			}
		}
		for i, l := range lanes {
			if err := l.event.Wait(); err != nil {
				t.Fatalf("F16 BLAS event wait stream %d iter %d: %v", i, iter, err)
			}
			got := make([]float32, batch*nOut)
			if err := dev.DownloadFloats(got, l.out); err != nil {
				t.Fatal(err)
			}
			for j := range got {
				diff := math.Abs(float64(got[j] - l.ref[j]))
				if diff > 0.02 {
					t.Fatalf("F16 BLAS stream %d iter %d index %d: got %v want %v",
						i, iter, j, got[j], l.ref[j])
				}
			}
		}
	}
}

func TestConcurrentBLASAttentionPerStreamHandles(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()

	const kvHeads, heads, headDim, kvDim = 1, 1, 64, 64
	const rows, capacity, blockSize = 4, 2048, 16
	qBytes := make([]byte, 32*1024)
	kvBytes := make([]byte, capacity*kvDim*2)
	for i := range qBytes[0 : rows*2*headDim*2] {
		qBytes[i] = byte((i*13 + 7) & 0xff)
	}
	for i := 0; i < len(kvBytes); i += 2 {
		v := float32((i/2)%31-15) * 0.03125
		binary.LittleEndian.PutUint16(kvBytes[i:], tensor.Float32ToFloat16(v))
	}
	tableIDs := make([]int32, capacity/blockSize)
	for i := range tableIDs {
		tableIDs[i] = int32(i)
	}

	nStreams := 4
	type lane struct {
		stream   *Stream
		event    *Event
		plan     *Plan
		out      *Buffer
		baseline []byte
	}
	lanes := make([]*lane, nStreams)
	for i := 0; i < nStreams; i++ {
		// Give each stream a distinct Q and K/V content.
		qb := append([]byte(nil), qBytes...)
		kb := append([]byte(nil), kvBytes...)
		for j := 0; j < len(qb); j++ {
			qb[j] = byte((int(qb[j]) + i*29) & 0xff)
		}
		for j := 0; j < len(kb); j++ {
			kb[j] = byte((int(kb[j]) + i*7) & 0xff)
		}
		q := mustAllocUpload(t, dev, qb)
		kp := mustAllocUpload(t, dev, kb)
		vp := mustAllocUpload(t, dev, kb)
		out, err := dev.Alloc(16 * 1024)
		if err != nil {
			t.Fatal(err)
		}
		table, err := dev.Alloc(uint64(len(tableIDs)) * 4)
		if err != nil {
			t.Fatal(err)
		}
		if err := dev.UploadInt32(table, tableIDs); err != nil {
			t.Fatal(err)
		}
		qElems := uint64(heads * rows * headDim)
		kvElems := uint64(kvHeads * capacity * headDim)
		scoreElems := uint64(heads * rows * capacity)
		scratchBytes := 6*qElems + 4*kvElems + 6*scoreElems
		scratch, err := dev.Alloc(scratchBytes)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		if err := plan.AddAttentionPrefillPagedBlasOffsetFormatAt(q, 0, kp, vp, out, 0, table, scratch,
			kvHeads, heads, headDim, kvDim, rows, capacity, blockSize, 0.125, 0,
			float32(route.AttentionPrefillBLASMinPrefix)); err != nil {
			t.Fatalf("AddAttentionPrefillPagedBlasOffsetFormatAt: %v", err)
		}
		s, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		ev, err := dev.NewEvent()
		if err != nil {
			t.Fatal(err)
		}
		// Warmup sequential run to verify BLAS branch and record baseline.
		// position 2044 + rows 4 == 2048 so first+rows >= 2048 selects BLAS route.
		if err := plan.Execute(s, 0, 2044, true, ev); err != nil {
			t.Fatalf("BLAS attention warmup execute: %v", err)
		}
		if err := ev.Wait(); err != nil {
			t.Fatalf("BLAS attention warmup wait: %v", err)
		}
		base := make([]byte, 4096)
		if err := dev.Download(base, out); err != nil {
			t.Fatal(err)
		}
		lanes[i] = &lane{stream: s, event: ev, plan: plan, out: out, baseline: base}
		t.Cleanup(func() {
			_ = plan.Close()
			_ = s.Close()
			_ = ev.Close()
			_ = q.Close()
			_ = kp.Close()
			_ = vp.Close()
			_ = out.Close()
			_ = table.Close()
			_ = scratch.Close()
		})
	}
	// Ensure different streams produced distinct outputs (inputs differ).
	if bytes.Equal(lanes[0].baseline, lanes[1].baseline) {
		t.Fatal("distinct attention inputs produced identical outputs")
	}

	for iter := 0; iter < 16; iter++ {
		for _, l := range lanes {
			if err := l.plan.Execute(l.stream, 0, 2044, true, l.event); err != nil {
				t.Fatalf("BLAS attention concurrent submit iter %d: %v", iter, err)
			}
		}
		var wg sync.WaitGroup
		errs := make([]error, len(lanes))
		for i, l := range lanes {
			wg.Add(1)
			go func(idx int, ev *Event) {
				defer wg.Done()
				errs[idx] = ev.Wait()
			}(i, l.event)
		}
		wg.Wait()
		for i, l := range lanes {
			if errs[i] != nil {
				t.Fatalf("BLAS attention event wait stream %d iter %d: %v", i, iter, errs[i])
			}
			got := make([]byte, len(l.baseline))
			if err := dev.Download(got, l.out); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, l.baseline) {
				t.Fatalf("BLAS attention stream %d iter %d output diverged from baseline", i, iter)
			}
		}
	}
}

func mustAllocUpload(t *testing.T, dev *Device, data []byte) *Buffer {
	t.Helper()
	b, err := dev.Alloc(uint64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	if err := dev.Upload(b, data); err != nil {
		t.Fatal(err)
	}
	return b
}
