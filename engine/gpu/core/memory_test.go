//go:build hip && linux

package core

import (
	"bytes"
	"strings"
	"testing"
)

// TestReserveBytesAndCheckFootprint pins the admission policy both
// architectures share: the reserve is two gibibytes or a tenth of the
// available memory, and a footprint must fit both the device total and the
// available memory minus the reserve.
func TestReserveBytesAndCheckFootprint(t *testing.T) {
	if got := ReserveBytes(100); got != 10 {
		t.Fatalf("ReserveBytes(100) = %d, want 10", got)
	}
	if got := ReserveBytes(100 << 30); got != 2<<30 {
		t.Fatalf("ReserveBytes(100 GiB) = %d, want 2 GiB", got)
	}

	for _, tc := range []struct {
		name                       string
		total, available, devTotal uint64
		wantFits                   bool
	}{
		{"fits both", 95, 200, 200, true},
		{"exceeds the device total", 95, 200, 94, false},
		{"exceeds the available budget", 95, 100, 200, false},
		{"exactly the device total", 95, 200, 95, true},
		{"exactly the budget", 90, 100, 200, true},
		{"one byte over the budget", 91, 100, 200, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := CheckFootprint(tc.total, tc.available, tc.devTotal)
			if got.Fits != tc.wantFits {
				t.Fatalf("CheckFootprint(%d, %d, %d).Fits = %v, want %v",
					tc.total, tc.available, tc.devTotal, got.Fits, tc.wantFits)
			}
			if got.Total != tc.total || got.Available != tc.available ||
				got.DeviceTotal != tc.devTotal || got.Reserve != ReserveBytes(tc.available) {
				t.Fatalf("CheckFootprint reported %+v, want the inputs and the reserve", got)
			}
		})
	}
}

// TestHostMemAvailable pins that the reader reports a positive figure from the
// kernel.
func TestHostMemAvailable(t *testing.T) {
	available, err := HostMemAvailable()
	if err != nil {
		t.Fatal(err)
	}
	if available == 0 {
		t.Fatal("HostMemAvailable reported no available memory")
	}
}

// TestUploaderBoundsTheTransfer pins the bounded upload: a payload that fits
// the host chunk is uploaded directly, a larger one goes through the staging
// buffer in chunks and lands byte-identical, and a payload larger than the
// chunk without a staging buffer is refused instead of transferred unbounded.
func TestUploaderBoundsTheTransfer(t *testing.T) {
	dev := openWorkspaceDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Close() }()

	const chunk = 4096
	payload := make([]byte, 3*chunk+17)
	for i := range payload {
		payload[i] = byte(i * 7)
	}

	// No staging buffer when the largest payload fits the chunk.
	small, err := NewUploader(dev, stream, chunk, chunk)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = small.Close() }()
	if small.Stage() != nil || len(small.Host()) != chunk {
		t.Fatalf("small uploader: stage=%v host=%d, want no stage and a %d-byte chunk",
			small.Stage(), len(small.Host()), chunk)
	}
	dst, err := dev.Alloc(uint64(len(payload)))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dst.Close() }()
	if err := small.Upload(dst, payload[:chunk+1]); err == nil ||
		!strings.Contains(err.Error(), "staging buffer") {
		t.Fatalf("oversized upload without staging: err = %v, want a staging refusal", err)
	}

	// A staging buffer when the largest payload exceeds the chunk.
	uploader, err := NewUploader(dev, stream, chunk, len(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = uploader.Close() }()
	if uploader.Stage() == nil || len(uploader.Host()) != chunk {
		t.Fatalf("chunked uploader: stage=%v host=%d, want a stage and a %d-byte chunk",
			uploader.Stage(), len(uploader.Host()), chunk)
	}
	if err := uploader.Upload(dst, payload); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, len(payload))
	if err := dev.Download(got, dst); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, payload) {
		t.Fatal("chunked upload did not land byte-identical")
	}

	// A payload that fits the chunk takes the direct path and also lands
	// byte-identical, overwriting the previous contents.
	direct := payload[chunk : 2*chunk]
	if err := uploader.Upload(dst, direct); err != nil {
		t.Fatal(err)
	}
	if err := dev.Download(got[:len(direct)], dst); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got[:len(direct)], direct) {
		t.Fatal("direct upload did not land byte-identical")
	}

	// The reusable host chunk is caller-visible, so a caller that transforms a
	// tensor during upload can reuse it.
	if len(uploader.Host()) != chunk {
		t.Fatalf("host chunk = %d bytes, want %d", len(uploader.Host()), chunk)
	}
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if uploader.Stage() != nil {
		t.Fatal("Close left a staging buffer")
	}
	if err := uploader.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}

	// A missing device or stream, and a non-positive chunk, are refused.
	if _, err := NewUploader(nil, stream, chunk, chunk); err == nil {
		t.Fatal("NewUploader accepted a nil device")
	}
	if _, err := NewUploader(dev, nil, chunk, chunk); err == nil {
		t.Fatal("NewUploader accepted a nil stream")
	}
	if _, err := NewUploader(dev, stream, 0, chunk); err == nil {
		t.Fatal("NewUploader accepted a zero chunk")
	}
}
