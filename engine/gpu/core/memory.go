//go:build hip && linux

package core

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// HostMemAvailable returns the host memory the kernel reports as available.
// The device pools of this project live in unified memory, so the host figure
// is the budget a resident footprint has to fit in.
func HostMemAvailable() (uint64, error) {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, fmt.Errorf("gpu: read UMA memory availability: %w", err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		value, ok := strings.CutPrefix(line, "MemAvailable:")
		if !ok {
			continue
		}
		var kib uint64
		if _, err := fmt.Sscanf(value, "%d kB", &kib); err != nil || kib > math.MaxUint64/1024 {
			break
		}
		return kib * 1024, nil
	}
	return 0, fmt.Errorf("gpu: invalid MemAvailable in /proc/meminfo")
}

// ReserveBytes returns the host memory the admission policy keeps free: two
// gibibytes, or a tenth of the available memory on a smaller host.
func ReserveBytes(available uint64) uint64 {
	return min(uint64(2<<30), available/10)
}

// Footprint is the outcome of one admission check.
type Footprint struct {
	// Total is the resident footprint the caller asked to admit.
	Total uint64
	// Available is the host memory the check ran against.
	Available uint64
	// Reserve is the memory the policy keeps free.
	Reserve uint64
	// DeviceTotal is the device memory the check ran against.
	DeviceTotal uint64
	// Fits reports whether the footprint may be admitted.
	Fits bool
}

// CheckFootprint applies the admission policy: a resident footprint must fit in
// the device total and in the available host memory minus the reserve. The
// caller formats its own rejection, because only it knows the breakdown.
func CheckFootprint(total, available, deviceTotal uint64) Footprint {
	reserve := ReserveBytes(available)
	return Footprint{
		Total:       total,
		Available:   available,
		Reserve:     reserve,
		DeviceTotal: deviceTotal,
		Fits:        total <= deviceTotal && total <= available-reserve,
	}
}

// Uploader copies packed bytes to the device through a bounded reusable host
// chunk, so a large file-backed tensor is never one unbounded host copy or one
// unbounded pinned transfer. A payload that fits the host chunk is uploaded
// directly; a larger one goes through a device staging buffer in chunks.
//
// The host chunk and the staging buffer stay available to the caller through
// Host and Stage, so a caller that transforms a tensor during upload (a
// re-encode or a repack) can reuse both.
type Uploader struct {
	dev    *hip.Device
	stream *hip.Stream
	host   []byte
	stage  *hip.Buffer
}

// NewUploader returns an uploader whose host chunk holds min(largest,
// chunkBytes) bytes, and that owns a device staging buffer of chunkBytes only
// when largest exceeds chunkBytes. A largest of zero or less sizes the host
// chunk to chunkBytes.
func NewUploader(dev *hip.Device, stream *hip.Stream, chunkBytes, largest int) (*Uploader, error) {
	if dev == nil || stream == nil {
		return nil, errors.New("gpu: upload needs a device and a stream")
	}
	if chunkBytes <= 0 {
		return nil, fmt.Errorf("gpu: upload chunk %d must be positive", chunkBytes)
	}
	hostLen := min(largest, chunkBytes)
	if hostLen <= 0 {
		hostLen = chunkBytes
	}
	u := &Uploader{dev: dev, stream: stream, host: make([]byte, hostLen)}
	if largest > chunkBytes {
		stage, err := dev.Alloc(uint64(chunkBytes))
		if err != nil {
			return nil, fmt.Errorf("gpu: allocate upload staging: %w", err)
		}
		u.stage = stage
	}
	return u, nil
}

// Host returns the reusable host chunk.
func (u *Uploader) Host() []byte { return u.host }

// Stage returns the device staging buffer, or nil when every upload fits the
// host chunk.
func (u *Uploader) Stage() *hip.Buffer { return u.stage }

// Upload copies packed into dst. It reports the byte offset of a failed chunk
// stage, copy, or completion.
func (u *Uploader) Upload(dst *hip.Buffer, packed []byte) error {
	if len(packed) <= len(u.host) {
		chunk := u.host[:len(packed)]
		copy(chunk, packed)
		return u.dev.Upload(dst, chunk)
	}
	if u.stage == nil {
		return fmt.Errorf("gpu: upload of %d bytes needs a staging buffer", len(packed))
	}
	for off := 0; off < len(packed); {
		n := min(len(u.host), len(packed)-off)
		chunk := u.host[:n]
		copy(chunk, packed[off:off+n])
		if err := u.dev.Upload(u.stage, chunk); err != nil {
			return fmt.Errorf("stage at byte %d: %w", off, err)
		}
		if err := u.dev.CopyBuffer(u.stream, dst, uint64(off), u.stage, 0, uint64(n), nil); err != nil {
			return fmt.Errorf("copy at byte %d: %w", off, errors.Join(err, u.stream.Synchronize()))
		}
		if err := u.stream.Synchronize(); err != nil {
			return fmt.Errorf("complete copy at byte %d: %w", off, err)
		}
		off += n
	}
	return nil
}

// Close releases the staging buffer. It is idempotent.
func (u *Uploader) Close() error {
	if u.stage == nil {
		return nil
	}
	err := u.stage.Close()
	u.stage = nil
	return err
}
