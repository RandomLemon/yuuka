//go:build hip && linux

// Package hip binds the yuuka HIP C ABI. It is built only with the hip tag so
// that the default Go build does not require the native shared library.
package hip

/*
#cgo CFLAGS: -I${SRCDIR}/bridge
#include <stdlib.h>
#include "yuuka_hip.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/yuuka-ai/yuuka/backend/hip/route"
)

// Error classification sentinels for C ABI statuses and Go capability
// rejections. Callers use errors.Is to distinguish failure classes.
var (
	// ErrInvalidArgument reports malformed dimensions, offsets, ranges, or ABI arguments.
	ErrInvalidArgument = errors.New("hip: invalid argument")
	// ErrUnsupported reports a capability limit in a plan operation or dtype.
	// It shares the route package sentinel so errors.Is classifies route
	// policy rejections with the same identity.
	ErrUnsupported = route.ErrUnsupported
	// ErrDevice reports a HIP device, launch, stream, event, or graph failure.
	ErrDevice = errors.New("hip: device error")
	// ErrAllocation reports device memory allocation failure.
	ErrAllocation = errors.New("hip: allocation failed")
	// ErrInternal reports an internal bridge error or an unrecognized status code.
	ErrInternal = errors.New("hip: internal error")
)

const (
	statusCodeOK              = uint32(C.YUUKA_OK)
	statusCodeInvalidArgument = uint32(C.YUUKA_ERR_INVALID_ARGUMENT)
	statusCodeUnsupported     = uint32(C.YUUKA_ERR_UNSUPPORTED)
	statusCodeDevice          = uint32(C.YUUKA_ERR_DEVICE)
	statusCodeAllocation      = uint32(C.YUUKA_ERR_ALLOCATION)
	statusCodeInternal        = uint32(C.YUUKA_ERR_INTERNAL)
)

// statusErrorCode maps a numeric yuuka_status to its Go sentinel and keeps
// both the status number and native message for diagnostics. Pure Go so unit
// tests can cover every mapping without cgo or fault injection.
func statusErrorCode(code uint32, what, message string) error {
	var sentinel error
	switch code {
	case statusCodeInvalidArgument:
		sentinel = ErrInvalidArgument
	case statusCodeUnsupported:
		sentinel = ErrUnsupported
	case statusCodeDevice:
		sentinel = ErrDevice
	case statusCodeAllocation:
		sentinel = ErrAllocation
	default: // statusCodeInternal and unknown status values
		sentinel = ErrInternal
	}
	return fmt.Errorf("%w: hip: %s (status %d): %s", sentinel, what, code, message)
}

// DeviceInfo describes the opened HIP device.
type DeviceInfo struct {
	Name             string
	GCNArch          string
	HIPVersion       string
	TotalMemory      uint64
	ComputeUnits     uint32
	ClockMHz         uint32
	PCIDomain        int32
	PCIBus           int32
	PCIDevice        int32
	PackedHCDownBF16 bool
}

// handleGate guards one native handle whose lifetime the Go handle owns.
//
// A device call must not run while the handle lock is held: a stream
// synchronize or an event wait blocks until the GPU finishes the submitted
// work, and holding the lock for that long would stall every other operation
// on the same handle, including the closed-handle checks that must fail fast.
// A caller therefore admits an in-flight call with acquire, releases the lock,
// calls the device, and ends the call with release.
//
// A concurrent Close still cannot free the native handle underneath an
// admitted call: close marks the handle closed, so a call that starts later
// fails exactly as it did before, then waits for the in-flight count to drain
// without holding the lock, and only then destroys the handle. Destroy runs
// once; a second Close waits for the first to finish and then reports nil,
// which keeps the previous idempotent behavior.
//
// Close must not be called from inside an admitted call, because it waits for
// the in-flight count to reach zero.
type handleGate struct {
	// mu guards closed, inflight, and drain. It is never held across a native
	// call or across the drain wait.
	mu       sync.Mutex
	closed   bool
	inflight int
	drain    chan struct{}
	// closeMu serializes Close, so a concurrent second Close observes the first
	// destroy instead of returning while it is still running.
	closeMu sync.Mutex
}

// acquire admits one in-flight native call and reports whether it was
// admitted. A closed handle admits nothing, so the caller must return its
// closed-handle error without touching the native pointer.
func (g *handleGate) acquire() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return false
	}
	g.inflight++
	return true
}

// release ends one admitted call and wakes a Close that is waiting for the
// handle to drain.
func (g *handleGate) release() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.inflight--
	if g.inflight == 0 && g.drain != nil {
		close(g.drain)
		g.drain = nil
	}
}

// close marks the handle closed, waits for every admitted call to end without
// holding mu, and then runs destroy exactly once. It reports nil when the
// handle was already closed.
func (g *handleGate) close(destroy func() error) error {
	g.closeMu.Lock()
	defer g.closeMu.Unlock()
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		return nil
	}
	g.closed = true
	var drain chan struct{}
	if g.inflight > 0 {
		drain = make(chan struct{})
		g.drain = drain
	}
	g.mu.Unlock()
	if drain != nil {
		<-drain
	}
	return destroy()
}

// Device is an opened HIP device.
type Device struct {
	handleGate
	ptr  *C.yuuka_device
	info DeviceInfo
	// closeEpoch counts buffer closes on this device. A plan snapshots it when
	// it validates its bound buffers, so an unchanged epoch proves in constant
	// time that no bound buffer has been closed since.
	closeEpoch atomic.Uint64
}

func (d *Device) isClosed() bool {
	if d == nil {
		return true
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.closed
}

// RequiredABI is the shared-library ABI this package was compiled against.
const RequiredABI = uint32(C.YUUKA_HIP_ABI_VERSION)

func checkABI(got uint32) error {
	if got != RequiredABI {
		return fmt.Errorf("hip: shared library ABI %d, want %d", got, RequiredABI)
	}
	return nil
}

// Open opens a HIP device by index after checking the library ABI version.
func Open(index int) (*Device, error) {
	if err := checkABI(ABIVersion()); err != nil {
		return nil, err
	}
	var ptr *C.yuuka_device
	if err := status(C.yuuka_device_open(C.int32_t(index), &ptr), "device_open"); err != nil {
		return nil, err
	}
	var info C.yuuka_device_info
	if err := status(C.yuuka_device_info_get(ptr, &info), "device_info"); err != nil {
		_ = C.yuuka_device_close(ptr)
		return nil, err
	}
	d := &Device{
		ptr: ptr,
		info: DeviceInfo{
			Name:             C.GoString(&info.name[0]),
			GCNArch:          C.GoString(&info.gcn_arch[0]),
			HIPVersion:       C.GoString(&info.hip_version[0]),
			TotalMemory:      uint64(info.total_memory),
			ComputeUnits:     uint32(info.compute_units),
			ClockMHz:         uint32(info.clock_mhz),
			PCIDomain:        int32(info.pci_domain),
			PCIBus:           int32(info.pci_bus),
			PCIDevice:        int32(info.pci_device),
			PackedHCDownBF16: info.packed_hc_down_bf16 != 0,
		},
	}
	return d, nil
}

// Info returns the cached device properties.
func (d *Device) Info() DeviceInfo { return d.info }

// Close releases the device handle. It is idempotent. Plans, graphs, buffers,
// streams, and events hold their own native references and are unaffected. A
// device call that is already in flight finishes first: Close marks the handle
// closed so later calls fail, waits for the in-flight calls to end without
// holding the handle lock, and only then destroys the handle.
func (d *Device) Close() error {
	if d == nil {
		return nil
	}
	return d.close(func() error {
		return status(C.yuuka_device_close(d.ptr), "device_close")
	})
}

// ABIVersion returns the shared library ABI version.
func ABIVersion() uint32 { return uint32(C.yuuka_abi_version()) }

// Buffer is a device allocation owned by the caller. Closing a buffer marks
// the caller's handle closed; native plans and graphs that already bound the
// buffer retain it so they never touch freed memory, but executing, capturing,
// or replaying against a closed buffer fails explicitly.
type Buffer struct {
	mu     sync.Mutex
	ptr    *C.yuuka_buffer
	bytes  uint64
	device *Device
	closed bool
}

func (b *Buffer) isClosed() bool {
	if b == nil {
		return true
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.closed || b.ptr == nil
}

// Alloc allocates device memory. The allocation runs without the device handle
// lock, so a long allocation no longer stalls stream, event, or plan creation
// on the same device, and a Close that starts while the allocation is in
// flight waits for it to finish. It reports a closed device without
// allocating.
func (d *Device) Alloc(bytes uint64) (*Buffer, error) {
	if d == nil {
		return nil, errors.New("hip: device is closed")
	}
	if !d.acquire() {
		return nil, errors.New("hip: device is closed")
	}
	defer d.release()
	var ptr *C.yuuka_buffer
	if err := status(C.yuuka_buffer_alloc(d.ptr, C.uint64_t(bytes), &ptr), "buffer_alloc"); err != nil {
		return nil, err
	}
	return &Buffer{ptr: ptr, bytes: bytes, device: d}, nil
}

// Bytes returns the allocation size.
func (b *Buffer) Bytes() uint64 { return b.bytes }

// ID returns a process-local identity for the allocation. Diagnostic tooling
// uses it to match a planned operation slot (OpInfo.Bufs) to the buffer it
// reads; the value must not be dereferenced and becomes meaningless once the
// buffer is freed.
func (b *Buffer) ID() uintptr {
	if b == nil || b.ptr == nil {
		return 0
	}
	return uintptr(unsafe.Pointer(b.ptr))
}

// Close releases the caller's buffer handle once and reports any cleanup
// error from the first call. Subsequent calls return nil. It is safe to call
// concurrently with other operations on the same handle.
func (b *Buffer) Close() error {
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	if b.device != nil {
		// Invalidate the constant-time plan fast paths before the buffer becomes
		// observably closed, so a plan that reads the epoch after this point
		// rescans its bound buffers.
		b.device.closeEpoch.Add(1)
	}
	st := C.yuuka_buffer_free(b.ptr)
	b.closed = true
	return status(st, "buffer_free")
}

// Upload copies host bytes into a device buffer synchronously.
func (d *Device) Upload(dst *Buffer, data []byte) error {
	if err := d.validate(dst, uint64(len(data))); err != nil {
		return err
	}
	if len(data) == 0 {
		return errors.New("hip: upload is empty")
	}
	status := C.yuuka_memcpy_h2d(dst.ptr, unsafe.Pointer(&data[0]), C.uint64_t(len(data)))
	runtime.KeepAlive(data)
	return statusError(status, "memcpy_h2d")
}

// Download copies device bytes into host memory synchronously.
func (d *Device) Download(dst []byte, src *Buffer) error {
	if err := d.validate(src, uint64(len(dst))); err != nil {
		return err
	}
	if len(dst) == 0 {
		return errors.New("hip: download is empty")
	}
	status := C.yuuka_memcpy_d2h(unsafe.Pointer(&dst[0]), src.ptr, C.uint64_t(len(dst)))
	runtime.KeepAlive(dst)
	return statusError(status, "memcpy_d2h")
}

// Memset fills a device buffer on a stream. The stream handle is admitted for
// the submission, so a Close that starts while it is in flight waits for it
// instead of destroying the stream underneath it.
func (d *Device) Memset(stream *Stream, dst *Buffer, value int, bytes uint64) error {
	if d.isClosed() {
		return errors.New("hip: device is closed")
	}
	if stream == nil {
		return errors.New("hip: stream is closed")
	}
	if !stream.acquire() {
		return errors.New("hip: stream is closed")
	}
	defer stream.release()
	if stream.device != d {
		return fmt.Errorf("%w: hip: stream belongs to a different device", ErrInvalidArgument)
	}
	if err := d.validate(dst, bytes); err != nil {
		return err
	}
	return status(C.yuuka_memset(stream.ptr, dst.ptr, C.int(value), C.uint64_t(bytes)), "memset")
}

// CopyBuffer submits an asynchronous device-to-device copy. The stream and
// event handles are admitted for the submission, so a Close that starts while
// it is in flight waits for it instead of destroying them underneath it.
func (d *Device) CopyBuffer(stream *Stream, dst *Buffer, dstOff uint64, src *Buffer, srcOff uint64, bytes uint64, event *Event) error {
	if d.isClosed() {
		return errors.New("hip: device is closed")
	}
	if stream == nil {
		return errors.New("hip: stream is closed")
	}
	if !stream.acquire() {
		return errors.New("hip: stream is closed")
	}
	defer stream.release()
	if stream.device != d {
		return fmt.Errorf("%w: hip: stream belongs to a different device", ErrInvalidArgument)
	}
	if err := d.validate(dst, dstOff+bytes); err != nil {
		return err
	}
	if err := d.validate(src, srcOff+bytes); err != nil {
		return err
	}
	var ev *C.yuuka_event
	if event != nil {
		if !event.acquire() {
			return fmt.Errorf("%w: hip: event is closed", ErrInvalidArgument)
		}
		defer event.release()
		if event.device != d {
			return fmt.Errorf("%w: hip: event belongs to a different device", ErrInvalidArgument)
		}
		ev = event.ptr
	}
	return status(C.yuuka_buffer_copy(stream.ptr, dst.ptr, C.uint64_t(dstOff),
		src.ptr, C.uint64_t(srcOff), C.uint64_t(bytes), ev), "buffer_copy")
}

// SetDynamic writes the token and position consumed by a captured graph on
// stream using a scalar device kernel. Later replays on the same stream
// observe the values; replay on another stream requires caller sync.
func (d *Device) SetDynamic(stream *Stream, dynamic *Buffer, token int32, position uint32) error {
	if d.isClosed() {
		return errors.New("hip: device is closed")
	}
	if stream == nil {
		return errors.New("hip: stream is closed")
	}
	if !stream.acquire() {
		return errors.New("hip: stream is closed")
	}
	defer stream.release()
	if dynamic == nil || dynamic.isClosed() {
		return errors.New("hip: dynamic buffer is closed")
	}
	if stream.device != d || dynamic.device != d {
		return fmt.Errorf("%w: hip: stream or dynamic buffer belongs to a different device", ErrInvalidArgument)
	}
	if dynamic.bytes < 8 {
		return errors.New("hip: dynamic buffer must hold two int32 values")
	}
	return status(C.yuuka_dynamic_set(stream.ptr, dynamic.ptr,
		C.int32_t(token), C.uint32_t(position)), "dynamic_set")
}

// DownloadFloats copies device bytes into a float32 slice.
func (d *Device) DownloadFloats(dst []float32, src *Buffer) error {
	if len(dst) == 0 {
		return errors.New("hip: download is empty")
	}
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4)
	return d.Download(bytes, src)
}

// DownloadFloatsAt copies len(dst) float32 values starting at a byte offset.
func (d *Device) DownloadFloatsAt(dst []float32, src *Buffer, offset uint64) error {
	if len(dst) == 0 {
		return errors.New("hip: download is empty")
	}
	if src == nil || src.isClosed() {
		return errors.New("hip: download source is closed")
	}
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4)
	return status(C.yuuka_memcpy_d2h_at(unsafe.Pointer(&bytes[0]), src.ptr,
		C.uint64_t(offset), C.uint64_t(len(bytes))), "memcpy_d2h_at")
}

// DownloadInt32At copies len(dst) int32 values starting at a byte offset.
func (d *Device) DownloadInt32At(dst []int32, src *Buffer, offset uint64) error {
	if len(dst) == 0 {
		return errors.New("hip: download is empty")
	}
	if src == nil || src.isClosed() {
		return errors.New("hip: download source is closed")
	}
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4)
	return status(C.yuuka_memcpy_d2h_at(unsafe.Pointer(&bytes[0]), src.ptr,
		C.uint64_t(offset), C.uint64_t(len(bytes))), "memcpy_d2h_at")
}

// UploadInt32 copies an int32 slice into a device buffer.
func (d *Device) UploadInt32(dst *Buffer, src []int32) error {
	if len(src) == 0 {
		return errors.New("hip: upload is empty")
	}
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), len(src)*4)
	return d.Upload(dst, bytes)
}

// UploadFloats copies a float32 slice into a device buffer.
func (d *Device) UploadFloats(dst *Buffer, src []float32) error {
	if len(src) == 0 {
		return errors.New("hip: upload is empty")
	}
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), len(src)*4)
	return d.Upload(dst, bytes)
}

func (d *Device) validate(buf *Buffer, bytes uint64) error {
	if d.isClosed() {
		return errors.New("hip: device is closed")
	}
	if buf == nil || buf.isClosed() {
		return errors.New("hip: buffer is closed")
	}
	if buf.device != d {
		return errors.New("hip: buffer belongs to a different device")
	}
	if bytes > buf.bytes {
		return fmt.Errorf("hip: transfer of %d bytes exceeds buffer of %d", bytes, buf.bytes)
	}
	return nil
}

// Stream is an explicit HIP stream owned by one Device.
type Stream struct {
	handleGate
	ptr    *C.yuuka_stream
	device *Device
}

func (s *Stream) isClosed() bool {
	if s == nil {
		return true
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

func (d *Device) NewStream() (*Stream, error) {
	if d == nil {
		return nil, errors.New("hip: device is closed")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, errors.New("hip: device is closed")
	}
	var ptr *C.yuuka_stream
	if err := status(C.yuuka_stream_create(d.ptr, &ptr), "stream_create"); err != nil {
		return nil, err
	}
	return &Stream{ptr: ptr, device: d}, nil
}

// Synchronize blocks until the work submitted on the stream has finished. It
// waits on the device without holding the stream handle lock, so other
// operations on the same stream, including Close, are not blocked by the wait;
// a Close that starts while the wait is in flight waits for it to end. It
// reports a closed stream without synchronizing.
func (s *Stream) Synchronize() error {
	if s == nil {
		return errors.New("hip: stream is closed")
	}
	if !s.acquire() {
		return errors.New("hip: stream is closed")
	}
	defer s.release()
	return status(C.yuuka_stream_synchronize(s.ptr), "stream_synchronize")
}

// Close destroys the stream after every in-flight stream call has ended. It is
// idempotent: a second call waits for the first to finish and then reports nil.
func (s *Stream) Close() error {
	if s == nil {
		return nil
	}
	return s.close(func() error {
		return status(C.yuuka_stream_destroy(s.ptr), "stream_destroy")
	})
}

// Event signals completion of submitted work and belongs to one Device.
type Event struct {
	handleGate
	ptr    *C.yuuka_event
	device *Device
}

func (e *Event) isClosed() bool {
	if e == nil {
		return true
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.closed
}

func (d *Device) NewEvent() (*Event, error) {
	if d == nil {
		return nil, errors.New("hip: device is closed")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, errors.New("hip: device is closed")
	}
	var ptr *C.yuuka_event
	if err := status(C.yuuka_event_create(d.ptr, &ptr), "event_create"); err != nil {
		return nil, err
	}
	return &Event{ptr: ptr, device: d}, nil
}

// Wait blocks until the event has completed. It waits on the device without
// holding the event handle lock, so other operations on the same event,
// including Close, are not blocked by the wait; a Close that starts while the
// wait is in flight waits for it to end. It reports a closed event without
// waiting.
func (e *Event) Wait() error {
	if e == nil {
		return errors.New("hip: event is closed")
	}
	if !e.acquire() {
		return errors.New("hip: event is closed")
	}
	defer e.release()
	return status(C.yuuka_event_wait(e.ptr), "event_wait")
}

// Close destroys the event after every in-flight event call has ended. It is
// idempotent: a second call waits for the first to finish and then reports nil.
func (e *Event) Close() error {
	if e == nil {
		return nil
	}
	return e.close(func() error {
		return status(C.yuuka_event_destroy(e.ptr), "event_destroy")
	})
}

func status(st C.yuuka_status, what string) error {
	return statusError(st, what)
}

func statusError(st C.yuuka_status, what string) error {
	if uint32(st) == statusCodeOK {
		return nil
	}
	return statusErrorCode(uint32(st), what, C.GoString(C.yuuka_last_error()))
}

const (
	// GateSiLU selects the legacy SiLU output activation.
	GateSiLU uint32 = C.YUUKA_GATE_SILU
	// GateSigmoid selects sigmoid output activation.
	GateSigmoid uint32 = C.YUUKA_GATE_SIGMOID
)

// Epilogues of AddGemvPairAt.
const (
	// PairWriteBoth writes both projection rows.
	PairWriteBoth = 0
	// PairSwiglu writes silu(A*x) * (B*x) into the first output and requires equal
	// output widths.
	PairSwiglu = 1
)

const (
	// MoEFlagCompactAct indexes intermediate Q8 and split gate/up activations
	// by compact assignment index instead of (row*used + slot).
	MoEFlagCompactAct uint32 = C.YUUKA_OP_FLAG_MOE_COMPACT_ACT
	// MoEFlagOutBF16 stores MoE down output and reduce input in BF16.
	MoEFlagOutBF16 uint32 = C.YUUKA_OP_FLAG_MOE_OUT_BF16
	// MoEF16FlagReference runs the LDS weight-block F16 expert kernels instead
	// of the register-resident route. It is the bit-exactness oracle of the
	// native tile-invariance test and the A/B arm of the Phase 7 measurement;
	// no production session sets it.
	MoEF16FlagReference uint32 = C.YUUKA_OP_FLAG_MOE_F16_REFERENCE
	// MoEF16FlagOutF16 stores the F16 expert down output as F16 instead of FP32.
	// The rows are the round-to-nearest image of the FP32 rows.
	MoEF16FlagOutF16 uint32 = C.YUUKA_OP_FLAG_MOE_OUT_F16
	// MoEFlagF16Tiles makes MOE_ROUTE write 16-row-padded buckets and F16
	// work-tile descriptors, and makes the F16 expert ops consume them. The
	// unpadded form remains the bit-exactness oracle and the A/B arm.
	MoEFlagF16Tiles uint32 = C.YUUKA_OP_FLAG_MOE_F16_TILES
	// MoEF16FlagWide runs the 512-thread wide-output F16 expert tile on the
	// tiled route (128 gate plus 128 up channels or 256 down channels per
	// workgroup). It is bit-identical to the narrow tiled route.
	MoEF16FlagWide uint32 = C.YUUKA_OP_FLAG_MOE_F16_WIDE
	// MoEFlagLegacyScatter restores the one-thread-per-expert ordered scatter
	// on MOE_ROUTE for A/B measurement.
	MoEFlagLegacyScatter uint32 = C.YUUKA_OP_FLAG_MOE_LEGACY_SCATTER
	// GemmFlagRouterLegacy keeps the legacy 64x64 FP32 router tile for
	// F32 2048->256 GEMMs instead of the wide 104x256 tile from 256 rows.
	// A/B measurement only; both tiles are bit-identical.
	GemmFlagRouterLegacy uint32 = C.YUUKA_OP_FLAG_F32_ROUTER_LEGACY
	// GemmFlagAttnNormRope fuses head RMSNorm and RoPE into the wide F16
	// projection epilogue. It is used through AddGemmF16ActAttnAt, which also
	// supplies the extra norm-weight buffer and layout fields.
	GemmFlagAttnNormRope uint32 = C.YUUKA_OP_FLAG_ATTN_NORM_ROPE
	// GemmFlagAttnKVStore fuses the paged KV store into the wide F16
	// projection epilogue; combined with GemmFlagAttnNormRope it is the key
	// projection and alone it is the value projection.
	GemmFlagAttnKVStore uint32 = C.YUUKA_OP_FLAG_ATTN_KV_STORE
	// GemmFlagMMQTiledAct makes a Q8_0 MMQ GEMM read its activation operand
	// as the tiled Q8 layout produced by GEMM_SWIGLU_Q8_TILED or the tiled
	// quantizers. The default consumer is the W8A8 blocked kernel.
	GemmFlagMMQTiledAct uint32 = C.YUUKA_OP_FLAG_MMQ_TILED_ACT
	// GemmFlagMMQTiledLegacy keeps the direct Q8_0 tile for tiled activations
	// for A/B measurement instead of the W8A8 blocked kernel.
	GemmFlagMMQTiledLegacy uint32 = C.YUUKA_OP_FLAG_MMQ_TILED_LEGACY
	// GemmFlagMMQSiluF16 writes round-to-nearest F16 silu(v*f[0]) output from
	// a tiled Q8_0 MMQ GEMM instead of FP32.
	GemmFlagMMQSiluF16 uint32 = C.YUUKA_OP_FLAG_MMQ_SILU_F16
	// GemmSwigluFlagOutF16 makes GEMM_SWIGLU write its SwiGLU result as F16.
	GemmSwigluFlagOutF16 uint32 = C.YUUKA_OP_FLAG_SWIGLU_OUT_F16
	// SiluMulFlagOutF16 makes SILU_MUL write its output as F16.
	SiluMulFlagOutF16 uint32 = C.YUUKA_OP_FLAG_SILU_OUT_F16
	// QuantFlagQ8TiledOut makes the Q8 quantizers and HC norm/quant producers
	// write the tiled Q8 activation layout instead of row-major Q8_1.
	QuantFlagQ8TiledOut uint32 = C.YUUKA_OP_FLAG_Q8_TILED_OUT
	// HCFlagInputF16 makes HC_UP_READ_MIX_Q8 read its low-rank input as F16.
	HCFlagInputF16 uint32 = C.YUUKA_OP_FLAG_HC_INPUT_F16
	// PrefillFlagAttentionTiled selects the tiled paged prefill attention route.
	// The planner sets it when the FP16 MMA kernel does not cover the geometry
	// or a caller forces the tiled route; the native validator then requires no
	// WMMA geometry.
	PrefillFlagAttentionTiled uint32 = C.YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED
)
