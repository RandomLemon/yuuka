//go:build hip && linux

// Package hip binds the yuuka HIP C ABI. It is built only with the hip tag so
// that the default Go build does not require the native shared library.
package hip

/*
#cgo CFLAGS: -I${SRCDIR}/bridge
#cgo LDFLAGS: -L${SRCDIR}/../../build -lyuuka_hip -Wl,-rpath,${SRCDIR}/../../build
#include <stdlib.h>
#include "yuuka_hip.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/yuuka-ai/yuuka/tensor"
)

// Error classification sentinels for C ABI statuses and Go capability
// rejections. Callers use errors.Is to distinguish failure classes.
var (
	// ErrInvalidArgument reports malformed dimensions, offsets, ranges, or ABI arguments.
	ErrInvalidArgument = errors.New("hip: invalid argument")
	// ErrUnsupported reports a capability limit in a plan operation or dtype.
	ErrUnsupported = errors.New("hip: unsupported")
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

// Device is an opened HIP device.
type Device struct {
	mu     sync.Mutex
	ptr    *C.yuuka_device
	info   DeviceInfo
	closed bool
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
// streams, and events hold their own native references and are unaffected.
func (d *Device) Close() error {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil
	}
	st := C.yuuka_device_close(d.ptr)
	d.closed = true
	return status(st, "device_close")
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

// Alloc allocates device memory.
func (d *Device) Alloc(bytes uint64) (*Buffer, error) {
	if d == nil {
		return nil, errors.New("hip: device is closed")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, errors.New("hip: device is closed")
	}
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

// Memset fills a device buffer on a stream.
func (d *Device) Memset(stream *Stream, dst *Buffer, value int, bytes uint64) error {
	if d.isClosed() {
		return errors.New("hip: device is closed")
	}
	if stream == nil || stream.isClosed() {
		return errors.New("hip: stream is closed")
	}
	if err := d.validate(dst, bytes); err != nil {
		return err
	}
	return status(C.yuuka_memset(stream.ptr, dst.ptr, C.int(value), C.uint64_t(bytes)), "memset")
}

// CopyBuffer submits an asynchronous device-to-device copy.
func (d *Device) CopyBuffer(stream *Stream, dst *Buffer, dstOff uint64, src *Buffer, srcOff uint64, bytes uint64, event *Event) error {
	if d.isClosed() {
		return errors.New("hip: device is closed")
	}
	if stream == nil || stream.isClosed() {
		return errors.New("hip: stream is closed")
	}
	if err := d.validate(dst, dstOff+bytes); err != nil {
		return err
	}
	if err := d.validate(src, srcOff+bytes); err != nil {
		return err
	}
	var ev *C.yuuka_event
	if event != nil {
		if event.isClosed() {
			return errors.New("hip: event is closed")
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
	if stream == nil || stream.isClosed() {
		return errors.New("hip: stream is closed")
	}
	if dynamic == nil || dynamic.isClosed() {
		return errors.New("hip: dynamic buffer is closed")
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

// Stream is an explicit HIP stream.
type Stream struct {
	mu     sync.Mutex
	ptr    *C.yuuka_stream
	closed bool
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
	return &Stream{ptr: ptr}, nil
}

func (s *Stream) Synchronize() error {
	if s == nil {
		return errors.New("hip: stream is closed")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return errors.New("hip: stream is closed")
	}
	return status(C.yuuka_stream_synchronize(s.ptr), "stream_synchronize")
}

func (s *Stream) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	st := C.yuuka_stream_destroy(s.ptr)
	s.closed = true
	return status(st, "stream_destroy")
}

// Event signals completion of submitted work.
type Event struct {
	mu     sync.Mutex
	ptr    *C.yuuka_event
	closed bool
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
	return &Event{ptr: ptr}, nil
}

func (e *Event) Wait() error {
	if e == nil {
		return errors.New("hip: event is closed")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return errors.New("hip: event is closed")
	}
	return status(C.yuuka_event_wait(e.ptr), "event_wait")
}

func (e *Event) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	st := C.yuuka_event_destroy(e.ptr)
	e.closed = true
	return status(st, "event_destroy")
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

// PrefillPairVariant selects the paired narrow projection kernel form. The
// default runs the 16-channel-per-matrix paired kernel; PrefillPairWide runs
// the 64-output kernel that computes 32 channels of both matrices per wave,
// shares one activation operand across all four WMMA accumulators, and packs
// decoded generic weight spans directly into the operand layout. Both forms
// preserve the same K16 accumulation order and are bit-identical.
type PrefillPairVariant uint32

const (
	// PrefillPairDefault selects the 16-channel-per-matrix paired kernel.
	PrefillPairDefault PrefillPairVariant = 0
	// PrefillPairWide selects the wide 64-output paired kernel.
	PrefillPairWide PrefillPairVariant = PrefillPairVariant(RoutePrefillPairWide)
)

// AddPrefillQ8Pair appends two equal-shaped Q8_0 projections over a shared
// FP32 tile on gfx1151. WMMA rounds both operands to FP16 and accumulates
// in FP32. Both row-major FP32 outputs have rows*nOut values.
func (p *Plan) AddPrefillQ8Pair(a, b, x, outA, outB *Buffer, nIn, nOut, rows int64) error {
	return p.AddPrefillNarrowPairAt(a, 0, b, 0, x, 0, outA, 0, outB, 0, nIn, nOut, rows, tensor.Q8_0)
}

// AddPrefillNarrowPairAt appends two equal-shaped narrow projections over one
// shared FP32 activation tile. Supported weight dtypes are Q8_0, BF16, F16,
// F32, Q4_K, Q5_K, Q6_K, and IQ4_XS on gfx1151; both buffers must use the same
// dtype and shape.
func (p *Plan) AddPrefillNarrowPairAt(a *Buffer, aOff uint64, b *Buffer, bOff uint64,
	x *Buffer, xOff uint64, outA *Buffer, outAOff uint64, outB *Buffer, outBOff uint64,
	nIn, nOut, rows int64, dtype tensor.DType) error {
	return p.AddPrefillNarrowPairVariantAt(a, aOff, b, bOff, x, xOff, outA, outAOff,
		outB, outBOff, nIn, nOut, rows, dtype, PrefillPairDefault)
}

// AddPrefillNarrowPairVariantAt is AddPrefillNarrowPairAt with an explicit
// kernel variant. PrefillPairWide computes 32 channels of both matrices per
// wave and requires nOut divisible by 32; it decodes weight spans directly
// into the WMMA operand layout. Both variants preserve the same K16
// accumulation order and F16 rounding.
func (p *Plan) AddPrefillNarrowPairVariantAt(a *Buffer, aOff uint64, b *Buffer, bOff uint64,
	x *Buffer, xOff uint64, outA *Buffer, outAOff uint64, outB *Buffer, outBOff uint64,
	nIn, nOut, rows int64, dtype tensor.DType, variant PrefillPairVariant) error {
	if nIn <= 0 || nOut <= 0 || rows <= 0 {
		return fmt.Errorf("%w: hip: prefill narrow pair dimensions must be positive", ErrInvalidArgument)
	}
	switch variant {
	case PrefillPairDefault, PrefillPairWide:
	default:
		return fmt.Errorf("%w: hip: unknown prefill narrow pair variant %d", ErrInvalidArgument, variant)
	}
	// Dtype capability and K/N alignment validation belong to C++ yuuka_plan_add;
	// Go keeps only shape and handle prechecks so tables cannot drift.
	if err := p.check(a, b, x, outA, outB); err != nil {
		return err
	}
	op := C.yuuka_op{code: C.YUUKA_OP_PREFILL_Q8_0_PAIR}
	op.route = C.uint32_t(variant)
	op.buf[0], op.buf[1], op.buf[2], op.buf[3], op.buf[4] = a.ptr, b.ptr, x.ptr, outA.ptr, outB.ptr
	op.off[0], op.off[1], op.off[2] = C.uint64_t(aOff), C.uint64_t(bOff), C.uint64_t(xOff)
	op.off[3], op.off[4] = C.uint64_t(outAOff), C.uint64_t(outBOff)
	op.n[0], op.n[1], op.n[2] = C.uint64_t(nIn), C.uint64_t(nOut), C.uint64_t(rows)
	op.u[0], op.u[1] = C.uint32_t(dtype), C.uint32_t(dtype)
	return p.add(op)
}

// AddPackedHCDownBF16 appends the gfx1151 10240-by-320 projection using the
// prepacked weight operand layout, BF16 activations, and FP32 output and scratch.
func (p *Plan) AddPackedHCDownBF16(w, x16, scratch, out *Buffer, batch int64) error {
	return p.addGemmBlasTypedAt(w, 0, x16, scratch, out, 0, 10240, 320, batch,
		tensor.BF16, C.YUUKA_GEMM_PATH_BF16_HC_PACKED, C.YUUKA_OP_FLAG_BF16_SCRATCH)
}

// AddPackedHCDownBF16FromNorm appends the 512-row packed HC down projection.
// The plan marks the preceding HC norm to write a packed activation into x16.
// Only this GEMM may consume that activation before x16 is overwritten.
func (p *Plan) AddPackedHCDownBF16FromNorm(w, x16, scratch, out *Buffer) error {
	return p.addGemmBlasTypedAt(w, 0, x16, scratch, out, 0, 10240, 320, 512,
		tensor.BF16, C.YUUKA_GEMM_PATH_BF16_HC_PACKED, C.YUUKA_OP_FLAG_BF16_SCRATCH|C.YUUKA_OP_FLAG_HC_PACKED_INPUT)
}

func (p *Plan) addGemmBlasTypedAt(w *Buffer, wOff uint64, x16, out16, out *Buffer, outOff uint64, nIn, nOut, batch int64,
	dtype tensor.DType, route GemmPath, flags C.uint32_t) error {
	if nIn <= 0 || nOut <= 0 || batch <= 0 {
		return errors.New("hip: GEMM dimensions must be positive")
	}
	// Dtype validation (F16/BF16 only) is authoritative in C++ yuuka_plan_add.
	if err := p.check(w, x16, out16, out); err != nil {
		return err
	}
	want, err := dtype.RowBytes(nIn)
	if err != nil {
		return fmt.Errorf("hip: rocBLAS GEMM shape: %w", err)
	}
	if wOff > w.bytes || int64(want)*nOut > int64(w.bytes-wOff) {
		return fmt.Errorf("hip: rocBLAS GEMM weight buffer holds %d bytes, want %d",
			w.bytes-wOff, int64(want)*nOut)
	}
	if batch*nIn*2 > int64(x16.bytes) {
		return fmt.Errorf("hip: rocBLAS GEMM activation buffer holds %d bytes, want %d",
			x16.bytes, batch*nIn*2)
	}
	if nOut*batch*2 > int64(out16.bytes) {
		return fmt.Errorf("hip: rocBLAS GEMM scratch buffer holds %d bytes, want %d",
			out16.bytes, nOut*batch*2)
	}
	op := C.yuuka_op{code: C.YUUKA_OP_GEMM}
	op.off[0] = C.uint64_t(wOff)
	op.off[2] = C.uint64_t(outOff)
	op.buf[0] = w.ptr
	op.buf[1] = x16.ptr
	op.buf[2] = out.ptr
	op.buf[3] = out16.ptr
	op.n[0] = C.uint64_t(nIn)
	op.n[1] = C.uint64_t(nOut)
	op.n[2] = C.uint64_t(batch)
	op.flags = flags
	if flags&C.YUUKA_OP_FLAG_BF16_SCRATCH != 0 {
		op.n[3] = C.uint64_t(out16.bytes)
	}
	op.u[0] = C.uint32_t(dtype)
	op.u[1] = C.uint32_t(route)
	return p.add(op)
}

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
)
