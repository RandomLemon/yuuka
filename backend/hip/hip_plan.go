//go:build hip && linux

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
	"runtime"
	"unsafe"
)

// Plan batches generic device operations into one submission. It keeps a
// Go-side shadow of the operations it added so diagnostics can name them.
type Plan struct {
	ptr    *C.yuuka_plan
	device *Device
	tail   bool
	ops    []OpInfo
}

func (d *Device) NewPlan() (*Plan, error) {
	if d == nil || d.closed {
		return nil, errors.New("hip: device is closed")
	}
	var ptr *C.yuuka_plan
	if err := status(C.yuuka_plan_create(d.ptr, &ptr), "plan_create"); err != nil {
		return nil, err
	}
	return &Plan{ptr: ptr, device: d}, nil
}

// MarkTail marks subsequent operations as output-tail operations. Execute with
// runTail=false skips them.
func (p *Plan) MarkTail() { p.tail = true }

func (p *Plan) add(op C.yuuka_op) error {
	if p == nil || p.ptr == nil {
		return errors.New("hip: plan is closed")
	}
	if p.tail {
		op.flags |= C.YUUKA_OP_FLAG_TAIL
	}
	if err := status(C.yuuka_plan_add(p.ptr, &op), "plan_add"); err != nil {
		return err
	}
	info := OpInfo{
		Index: len(p.ops),
		Code:  uint32(op.code),
		Flags: uint32(op.flags),
		Route: uint32(op.route),
		Roles: opRoles(uint32(op.code)),
	}
	for i := range info.N {
		info.N[i] = int64(op.n[i])
	}
	for i := range info.U {
		info.U[i] = uint32(op.u[i])
	}
	for i := range info.Bufs {
		if op.buf[i] != nil {
			info.Bufs[i] = uintptr(unsafe.Pointer(op.buf[i]))
		}
	}
	for i := range info.Slots {
		if op.buf[i] != nil {
			info.Slots[i] = uintptr(unsafe.Pointer(op.buf[i]))
			info.Offsets[i] = uint64(op.off[i])
		}
	}
	p.ops = append(p.ops, info)
	return nil
}

func (p *Plan) check(buffers ...*Buffer) error {
	for _, buf := range buffers {
		if buf == nil || buf.closed || buf.ptr == nil {
			return errors.New("hip: plan references a closed buffer")
		}
		if buf.device != p.device {
			return errors.New("hip: plan buffer belongs to a different device")
		}
	}
	return nil
}

// GemmPath selects the prefill GEMM implementation recorded in the plan.
type GemmPath uint32

const (
	// GemmAuto uses the compiled default for the dtype.
	GemmAuto GemmPath = 0
	// GemmWMMA is the custom rocWMMA kernel with FP32 activations.
	GemmWMMA GemmPath = 2
	// GemmMMQ is the int8 route: K-quant or IQ4 weights, Q8_1 activations, and
	// exact int32 accumulation with FP32 weight scales. It needs the Q8_1
	// activation and scale buffers, so it is only appended with AddGemmMmqAt.
	GemmMMQ GemmPath = 3
	// GemmF16 is the prefill-only wide WMMA route: Q8_0, BF16, or F16 weights
	// decoded to F16 in shared memory, FP32 activations, a 128- or 256-channel
	// by 128-token tile, and FP32 output. It is gfx1151-only and needs at least
	// 128 rows with K%64 and N%128 == 0. AddGemmF16ActAt is the fused form that
	// reads an F16 activation copy.
	GemmF16 GemmPath = 5

	// gemmPathBLAS is the rocBLAS route. It is not part of the public path
	// selection: it needs an FP16 output scratch in addition to FP16 weights and
	// activations, so it is only appended through AddGemmBlasAt.
	gemmPathBLAS GemmPath = 1
)

// Execute submits the plan. token and position are dynamic values consumed by
// embedding and position-dependent kernels. runTail selects output-tail ops.
func (p *Plan) Execute(stream *Stream, token int32, position uint32, runTail bool, event *Event) error {
	if p == nil || p.ptr == nil {
		return errors.New("hip: plan is closed")
	}
	if stream == nil || stream.closed {
		return errors.New("hip: stream is closed")
	}
	tail := C.int(0)
	if runTail {
		tail = 1
	}
	var ev *C.yuuka_event
	if event != nil {
		ev = event.ptr
	}
	return status(C.yuuka_plan_execute(p.ptr, stream.ptr, C.int32_t(token), C.uint32_t(position), tail, ev), "plan_execute")
}

// OpTime is one profiled operation in plan order.
type OpTime struct {
	Code  uint32
	Nanos uint64
}

// ExecuteProfiled runs the plan with HIP events around every operation and
// leaks no events. It synchronizes once before returning, so it is a
// diagnostic path rather than a hot-path submission.
func (p *Plan) ExecuteProfiled(stream *Stream, token int32, position uint32, runTail bool, event *Event) ([]OpTime, error) {
	if p == nil || p.ptr == nil {
		return nil, errors.New("hip: plan is closed")
	}
	if stream == nil || stream.closed {
		return nil, errors.New("hip: stream is closed")
	}
	tail := C.int(0)
	if runTail {
		tail = 1
	}
	var ev *C.yuuka_event
	if event != nil {
		ev = event.ptr
	}
	codes := make([]C.uint32_t, len(p.ops))
	times := make([]C.uint64_t, len(p.ops))
	var codesPtr *C.uint32_t
	var timesPtr *C.uint64_t
	if len(codes) != 0 {
		codesPtr = &codes[0]
		timesPtr = &times[0]
	}
	count := C.uint64_t(0)
	err := status(C.yuuka_plan_execute_profiled(
		p.ptr, stream.ptr, C.int32_t(token), C.uint32_t(position), tail,
		codesPtr, timesPtr, C.uint64_t(len(codes)), &count, ev), "plan_execute_profiled")
	runtime.KeepAlive(codes)
	runtime.KeepAlive(times)
	if err != nil {
		return nil, err
	}
	out := make([]OpTime, int(count))
	for i := range out {
		out[i] = OpTime{Code: uint32(codes[i]), Nanos: uint64(times[i])}
	}
	return out, nil
}

// Close releases the plan. It is idempotent.
func (p *Plan) Close() error {
	if p == nil || p.ptr == nil {
		return nil
	}
	C.yuuka_plan_destroy(p.ptr)
	p.ptr = nil
	return nil
}

// Graph is a captured plan execution with device-resident dynamic parameters.
// It is owned by the caller and must be closed before the plan. Replay is valid
// only while every buffer address captured into the graph is alive.
type Graph struct {
	ptr    *C.yuuka_graph
	closed bool
}

// CaptureGraph captures and instantiates the plan's non-tail or tail ops. Ops
// without dynamic-parameter kernels make capture fail with ErrUnsupported.
func (p *Plan) CaptureGraph(stream *Stream, dynamic *Buffer, runTail bool) (*Graph, error) {
	if p == nil || p.ptr == nil {
		return nil, errors.New("hip: plan is closed")
	}
	if stream == nil || stream.closed {
		return nil, errors.New("hip: stream is closed")
	}
	if dynamic == nil || dynamic.closed {
		return nil, errors.New("hip: dynamic buffer is closed")
	}
	tail := C.int(0)
	if runTail {
		tail = 1
	}
	var ptr *C.yuuka_graph
	if err := status(C.yuuka_graph_create(p.ptr, stream.ptr, dynamic.ptr, tail, &ptr),
		"graph_create"); err != nil {
		return nil, err
	}
	return &Graph{ptr: ptr}, nil
}

// Replay submits a captured graph and optionally records a completion event.
func (g *Graph) Replay(stream *Stream, event *Event) error {
	if g == nil || g.ptr == nil || g.closed {
		return errors.New("hip: graph is closed")
	}
	if stream == nil || stream.closed {
		return errors.New("hip: stream is closed")
	}
	var ev *C.yuuka_event
	if event != nil {
		ev = event.ptr
	}
	return status(C.yuuka_graph_replay(g.ptr, stream.ptr, ev), "graph_replay")
}

// Close destroys the captured graph. It is idempotent.
func (g *Graph) Close() error {
	if g == nil || g.closed {
		return nil
	}
	C.yuuka_graph_destroy(g.ptr)
	g.ptr = nil
	g.closed = true
	return nil
}

// Ops returns a copy of the plan's operation shadow in submission order. The
// slice has one entry per operation the plan holds, including tail operations
// that an Execute call can skip; ExecuteProfiled returns times only for the
// operations it executed, so a call with runTail=false lines its results up
// with a prefix of this slice. The copy keeps the caller from mutating the
// plan's record; it is a diagnostic path, not a hot-path accessor.
func (p *Plan) Ops() []OpInfo {
	if p == nil {
		return nil
	}
	out := make([]OpInfo, len(p.ops))
	copy(out, p.ops)
	return out
}

// OpCount returns the number of operations in the plan.
func (p *Plan) OpCount() int { return len(p.ops) }

// setOpFields writes the fixed fields of one plan operation: n, u, and f fill
// their arrays from index zero, and buffers fill the buf slots in order. A nil
// buffer leaves an optional slot unset, so a caller that has an optional slot
// before a required one passes a nil placeholder. A nil offsets slice leaves
// every slot at offset zero; otherwise offsets[i] is stored for every set
// buffer. Validation stays with the caller, matching the add helpers below.
func setOpFields(op *C.yuuka_op, n []uint64, u []uint32, f []float32, offsets []uint64, buffers ...*Buffer) {
	for i, value := range n {
		op.n[i] = C.uint64_t(value)
	}
	for i, value := range u {
		op.u[i] = C.uint32_t(value)
	}
	for i, value := range f {
		op.f[i] = C.float(value)
	}
	for i, buf := range buffers {
		if buf == nil {
			continue
		}
		op.buf[i] = buf.ptr
		if offsets != nil {
			op.off[i] = C.uint64_t(offsets[i])
		}
	}
}

func (p *Plan) addWithBuffers(op C.yuuka_op, offsets []uint64, buffers ...*Buffer) error {
	if err := p.check(buffers...); err != nil {
		return err
	}
	setOpFields(&op, nil, nil, nil, offsets, buffers...)
	return p.add(op)
}
