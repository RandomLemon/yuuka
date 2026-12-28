//go:build hip && linux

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
	"unsafe"
)

// Plan batches generic device operations into one submission. It keeps a
// Go-side shadow of the operations it added so diagnostics can name them.
// Bound buffers are tracked so Execute and CaptureGraph reject a plan whose
// buffer the caller closed, even though native references keep memory alive.
type Plan struct {
	mu       sync.Mutex
	ptr      *C.yuuka_plan
	device   *Device
	tail     bool
	closed   bool
	ops      []OpInfo
	parallel []ParallelRange
	buffers  map[*Buffer]struct{}
}

// ParallelRange is one side-stream schedule range registered on a Plan. Ops
// [Begin, End) execute on the side stream; Join is the operation index before
// which the main stream waits for the range's completion. Begin, End, and Join
// are plan operation indices.
type ParallelRange struct {
	Begin int
	End   int
	Join  int
}

func (d *Device) NewPlan() (*Plan, error) {
	if d == nil {
		return nil, errors.New("hip: device is closed")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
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
func (p *Plan) MarkTail() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.tail = true
}

// AddDynamicAdvance appends a graph-only increment of the dynamic position
// slot. It has no buffers; direct Execute without a graph parameter buffer is
// rejected by the bridge. delta must be positive and fit in uint32.
func (p *Plan) AddDynamicAdvance(delta uint32) error {
	if delta == 0 {
		return errors.New("hip: dynamic advance delta must be positive")
	}
	op := C.yuuka_op{code: C.YUUKA_OP_DYNAMIC_ADVANCE}
	op.n[0] = C.uint64_t(delta)
	return p.add(op)
}

func (p *Plan) add(op C.yuuka_op) error {
	if p == nil {
		return errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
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
		Roles: opRoles(uint32(op.code), uint32(op.route)),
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
	if op.flags&C.YUUKA_OP_FLAG_HC_PACKED_INPUT != 0 && len(p.ops) >= 2 {
		// yuuka_plan_add backfilled HC_PACKED_INPUT onto the preceding norm
		// at native index (ops.size() - 2); mirror it in the Go shadow flags
		// so Plan.Ops() matches the flags the native plan executes.
		p.ops[len(p.ops)-2].Flags |= C.YUUKA_OP_FLAG_HC_PACKED_INPUT
	}
	return nil
}

func (p *Plan) check(buffers ...*Buffer) error {
	if p == nil {
		return errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return errors.New("hip: plan is closed")
	}
	for _, buf := range buffers {
		if buf == nil || buf.isClosed() {
			return errors.New("hip: plan references a closed buffer")
		}
		if buf.device != p.device {
			return errors.New("hip: plan buffer belongs to a different device")
		}
	}
	if p.buffers == nil && len(buffers) > 0 {
		p.buffers = make(map[*Buffer]struct{})
	}
	for _, buf := range buffers {
		p.buffers[buf] = struct{}{}
	}
	return nil
}

// boundBuffersOpenLocked requires p.mu held by the caller.
func (p *Plan) boundBuffersOpenLocked() error {
	for buf := range p.buffers {
		if buf.isClosed() {
			return errors.New("hip: plan bound buffer is closed")
		}
	}
	return nil
}

func (p *Plan) boundBufferSliceLocked() []*Buffer {
	out := make([]*Buffer, 0, len(p.buffers))
	for buf := range p.buffers {
		out = append(out, buf)
	}
	return out
}

// GemmPath selects the prefill GEMM implementation recorded in the plan.
type GemmPath uint32

// F32RouterSchedule selects the kernel form of the native F32 GEMM recorded in
// the plan's u[2]. It is explicit: 0 is rejected.
type F32RouterSchedule uint32

const (
	// F32ScheduleScalar is the dense scalar kernel. It serves every shape.
	F32ScheduleScalar F32RouterSchedule = 1
	// F32ScheduleTile64RowFirst is the 64x64 router tile with the row-major
	// grid, which keeps the cold weight matrix resident.
	F32ScheduleTile64RowFirst F32RouterSchedule = 2
	// F32ScheduleTile64ColumnFirst is the 64x64 router tile with the
	// column-major grid, which keeps the activation resident.
	F32ScheduleTile64ColumnFirst F32RouterSchedule = 3
	// F32ScheduleWide104 is the wide 104x256 router tile.
	F32ScheduleWide104 F32RouterSchedule = 4
)

// The measured router-cell rules the plan and the native validator share. They
// mirror YUUKA_F32_ROUTER_* in yuuka_types.h.
const (
	f32RouterMaxRows     = 16384
	f32RouterWideMinRows = 256
	f32RouterOrderRows   = 512
	f32RouterAlign       = 16
)

// GemmF16Variant selects the wide F16 dense kernel form. The default runs the
// register-prefetched kernel; GemmF16Legacy keeps the pre-P5.1 one-stage loop
// and launch order for A/B measurement. Both forms are bit-identical.
type GemmF16Variant uint32

const (
	// GemmF16Default selects the production register-prefetched kernel.
	GemmF16Default GemmF16Variant = 0
	// GemmF16Legacy selects the pre-P5.1 kernel for A/B measurement.
	GemmF16Legacy GemmF16Variant = GemmF16Variant(RouteGemmF16Legacy)
)

// HCMixVariant selects the HC_UP_READ_MIX_Q8 epilogue. The default stages the
// four-stream gates and residual rows for the P5.2 vectorized epilogue while
// preserving the legacy reduction order; HCMixLegacy keeps the pre-P5.2
// lane-shuffle epilogue for A/B measurement. Both forms are bit-identical.
type HCMixVariant uint32

const (
	// HCMixDefault selects the production staged hyper-connection epilogue.
	HCMixDefault HCMixVariant = 0
	// HCMixLegacy selects the pre-P5.2 lane-shuffle epilogue for A/B.
	HCMixLegacy HCMixVariant = HCMixVariant(RouteHCMixLegacy)
)

const (
	// GemmAuto is the request to resolve the measured path for the dtype. The
	// builders resolve it through SelectGemmPath, so a plan never carries it and
	// yuuka_plan_add rejects it.
	GemmAuto GemmPath = 0
	// GemmWMMA is the custom rocWMMA kernel with FP32 activations.
	GemmWMMA GemmPath = 2
	// GemmMMQ is the int8 route: K-quant or IQ4 weights, Q8_1 activations, and
	// exact int32 accumulation with FP32 weight scales. It needs the Q8_1
	// activation and scale buffers, so it is only appended with AddGemmMmqAt.
	GemmMMQ GemmPath = 3
	// GemmF16 is the prefill-only wide WMMA route: Q8_0, BF16, F16, Q4_K, Q5_K,
	// Q6_K, or IQ4_XS weights decoded to F16 in shared memory, FP32 activations,
	// a 128- or 256-channel by 128-token tile, and FP32 output. It is
	// gfx1151-only and needs at least 128 rows with K%64 and N%128 == 0.
	// AddGemmF16ActAt is the fused form that reads an F16 activation copy.
	GemmF16 GemmPath = 5
	// GemmF32Native is the native FP32 kernel with FP32 activations: the scalar
	// dense form, or the measured 2048->256 router tile when the plan's
	// schedule selects one. It requires F32 weights.
	GemmF32Native GemmPath = 6
	// GemmBF16Native is the native BF16 kernel with FP32 activations. It
	// requires BF16 weights.
	GemmBF16Native GemmPath = 7

	// gemmPathBLAS is the rocBLAS route. It is not part of the public path
	// selection: it needs an FP16 output scratch in addition to FP16 weights and
	// activations, so it is only appended through AddGemmBlasAt.
	gemmPathBLAS GemmPath = 1
)

// AddParallel registers one side-stream schedule range [begin, end) whose
// completion the main stream waits for before operation join. Ranges must be
// ordered, non-overlapping (begin is greater than the previous range's join),
// within the current plan operations, and contain no tail operations; the join
// operation must also not be tail. The plan owns the per-range fork and join
// events, while streams stay caller-owned. A plan with ranges executes and
// captures serially in plan order through Execute, ExecuteProfiled, and
// CaptureGraph; the parallel forms use a caller-supplied side stream.
func (p *Plan) AddParallel(begin, end, join int) error {
	if p == nil {
		return errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return errors.New("hip: plan is closed")
	}
	if begin < 0 || end < 0 || join < 0 {
		return errors.New("hip: parallel range indices must be non-negative")
	}
	if err := status(C.yuuka_plan_add_parallel(p.ptr, C.uint64_t(begin), C.uint64_t(end),
		C.uint64_t(join)), "plan_add_parallel"); err != nil {
		return err
	}
	p.parallel = append(p.parallel, ParallelRange{Begin: begin, End: end, Join: join})
	return nil
}

// HasParallel reports whether the plan has registered side-stream ranges.
func (p *Plan) HasParallel() bool {
	if p == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.parallel) > 0
}

// ParallelRanges returns a copy of the registered side-stream ranges.
func (p *Plan) ParallelRanges() []ParallelRange {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]ParallelRange, len(p.parallel))
	copy(out, p.parallel)
	return out
}

// Execute submits the plan. token and position are dynamic values consumed by
// embedding and position-dependent kernels. runTail selects output-tail ops.
// Plans with side-stream ranges run serially on stream in plan order; use
// ExecuteParallel to schedule the ranges on a second stream.
func (p *Plan) Execute(stream *Stream, token int32, position uint32, runTail bool, event *Event) error {
	if p == nil {
		return errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return errors.New("hip: plan is closed")
	}
	if stream == nil {
		return errors.New("hip: stream is closed")
	}
	if !stream.acquire() {
		return errors.New("hip: stream is closed")
	}
	defer stream.release()
	if stream.device != p.device {
		return fmt.Errorf("%w: hip: stream belongs to a different device", ErrInvalidArgument)
	}
	var ev *C.yuuka_event
	if event != nil {
		if !event.acquire() {
			return fmt.Errorf("%w: hip: event is closed", ErrInvalidArgument)
		}
		defer event.release()
		if event.device != p.device {
			return fmt.Errorf("%w: hip: event belongs to a different device", ErrInvalidArgument)
		}
		ev = event.ptr
	}
	if err := p.boundBuffersOpenLocked(); err != nil {
		return err
	}
	tail := C.int(0)
	if runTail {
		tail = 1
	}
	return status(C.yuuka_plan_execute(p.ptr, stream.ptr, C.int32_t(token), C.uint32_t(position), tail, ev), "plan_execute")
}

// ExecuteParallel submits the plan with registered side-stream ranges scheduled
// on side. The main stream waits for each range before its join operation.
// side must be open, distinct from stream, and on the same device.
func (p *Plan) ExecuteParallel(stream, side *Stream, token int32, position uint32, runTail bool, event *Event) error {
	if p == nil {
		return errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return errors.New("hip: plan is closed")
	}
	if stream == nil {
		return errors.New("hip: main stream is closed")
	}
	if !stream.acquire() {
		return errors.New("hip: main stream is closed")
	}
	defer stream.release()
	if stream.device != p.device {
		return fmt.Errorf("%w: hip: main stream belongs to a different device", ErrInvalidArgument)
	}
	if side == nil {
		return errors.New("hip: side stream is closed")
	}
	if !side.acquire() {
		return errors.New("hip: side stream is closed")
	}
	defer side.release()
	if side.device != p.device {
		return fmt.Errorf("%w: hip: side stream belongs to a different device", ErrInvalidArgument)
	}
	var ev *C.yuuka_event
	if event != nil {
		if !event.acquire() {
			return fmt.Errorf("%w: hip: event is closed", ErrInvalidArgument)
		}
		defer event.release()
		if event.device != p.device {
			return fmt.Errorf("%w: hip: event belongs to a different device", ErrInvalidArgument)
		}
		ev = event.ptr
	}
	if err := p.boundBuffersOpenLocked(); err != nil {
		return err
	}
	tail := C.int(0)
	if runTail {
		tail = 1
	}
	return status(C.yuuka_plan_execute_parallel(p.ptr, stream.ptr, side.ptr,
		C.int32_t(token), C.uint32_t(position), tail, ev), "plan_execute_parallel")
}

// OpTime is one profiled operation in plan order.
type OpTime struct {
	Code  uint32
	Nanos uint64
}

// ExecuteProfiled runs the plan with HIP events around every operation and
// leaks no events. It synchronizes once before returning, so it is a
// diagnostic path rather than a hot-path submission. Plans with side-stream
// ranges run serially on stream; use ExecuteProfiledParallel to profile the
// side-stream schedule.
func (p *Plan) ExecuteProfiled(stream *Stream, token int32, position uint32, runTail bool, event *Event) ([]OpTime, error) {
	return p.executeProfiled(stream, nil, token, position, runTail, event)
}

// ExecuteProfiledParallel profiles the side-stream schedule. Each operation's
// timing is measured on the stream that executes it; both streams are
// synchronized before returning. It is a diagnostic path.
func (p *Plan) ExecuteProfiledParallel(stream, side *Stream, token int32, position uint32, runTail bool, event *Event) ([]OpTime, error) {
	if side == nil || side.isClosed() {
		return nil, errors.New("hip: side stream is closed")
	}
	if p != nil && side.device != p.device {
		return nil, fmt.Errorf("%w: hip: side stream belongs to a different device", ErrInvalidArgument)
	}
	return p.executeProfiled(stream, side, token, position, runTail, event)
}

func (p *Plan) executeProfiled(stream, side *Stream, token int32, position uint32, runTail bool, event *Event) ([]OpTime, error) {
	if p == nil {
		return nil, errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return nil, errors.New("hip: plan is closed")
	}
	if stream == nil {
		return nil, errors.New("hip: stream is closed")
	}
	if !stream.acquire() {
		return nil, errors.New("hip: stream is closed")
	}
	defer stream.release()
	if stream.device != p.device {
		return nil, fmt.Errorf("%w: hip: stream belongs to a different device", ErrInvalidArgument)
	}
	if side != nil {
		if !side.acquire() {
			return nil, errors.New("hip: side stream is closed")
		}
		defer side.release()
	}
	var ev *C.yuuka_event
	if event != nil {
		if !event.acquire() {
			return nil, fmt.Errorf("%w: hip: event is closed", ErrInvalidArgument)
		}
		defer event.release()
		if event.device != p.device {
			return nil, fmt.Errorf("%w: hip: event belongs to a different device", ErrInvalidArgument)
		}
		ev = event.ptr
	}
	if err := p.boundBuffersOpenLocked(); err != nil {
		return nil, err
	}
	tail := C.int(0)
	if runTail {
		tail = 1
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
	var err error
	if side == nil {
		err = status(C.yuuka_plan_execute_profiled(
			p.ptr, stream.ptr, C.int32_t(token), C.uint32_t(position), tail,
			codesPtr, timesPtr, C.uint64_t(len(codes)), &count, ev), "plan_execute_profiled")
	} else {
		err = status(C.yuuka_plan_execute_profiled_parallel(
			p.ptr, stream.ptr, side.ptr, C.int32_t(token), C.uint32_t(position), tail,
			codesPtr, timesPtr, C.uint64_t(len(codes)), &count, ev),
			"plan_execute_profiled_parallel")
	}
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

// Close releases the plan and its native references to bound buffers. It is
// idempotent and clears the operation and parallel-range shadow state.
func (p *Plan) Close() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return nil
	}
	st := C.yuuka_plan_destroy(p.ptr)
	p.closed = true
	p.ops = nil
	p.parallel = nil
	p.buffers = nil
	return status(st, "plan_destroy")
}

// Graph is a captured plan execution with device-resident dynamic parameters.
// The native graph retains the buffers bound at capture, so it does not
// depend on the plan staying open. Replay fails explicitly once any captured
// buffer or the dynamic buffer has been closed by the caller.
type Graph struct {
	mu      sync.Mutex
	ptr     *C.yuuka_graph
	device  *Device
	closed  bool
	buffers []*Buffer
	dynamic *Buffer
}

// CaptureGraph captures and instantiates the plan's non-tail or tail ops. Ops
// without dynamic-parameter kernels make capture fail with ErrUnsupported.
// Plans with side-stream ranges capture serially on stream; use
// CaptureGraphParallel to capture the fork/join schedule on a side stream.
func (p *Plan) CaptureGraph(stream *Stream, dynamic *Buffer, runTail bool) (*Graph, error) {
	if p == nil {
		return nil, errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return nil, errors.New("hip: plan is closed")
	}
	if stream == nil {
		return nil, errors.New("hip: stream is closed")
	}
	if !stream.acquire() {
		return nil, errors.New("hip: stream is closed")
	}
	defer stream.release()
	if stream.device != p.device {
		return nil, fmt.Errorf("%w: hip: stream belongs to a different device", ErrInvalidArgument)
	}
	if dynamic == nil || dynamic.isClosed() {
		return nil, errors.New("hip: dynamic buffer is closed")
	}
	if dynamic.device != p.device {
		return nil, fmt.Errorf("%w: hip: dynamic buffer belongs to a different device", ErrInvalidArgument)
	}
	if err := p.boundBuffersOpenLocked(); err != nil {
		return nil, err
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
	return &Graph{ptr: ptr, device: p.device, buffers: p.boundBufferSliceLocked(), dynamic: dynamic}, nil
}

// CaptureGraphParallel captures the side-stream fork/join schedule. side must
// be open, distinct from stream, and on the same device. The returned graph
// replays all ops and the cross-stream dependencies through Graph.Replay.
func (p *Plan) CaptureGraphParallel(stream, side *Stream, dynamic *Buffer, runTail bool) (*Graph, error) {
	if p == nil {
		return nil, errors.New("hip: plan is closed")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.ptr == nil {
		return nil, errors.New("hip: plan is closed")
	}
	if stream == nil {
		return nil, errors.New("hip: main stream is closed")
	}
	if !stream.acquire() {
		return nil, errors.New("hip: main stream is closed")
	}
	defer stream.release()
	if stream.device != p.device {
		return nil, fmt.Errorf("%w: hip: main stream belongs to a different device", ErrInvalidArgument)
	}
	if side == nil {
		return nil, errors.New("hip: side stream is closed")
	}
	if !side.acquire() {
		return nil, errors.New("hip: side stream is closed")
	}
	defer side.release()
	if side.device != p.device {
		return nil, fmt.Errorf("%w: hip: side stream belongs to a different device", ErrInvalidArgument)
	}
	if dynamic == nil || dynamic.isClosed() {
		return nil, errors.New("hip: dynamic buffer is closed")
	}
	if dynamic.device != p.device {
		return nil, fmt.Errorf("%w: hip: dynamic buffer belongs to a different device", ErrInvalidArgument)
	}
	if err := p.boundBuffersOpenLocked(); err != nil {
		return nil, err
	}
	tail := C.int(0)
	if runTail {
		tail = 1
	}
	var ptr *C.yuuka_graph
	if err := status(C.yuuka_graph_create_parallel(p.ptr, stream.ptr, side.ptr,
		dynamic.ptr, tail, &ptr), "graph_create_parallel"); err != nil {
		return nil, err
	}
	return &Graph{ptr: ptr, device: p.device, buffers: p.boundBufferSliceLocked(), dynamic: dynamic}, nil
}

// Replay submits a captured graph and optionally records a completion event.
func (g *Graph) Replay(stream *Stream, event *Event) error {
	if g == nil {
		return errors.New("hip: graph is closed")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.ptr == nil {
		return errors.New("hip: graph is closed")
	}
	if stream == nil {
		return errors.New("hip: stream is closed")
	}
	if !stream.acquire() {
		return errors.New("hip: stream is closed")
	}
	defer stream.release()
	if stream.device != g.device {
		return fmt.Errorf("%w: hip: stream belongs to a different device", ErrInvalidArgument)
	}
	var ev *C.yuuka_event
	if event != nil {
		if !event.acquire() {
			return fmt.Errorf("%w: hip: event is closed", ErrInvalidArgument)
		}
		defer event.release()
		if event.device != stream.device {
			return fmt.Errorf("%w: hip: event belongs to a different device", ErrInvalidArgument)
		}
		ev = event.ptr
	}
	if g.dynamic != nil && g.dynamic.isClosed() {
		return errors.New("hip: graph dynamic buffer is closed")
	}
	for _, buf := range g.buffers {
		if buf.isClosed() {
			return errors.New("hip: graph bound buffer is closed")
		}
	}
	return status(C.yuuka_graph_replay(g.ptr, stream.ptr, ev), "graph_replay")
}

// Close destroys the captured graph and releases its retained buffer
// references. It is idempotent.
func (g *Graph) Close() error {
	if g == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.ptr == nil {
		return nil
	}
	st := C.yuuka_graph_destroy(g.ptr)
	g.closed = true
	g.buffers = nil
	g.dynamic = nil
	return status(st, "graph_destroy")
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
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]OpInfo, len(p.ops))
	copy(out, p.ops)
	return out
}

// OpCount returns the number of operations in the plan.
func (p *Plan) OpCount() int {
	if p == nil {
		return 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.ops)
}

// setOpFields writes the fixed fields of one plan operation: n, u, and f fill
// their arrays from index zero, and buffers fill the buf slots in order. A nil
// buffer leaves an optional slot unset, so a caller that has an optional slot
// before a required one passes a nil placeholder. A nil offsets slice leaves
// every slot at offset zero; otherwise offsets[i] is stored for every set
// buffer. Validation stays with the caller, matching the add helpers below.
func setOpFields(op *C.yuuka_op, n []uint64, u []uint32, f []float32, offsets []uint64, buffers ...*Buffer) error {
	if err := checkOpFieldSliceLens(len(n), len(u), len(f), len(offsets), len(buffers), offsets != nil); err != nil {
		return err
	}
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
	return nil
}

// checkOpFieldSliceLens validates yuuka_op fixed-array slice lengths and offset
// coverage without panicking (yuuka_op layout: n[6], u[4], f[4], buf[16], off[16]).
func checkOpFieldSliceLens(nLen, uLen, fLen, offLen, bufCount int, offsetsNonNil bool) error {
	if nLen > 6 || uLen > 4 || fLen > 4 || bufCount > 16 {
		return fmt.Errorf("%w: hip: op field lengths n=%d u=%d f=%d buffers=%d exceed fixed slots (6, 4, 4, 16)",
			ErrInvalidArgument, nLen, uLen, fLen, bufCount)
	}
	if offsetsNonNil && offLen < bufCount {
		return fmt.Errorf("%w: hip: offsets slice has %d entries for %d buffer slots",
			ErrInvalidArgument, offLen, bufCount)
	}
	return nil
}

// BufferSlot pairs a device Buffer with a byte offset inside it for fused
// operation Args structs so callers never assemble positional offset arrays.
type BufferSlot struct {
	Buf *Buffer
	Off uint64
}

// addBufferSlots validates all bound slots through p.check, writes n/u/f and
// per-slot offsets into op, and appends the op to the native and shadow plan.
func (p *Plan) addBufferSlots(op C.yuuka_op, n []uint64, u []uint32, f []float32, slots ...BufferSlot) error {
	bufs := make([]*Buffer, len(slots))
	offs := make([]uint64, len(slots))
	for i, s := range slots {
		bufs[i] = s.Buf
		offs[i] = s.Off
	}
	if err := p.check(bufs...); err != nil {
		return err
	}
	if err := setOpFields(&op, n, u, f, offs, bufs...); err != nil {
		return err
	}
	return p.add(op)
}

func (p *Plan) addWithBuffers(op C.yuuka_op, offsets []uint64, buffers ...*Buffer) error {
	if err := p.check(buffers...); err != nil {
		return err
	}
	if err := setOpFields(&op, nil, nil, nil, offsets, buffers...); err != nil {
		return err
	}
	return p.add(op)
}

func boolU32(v bool) uint32 {
	if v {
		return 1
	}
	return 0
}

func boolU64(v bool) uint64 {
	if v {
		return 1
	}
	return 0
}
