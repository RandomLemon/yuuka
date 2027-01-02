//go:build hip && linux

package hip

import (
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestKernelPolicyBuildersFieldsAndValidation(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	// Four large non-overlapping buffers shared across independent test ops.
	b := make([]*Buffer, 4)
	for i := range b {
		b[i], err = dev.Alloc(32 << 20)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = b[i].Close() })
	}

	// 1. F32 kernel form in u[2] resolved by the planner and validated natively.
	schedule := route.SelectF32RouterSchedule(2048, 256, 255, false, 1)
	if err := p.AddGemmPathFlagsScheduleAt(b[0], 0, b[1], 0, b[2], 0, 2048, 256, 255, tensor.F32, route.GemmF32Native, 0, schedule); err != nil {
		t.Fatalf("AddGemmPathFlagsScheduleAt order=1 rejected by native validator: %v", err)
	}
	// 255 rows with the row-major override resolves to the 64x64 row-first form.
	if ops := p.Ops(); route.F32RouterSchedule(ops[len(ops)-1].U[2]) != route.F32ScheduleTile64RowFirst {
		t.Fatalf("F32 kernel form U[2] = %d, want %d", ops[len(ops)-1].U[2], route.F32ScheduleTile64RowFirst)
	}
	// The same override at 512 rows keeps the measured wide tile: an order
	// override chooses a grid, never a tile.
	schedule = route.SelectF32RouterSchedule(2048, 256, 512, false, 1)
	if err := p.AddGemmPathFlagsScheduleAt(b[0], 0, b[1], 0, b[2], 0, 2048, 256, 512, tensor.F32, route.GemmF32Native, 0, schedule); err != nil {
		t.Fatalf("AddGemmPathFlagsScheduleAt at 512 rows rejected: %v", err)
	}
	if ops := p.Ops(); route.F32RouterSchedule(ops[len(ops)-1].U[2]) != route.F32ScheduleWide104 {
		t.Fatalf("F32 kernel form U[2] = %d, want %d", ops[len(ops)-1].U[2], route.F32ScheduleWide104)
	}
	if err := p.AddGemmPathFlagsScheduleAt(b[0], 0, b[1], 0, b[2], 0, 2048, 256, 512, tensor.F16, route.GemmWMMA, 0, route.F32ScheduleTile64RowFirst); err == nil {
		t.Fatal("non-F32 path accepted an F32 router schedule")
	}

	// 2. Wide F16 dense raster flag in n[3].
	if err := p.AddGemmF16ActRasterAt(b[0], 0, b[1], 0, b[2], 0, 128, 256, 128, tensor.Q8_0, 256, 512, GemmF16Default, true); err != nil {
		t.Fatalf("AddGemmF16ActRasterAt rejected: %v", err)
	}
	if ops := p.Ops(); ops[len(ops)-1].N[3] != 1 {
		t.Fatalf("wide raster N[3] = %d, want 1", ops[len(ops)-1].N[3])
	}

	// 3. MMQ direct tile J and swizzle in u[2]/u[3] on MMQ route (Q4_K K%256, N%256).
	dec, derr := route.ResolveMMQDirectDecision(tensor.Q4_K, 256, 256, 128, 32, 1)
	if derr != nil {
		t.Fatalf("ResolveMMQDirectDecision valid overrides rejected: %v", derr)
	}
	if err := p.AddGemmMmqDecisionAt(b[0], 0, b[1], 0, b[3], 0, b[2], 0, 256, 256, 128, tensor.Q4_K, dec); err != nil {
		t.Fatalf("AddGemmMmqDecisionAt valid decision rejected: %v", err)
	}
	last := p.Ops()[len(p.Ops())-1]
	if last.U[2] != 32 || last.U[3] != 1 || last.N[3] != 0 {
		t.Fatalf("MMQ policy fields = N[3]=%d U[2]=%d U[3]=%d, want 0/32/1",
			last.N[3], last.U[2], last.U[3])
	}
	if _, err := route.ResolveMMQDirectDecision(tensor.Q4_K, 256, 256, 128, 16, 0); err == nil {
		t.Fatal("MMQ directJ=16 accepted by Go policy")
	}
	if _, err := route.ResolveMMQDirectDecision(tensor.Q4_K, 256, 256, 128, 32, 3); err == nil {
		t.Fatal("MMQ swizzle=3 accepted by Go policy")
	}

}

func TestKernelPolicyRouterOrderExecutionBitwise(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()

	const nIn, nOut, rows = 512, 256, 1024 // rows > 512: default auto is column-major
	w, err := dev.Alloc(nIn * nOut * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	x, err := dev.Alloc(rows * nIn * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	outA, err := dev.Alloc(rows * nOut * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer outA.Close()
	outB, err := dev.Alloc(rows * nOut * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer outB.Close()

	wf := make([]float32, nIn*nOut)
	for i := range wf {
		wf[i] = float32((i*13)%97-48) * 0.01
	}
	xf := make([]float32, rows*nIn)
	for i := range xf {
		xf[i] = float32((i*7)%89-44) * 0.02
	}
	wb := make([]byte, len(wf)*4)
	xb := make([]byte, len(xf)*4)
	for i, v := range wf {
		putF32(wb[i*4:], v)
	}
	for i, v := range xf {
		putF32(xb[i*4:], v)
	}
	if err := dev.Upload(w, wb); err != nil {
		t.Fatal(err)
	}
	if err := dev.Upload(x, xb); err != nil {
		t.Fatal(err)
	}

	run := func(order uint32, dst *Buffer) []byte {
		p, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		defer p.Close()
		schedule := route.SelectF32RouterSchedule(nIn, nOut, rows, false, int(order))
		if err := p.AddGemmPathFlagsScheduleAt(w, 0, x, 0, dst, 0, nIn, nOut, rows, tensor.F32, route.GemmF32Native, 0, schedule); err != nil {
			t.Fatalf("order=%d: %v", order, err)
		}
		s, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		if err := p.Execute(s, 0, 0, true, nil); err != nil {
			t.Fatal(err)
		}
		if err := s.Synchronize(); err != nil {
			t.Fatal(err)
		}
		res := make([]byte, rows*nOut*4)
		if err := dev.Download(res, dst); err != nil {
			t.Fatal(err)
		}
		return res
	}
	auto := run(0, outA)
	rowMajor := run(1, outB)
	colMajor := run(2, outA)
	if string(auto) != string(colMajor) {
		t.Fatal("F32 router auto order (1024 rows) differs bitwise from forced column-major (u[2]=2)")
	}
	if string(rowMajor) != string(colMajor) {
		t.Fatal("F32 router forced row-major (u[2]=1) differs bitwise from forced column-major (u[2]=2)")
	}
}

func putF32(dst []byte, v float32) {
	u := math.Float32bits(v)
	dst[0] = byte(u)
	dst[1] = byte(u >> 8)
	dst[2] = byte(u >> 16)
	dst[3] = byte(u >> 24)
}

// TestKernelPolicyExplicitPolicyPlanFields verifies that the Go builders write
// the concrete measured MMQ and attention split policy decisions into the plan
// op fields, matching the former native policy outputs.
func TestKernelPolicyExplicitPolicyPlanFields(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	b := make([]*Buffer, 4)
	for i := range b {
		b[i], err = dev.Alloc(32 << 20)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = b[i].Close() })
	}

	// Measured Q4_K direct cell 2560->6144 at 512 rows: direct, tile 64, no
	// swizzle (n[3]=1, u[2]=64, u[3]=0).
	dec, derr := route.ResolveMMQDirectDecision(tensor.Q4_K, 2560, 6144, 512, 0, 0)
	if derr != nil {
		t.Fatalf("measured Q4_K MMQ decision rejected: %v", derr)
	}
	if err := p.AddGemmMmqDecisionAt(b[0], 0, b[1], 0, b[3], 0, b[2], 0,
		2560, 6144, 512, tensor.Q4_K, dec); err != nil {
		t.Fatalf("measured Q4_K MMQ cell rejected: %v", err)
	}
	last := p.Ops()[len(p.Ops())-1]
	if last.N[3] != 1 || last.U[2] != 64 || last.U[3] != 0 {
		t.Fatalf("measured Q4_K fields N[3]=%d U[2]=%d U[3]=%d, want 1/64/0",
			last.N[3], last.U[2], last.U[3])
	}

	// Measured wide Q4_K cell 2560->9216 at 512 rows adds channel swizzle.
	dec, derr = route.ResolveMMQDirectDecision(tensor.Q4_K, 2560, 9216, 512, 0, 0)
	if derr != nil {
		t.Fatalf("measured wide Q4_K MMQ decision rejected: %v", derr)
	}
	if err := p.AddGemmMmqDecisionAt(b[0], 0, b[1], 0, b[3], 0, b[2], 0,
		2560, 9216, 512, tensor.Q4_K, dec); err != nil {
		t.Fatalf("measured wide Q4_K MMQ cell rejected: %v", err)
	}
	last = p.Ops()[len(p.Ops())-1]
	if last.N[3] != 1 || last.U[2] != 64 || last.U[3] != 1 {
		t.Fatalf("measured wide Q4_K fields N[3]=%d U[2]=%d U[3]=%d, want 1/64/1",
			last.N[3], last.U[2], last.U[3])
	}

	// Paged prefill attention split scratch: measured F32 512-row cell at
	// position 6144 selects 4 splits; position 0 selects the explicit
	// single-pass flag 0.
	const heads, kvHeads, headDim, rows, capacity, blockSize = 4, 1, 256, 512, 512, 16
	alloc := func(bytes uint64) *Buffer {
		buf, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = buf.Close() })
		return buf
	}
	q := alloc(uint64(rows * heads * 2 * headDim * 4))
	kPool := alloc(uint64(capacity * kvHeads * headDim * 4))
	vPool := alloc(uint64(capacity * kvHeads * headDim * 4))
	out := alloc(uint64(rows * heads * headDim * 4))
	table := alloc(uint64(((capacity + blockSize - 1) / blockSize) * 4))
	partial := alloc(uint64(rows * heads * (4*(headDim+2) + 1) * 4))
	splitFlag, err := attentionPrefillSplitFlag(4)
	if err != nil {
		t.Fatal(err)
	}
	attentionResolved := func(position int64) AttentionPrefillPagedRoute {
		splits := 0
		decision := route.ResolveAttentionPrefillSplit(rows, tensor.F32, position, capacity)
		if decision.Select {
			splits = 4
		}
		tiled := !route.AttentionPrefillWMMAEligible(heads, kvHeads, headDim, blockSize, tensor.F32, false)
		minRows, minPrefix, q8MinPosition := route.AttentionPrefillWMMAThresholds(tensor.F32, rows)
		return AttentionPrefillPagedRoute{
			Tiled: tiled, SplitCount: splits, WmmaMinRows: float32(minRows),
			RouteMinPrefix: float32(minPrefix), WmmaQ8MinPosition: float32(q8MinPosition),
		}
	}
	if err := p.AddAttentionPrefillPagedResolvedAt(q, 0, kPool, vPool, out, 0,
		table, partial, kvHeads, heads, headDim, kvHeads*headDim, rows, capacity,
		blockSize, 0.0625, tensor.F32, 0, false, attentionResolved(6144)); err != nil {
		t.Fatalf("measured split attention plan rejected: %v", err)
	}
	last = p.Ops()[len(p.Ops())-1]
	if last.Flags&0x18 != splitFlag {
		t.Fatalf("measured split attention flags 0x%x, want 0x%x", last.Flags&0x18, splitFlag)
	}
	if err := p.AddAttentionPrefillPagedResolvedAt(q, 0, kPool, vPool, out, 0,
		table, partial, kvHeads, heads, headDim, kvHeads*headDim, rows, capacity,
		blockSize, 0.0625, tensor.F32, 0, false, attentionResolved(0)); err != nil {
		t.Fatalf("single-pass attention plan rejected: %v", err)
	}
	last = p.Ops()[len(p.Ops())-1]
	if last.Flags&0x18 != 0 {
		t.Fatalf("single-pass attention flags 0x%x, want 0", last.Flags&0x18)
	}
}
