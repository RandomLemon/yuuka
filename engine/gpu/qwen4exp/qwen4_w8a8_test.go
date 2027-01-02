//go:build hip && linux

package qwen4exp

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4PrefillHCW8A8 verifies the P3 HC admission and plan selection: the
// default fast gfx1151 Q8_0 hyper-connection path writes the tiled Q8
// activation, runs the fused F16 scaled-SiLU down projection, and feeds the
// F16 low-rank rows to the up/read-mix, while DisablePrefillW8A8 keeps the
// P2.4 row-major/direct plan.
func TestQwen4PrefillHCW8A8(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("P3 W8A8 route is gfx1151-only, got %s", arch)
	}
	alloc := func(bytes uint64) *hip.Buffer {
		buf, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, buf.Close()) })
		return buf
	}
	const hidden, streams, rank = int64(128), int64(4), int64(128)
	const width = hidden * streams
	const rows = int64(512)
	const total = int64(1024)
	tiled, err := hip.Q8TiledLayoutBytes(rows, width)
	qwen4OK(t, err)
	// The tiled output starts at row0*width; size the whole span for row0=512.
	tiledTotal, err := hip.Q8TiledLayoutBytes(total, width)
	qwen4OK(t, err)
	rowBytes, err := tensor.Q8_0.RowBytes(width)
	qwen4OK(t, err)
	upRowBytes, err := tensor.Q8_0.RowBytes(rank)
	qwen4OK(t, err)
	downBytes := uint64(rowBytes) * uint64(rank)
	upBytes := uint64(upRowBytes) * uint64(width)
	injectBytes := uint64(rowBytes) * 4
	makeModel := func(q4 Qwen4ExpOptions, short bool) *Qwen4Model {
		q8Buf := alloc(tiledTotal)
		if short {
			q8Buf = alloc(tiled - 1)
		}
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
				"norm.weight":   {Buf: alloc(uint64(width) * 4), DType: tensor.F32},
				"down.weight":   {Buf: alloc(downBytes), DType: tensor.Q8_0},
				"up.weight":     {Buf: alloc(upBytes), DType: tensor.Q8_0},
				"inject.weight": {Buf: alloc(injectBytes), DType: tensor.Q8_0},
			}},
			config: &modelqwen4exp.Config{HiddenSize: hidden, HCCount: streams, HCLowRank: rank, RMSNormEps: 1e-6},
			width:  qwen4Widths{hc: width},
			opts:   qwen4ModelOpts(core.Options{}, q4),
			prefill: qwen4PrefillBuffers{
				qwen4Activations: qwen4Activations{
					residual:  alloc(uint64(total*width) * 4),
					subOut:    alloc(uint64(total*hidden) * 4),
					subIn:     alloc(uint64(total*hidden) * 4),
					hcLowRank: alloc(uint64(total*rank) * 4),
					hcInject:  alloc(uint64(total*streams) * 4),
					hcNorm:    alloc(uint64(total*width) * 4),
				},
				xQ8:          q8Buf,
				xDS:          alloc(uint64(total*(width/32)) * 8),
				hcNormScales: alloc(uint64(total*streams) * 4),
				hcInjectAlt:  alloc(uint64(total*streams) * 4),
			},
		}
	}
	fast := makeModel(Qwen4ExpOptions{PrefillFastNumerics: true}, false)
	if !fast.qwen4PrefillHCW8A8Eligible(&qwen4PlanBuildContext{}, "", 0, rows, width, rank) {
		t.Fatal("HC W8A8 route not eligible for the Qwen4 fast Q8_0 shape")
	}
	if !fast.qwen4PrefillHCW8A8Eligible(&qwen4PlanBuildContext{}, "", 512, rows, width, rank) {
		t.Fatal("HC W8A8 route not eligible at the second row block")
	}
	if fast.qwen4PrefillHCW8A8Eligible(&qwen4PlanBuildContext{}, "", 0, 96, width, rank) {
		t.Fatal("HC W8A8 route admitted below the fast row floor")
	}
	if makeModel(Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableW8A8: true}}}, false).
		qwen4PrefillHCW8A8Eligible(&qwen4PlanBuildContext{}, "", 0, rows, width, rank) {
		t.Fatal("HC W8A8 route ignored DisablePrefillW8A8")
	}
	if makeModel(Qwen4ExpOptions{PrefillFastNumerics: true}, true).
		qwen4PrefillHCW8A8Eligible(&qwen4PlanBuildContext{}, "", 0, rows, width, rank) {
		t.Fatal("HC W8A8 route admitted with short tiled scratch")
	}
	noRank := makeModel(Qwen4ExpOptions{PrefillFastNumerics: true}, false)
	noRank.prefill.hcLowRank = nil
	if noRank.qwen4PrefillHCW8A8Eligible(&qwen4PlanBuildContext{}, "", 0, rows, width, rank) {
		t.Fatal("HC W8A8 route admitted without low-rank output scratch")
	}
	build := func(m *Qwen4Model, row0, n int64) []opinfo.OpInfo {
		plan, err := device.NewPlan()
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, plan.Close()) })
		qwen4OK(t, m.addQwen4HCMixQ8Rows(&qwen4PlanBuildContext{}, plan, &m.prefill.qwen4Activations, "", row0, n, false))
		return plan.Ops()
	}
	ops := build(fast, 512, rows)
	var quantTiled, downF16, upF16 bool
	var upRoute uint32
	for _, op := range ops {
		switch op.Code {
		case opinfo.OpHCWriteNormQuantQ8, opinfo.OpHCNormQuantQ8:
			quantTiled = op.Flags&hip.QuantFlagQ8TiledOut != 0
		case opinfo.OpGemm:
			if op.Flags&hip.GemmFlagMMQTiledAct != 0 && op.Flags&hip.GemmFlagMMQSiluF16 != 0 &&
				op.N[0] == width && op.N[1] == rank && op.N[2] == rows &&
				op.Slots[1] == fast.prefill.xQ8.ID() && op.Offsets[1] == uint64(512)*uint64(width) &&
				op.Offsets[2] == uint64(512)*uint64(rank)*2 {
				downF16 = true
			}
		case opinfo.OpHCUpReadMixQ8:
			if op.Flags&hip.HCFlagInputF16 != 0 && op.Offsets[1] == uint64(512)*uint64(rank)*2 &&
				op.U[1] == 0 {
				upF16 = true
				upRoute = op.Route
			}
		}
	}
	if len(ops) != 3 || !quantTiled || !downF16 || !upF16 || upRoute != 0 {
		t.Fatalf("unexpected P3/P5.2 HC plan: ops=%v tiled=%t downF16=%t upF16=%t route=%d",
			qwen4SharedOpNames(ops), quantTiled, downF16, upF16, upRoute)
	}
	fastLegacy := makeModel(Qwen4ExpOptions{
		PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{HC: HCTuning{DisableMixRetile: true}},
	}, false)
	legacyOps := build(fastLegacy, 512, rows)
	var legacyUpRoute uint32
	for _, op := range legacyOps {
		if op.Code == opinfo.OpHCUpReadMixQ8 {
			if op.Flags&hip.HCFlagInputF16 != 0 && op.U[1] == 0 {
				legacyUpRoute = op.Route
			}
		}
	}
	if len(legacyOps) != 3 || legacyUpRoute != opinfo.RouteHCMixLegacy {
		t.Fatalf("unexpected P5.2 legacy HC plan: ops=%v route=%d",
			qwen4SharedOpNames(legacyOps), legacyUpRoute)
	}
	old := makeModel(Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableW8A8: true}}}, false)
	oldOps := build(old, 0, rows)
	var oldQuant, oldMatmul, oldSilu, oldScale, oldUp bool
	var oldRoute uint32
	for _, op := range oldOps {
		switch op.Code {
		case opinfo.OpHCWriteNormQuantQ8, opinfo.OpHCNormQuantQ8:
			oldQuant = op.Flags&hip.QuantFlagQ8TiledOut == 0
		case opinfo.OpGemm:
			oldMatmul = op.Flags&hip.GemmFlagMMQTiledAct == 0
		case opinfo.OpHCScaleSiLU:
			oldScale = true
		case opinfo.OpHCUpReadMixQ8:
			oldUp = op.Flags&hip.HCFlagInputF16 == 0
			oldRoute = op.Route
			oldSilu = op.U[1] == uint32(hip.HCMixInputScaledSilu)
		}
	}
	if len(oldOps) != 3 || !oldQuant || !oldMatmul || oldScale || !oldUp ||
		oldRoute != 0 || !oldSilu {
		t.Fatalf("P2.4/P5.2 A/B HC plan changed: ops=%v route=%d silu=%t scale=%t",
			qwen4SharedOpNames(oldOps), oldRoute, oldSilu, oldScale)
	}
	oldLegacy := makeModel(Qwen4ExpOptions{
		PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableW8A8: true}, HC: HCTuning{DisableMixRetile: true}},
	}, false)
	oldLegacyOps := build(oldLegacy, 0, rows)
	var oldLegacyScale, oldLegacyReady, oldLegacyRoute bool
	for _, op := range oldLegacyOps {
		switch op.Code {
		case opinfo.OpHCScaleSiLU:
			oldLegacyScale = true
		case opinfo.OpHCUpReadMixQ8:
			oldLegacyReady = op.Flags&hip.HCFlagInputF16 == 0 && op.U[1] == 0
			oldLegacyRoute = op.Route == opinfo.RouteHCMixLegacy
		}
	}
	if len(oldLegacyOps) != 4 || !oldLegacyScale || !oldLegacyReady || !oldLegacyRoute {
		t.Fatalf("P5.2 legacy split HC plan changed: ops=%v scale=%t ready=%t route=%t",
			qwen4SharedOpNames(oldLegacyOps), oldLegacyScale, oldLegacyReady, oldLegacyRoute)
	}
}

// TestQwen4PrefillGenericW8A8Plan pins the generic Q8_0 projection route: the
// default fast gfx1151 path writes a tiled Q8 activation and runs the W8A8
// blocked GEMM, while DisablePrefillW8A8 keeps the row-major Q8_1 producer and
// the direct Q8_0 MMQ. A caller-provided row-major staging buffer cannot be
// reused for the tiled kernel.
func TestQwen4PrefillGenericW8A8Plan(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("P3 W8A8 route is gfx1151-only, got %s", arch)
	}
	alloc := func(bytes uint64) *hip.Buffer {
		buf, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, buf.Close()) })
		return buf
	}
	const rows, nIn, nOut = int64(128), int64(2048), int64(512)
	rowBytes, err := tensor.Q8_0.RowBytes(nIn)
	qwen4OK(t, err)
	tiledBytes, err := hip.Q8TiledLayoutBytes(rows, nIn)
	qwen4OK(t, err)
	x := alloc(uint64(rows*nIn) * 4)
	qs := alloc(max(uint64(rows*nIn), tiledBytes))
	ds := alloc(uint64(rows*(nIn/32)) * 8)
	out := alloc(uint64(rows*nOut) * 4)
	model := func(disable bool) *Qwen4Model {
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
				"w": {Buf: alloc(uint64(rowBytes) * uint64(nOut)), DType: tensor.Q8_0},
			}},
			opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableW8A8: disable}}}),
		}
	}
	build := func(m *Qwen4Model, ready bool) []opinfo.OpInfo {
		plan, err := device.NewPlan()
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, plan.Close()) })
		qwen4OK(t, m.addQwen4ProjectionsQ8(&qwen4PlanBuildContext{}, plan, x, 0, nIn, rows, qs, ds, ready,
			qwen4Projection{name: "w", out: out, width: nOut}))
		return plan.Ops()
	}
	check := func(name string, ops []opinfo.OpInfo, tiled, quantized bool) {
		t.Helper()
		want := 1
		if quantized {
			want = 2
			if ops[0].Code != opinfo.OpQuantQ8_1 {
				t.Fatalf("%s plan ops: %v", name, qwen4SharedOpNames(ops))
			}
		}
		if len(ops) != want || ops[want-1].Code != opinfo.OpGemm {
			t.Fatalf("%s plan ops: %v", name, qwen4SharedOpNames(ops))
		}
		gotTiled := quantized && ops[0].Flags&hip.QuantFlagQ8TiledOut != 0
		gemm := ops[want-1]
		gemmTiled := gemm.Flags&hip.GemmFlagMMQTiledAct != 0
		legacy := gemm.Flags&hip.GemmFlagMMQTiledLegacy != 0
		f16 := gemm.Flags&hip.GemmFlagMMQSiluF16 != 0
		if gotTiled != tiled || gemmTiled != tiled || legacy || f16 {
			t.Fatalf("%s plan flags: tiled=%t gemmTiled=%t legacy=%t f16=%t, want tiled=%t",
				name, gotTiled, gemmTiled, legacy, f16, tiled)
		}
	}
	fast := model(false)
	check("fast", build(fast, false), true, true)
	// ready=true means the caller staged row-major Q8_1; it must not be
	// mistaken for the tiled operand in the default plan.
	check("fast with row-major staging", build(fast, true), true, true)
	check("disabled", build(model(true), false), false, true)
	check("disabled ready staging", build(model(true), true), false, false)
}
