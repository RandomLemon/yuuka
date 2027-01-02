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

func qwen4SharedOpNames(ops []opinfo.OpInfo) []string {
	names := make([]string, len(ops))
	for i, op := range ops {
		names[i] = op.Name()
	}
	return names
}

// TestQwen4PrefillSharedExpertEligible pins admission of the fused shared
// expert format output: the Q8_0 gate/up pair and tiled down consumer need the
// gfx1151 fast route and its scratch, while the F16 down output needs the wide
// F16 route's F16 activation scratch. The explicit A/B opt-out restores the
// split route.
func TestQwen4PrefillSharedExpertEligible(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("fused shared expert format output is gfx1151-only, got %s", arch)
	}
	alloc := func(bytes uint64) *hip.Buffer {
		buf, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, buf.Close()) })
		return buf
	}
	const hidden, shared, rows = int64(2048), int64(512), int64(512)
	tiled, err := hip.Q8TiledLayoutBytes(rows, shared)
	qwen4OK(t, err)
	q8Weights := map[string]weight{
		"ffn_gate_shexp.weight": {Buf: alloc(4), DType: tensor.Q8_0},
		"ffn_up_shexp.weight":   {Buf: alloc(4), DType: tensor.Q8_0},
		"ffn_down_shexp.weight": {Buf: alloc(4), DType: tensor.Q8_0},
	}
	model := func(opts core.Options, q4 Qwen4ExpOptions, weights map[string]weight) *Qwen4Model {
		if weights == nil {
			weights = q8Weights
		}
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device, Weights: weights},
			config:    &modelqwen4exp.Config{HiddenSize: hidden, SharedFFNSize: shared},
			opts:      qwen4ModelOpts(opts, q4),
			prefill: qwen4PrefillBuffers{
				xQ8: alloc(uint64(rows * hidden)), xDS: alloc(uint64(rows*(hidden/32)) * 8),
				sharedQ8: alloc(tiled), sharedDS: alloc(uint64(rows*(shared/32)) * 8),
				xF16: alloc(uint64(rows*hidden) * 2),
			},
		}
	}
	fast := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, nil)
	q8Cases := []struct {
		name          string
		m             *Qwen4Model
		rows          int64
		hidden, width int64
		gate, up      tensor.DType
		down          tensor.DType
		want          bool
	}{
		{"q8_0 pair", fast, rows, hidden, shared, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, true},
		{"below fast floor", fast, qwen4FastPrefillMinRows - 1, hidden, shared, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"opted out", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{MoE: MoETuning{DisableSharedExpertFusion: true}}}, nil),
			rows, hidden, shared, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"no pair fusion", model(core.Options{NoPairFusion: true}, Qwen4ExpOptions{PrefillFastNumerics: true}, nil),
			rows, hidden, shared, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"f16 gate", fast, rows, hidden, shared, tensor.F16, tensor.Q8_0, tensor.Q8_0, false},
		{"q4_k down", fast, rows, hidden, shared, tensor.Q8_0, tensor.Q8_0, tensor.Q4_K, false},
		{"unaligned hidden", fast, rows, 192, shared, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"unaligned width", fast, rows, hidden, 192, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
	}
	for _, test := range q8Cases {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.qwen4PrefillSharedQ8PairEligible(&qwen4PlanBuildContext{}, test.rows, test.hidden, test.width,
				test.gate, test.up, test.down); got != test.want {
				t.Fatalf("shared Q8 pair eligible = %t, want %t", got, test.want)
			}
		})
	}
	t.Run("tiny shared staging", func(t *testing.T) {
		m := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, nil)
		m.prefill.sharedQ8 = alloc(tiled - 1)
		if m.qwen4PrefillSharedQ8PairEligible(&qwen4PlanBuildContext{}, rows, hidden, shared,
			tensor.Q8_0, tensor.Q8_0, tensor.Q8_0) {
			t.Fatal("shared Q8 pair admitted with too-small tiled staging")
		}
	})

	kQuant := map[string]weight{
		"ffn_down_shexp.weight": {Buf: alloc(4), DType: tensor.Q4_K},
	}
	f16Fast := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, kQuant)
	f16Cases := []struct {
		name   string
		m      *Qwen4Model
		rows   int64
		down   tensor.DType
		shared int64
		want   bool
	}{
		{"q4_k down at 128", f16Fast, 128, tensor.Q4_K, shared, true},
		{"q4_k down at 512", f16Fast, 512, tensor.Q4_K, shared, true},
		{"below fast floor", f16Fast, qwen4FastPrefillMinRows - 1, tensor.Q4_K, shared, false},
		{"q8_0 down is mmq", fast, rows, tensor.Q8_0, shared, false},
		{"opted out", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{MoE: MoETuning{DisableSharedExpertFusion: true}}}, kQuant),
			512, tensor.Q4_K, shared, false},
		{"dense F16 disabled", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableDenseF16: true}}}, kQuant),
			512, tensor.Q4_K, shared, false},
	}
	for _, test := range f16Cases {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.qwen4PrefillSharedF16Eligible(&qwen4PlanBuildContext{}, test.rows, hidden, test.shared, test.down); got != test.want {
				t.Fatalf("shared F16 output eligible = %t, want %t", got, test.want)
			}
		})
	}
	t.Run("tiny F16 staging", func(t *testing.T) {
		m := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, kQuant)
		m.prefill.xF16 = alloc(uint64(rows*shared)*2 - 1)
		if m.qwen4PrefillSharedF16Eligible(&qwen4PlanBuildContext{}, rows, hidden, shared, tensor.Q4_K) {
			t.Fatal("shared F16 output admitted with too-small F16 staging")
		}
	})
}

// TestQwen4PrefillSharedExpertPlan submits one shared-expert block through the
// extracted planner method and checks the recorded operation sequences: the
// Q8_0 pair with tiled down MMQ, the split A/B arm, and both F16 output forms.
func TestQwen4PrefillSharedExpertPlan(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("fused shared expert format output is gfx1151-only, got %s", arch)
	}
	alloc := func(bytes uint64) *hip.Buffer {
		buf, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, buf.Close()) })
		return buf
	}
	const hidden, shared, rows = int64(2048), int64(512), int64(128)
	const f16ActFlag uint32 = 0x8000
	mustTiled := func(r, w int64) uint64 {
		bytes, err := hip.Q8TiledLayoutBytes(r, w)
		qwen4OK(t, err)
		return bytes
	}
	makeModel := func(gate, up, down tensor.DType, opts core.Options, q4 Qwen4ExpOptions) *Qwen4Model {
		gateRow, err := gate.RowBytes(hidden)
		qwen4OK(t, err)
		downRow, err := down.RowBytes(shared)
		qwen4OK(t, err)
		weights := map[string]weight{
			"blk.0.ffn_gate_shexp.weight": {Buf: alloc(uint64(gateRow) * uint64(shared)), DType: gate},
			"blk.0.ffn_up_shexp.weight":   {Buf: alloc(uint64(gateRow) * uint64(shared)), DType: up},
			"blk.0.ffn_down_shexp.weight": {Buf: alloc(uint64(downRow) * uint64(hidden)), DType: down},
		}
		pf := qwen4PrefillBuffers{
			qwen4Activations: qwen4Activations{
				subIn:      alloc(uint64(rows*hidden) * 4),
				sharedGate: alloc(uint64(rows*shared) * 4),
				sharedUp:   alloc(uint64(rows*shared) * 4),
				sharedOut:  alloc(uint64(rows*hidden) * 4),
			},
			xQ8:      alloc(uint64(rows * hidden)),
			xDS:      alloc(uint64(rows*(hidden/32)) * 8),
			sharedQ8: alloc(max(uint64(rows*shared), mustTiled(rows, shared))),
			sharedDS: alloc(uint64(rows*(shared/32)) * 8),
			xF16:     alloc(uint64(rows*hidden) * 2),
		}
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device, Weights: weights},
			config:    &modelqwen4exp.Config{HiddenSize: hidden, SharedFFNSize: shared},
			opts:      qwen4ModelOpts(opts, q4),
			prefill:   pf,
		}
	}
	build := func(m *Qwen4Model) ([]opinfo.OpInfo, bool) {
		plan, err := device.NewPlan()
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, plan.Close()) })
		ready, err := m.addQwen4PrefillSharedExpert(&qwen4PlanBuildContext{}, plan, "blk.0.", rows, false)
		qwen4OK(t, err)
		return plan.Ops(), ready
	}
	count := func(ops []opinfo.OpInfo, match func(opinfo.OpInfo) bool) int {
		n := 0
		for _, op := range ops {
			if match(op) {
				n++
			}
		}
		return n
	}

	t.Run("q8 pair tiled", func(t *testing.T) {
		m := makeModel(tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, core.Options{},
			Qwen4ExpOptions{PrefillFastNumerics: true})
		ops, ready := build(m)
		if !ready {
			t.Fatal("shared Q8 pair did not report subIn Q8 reuse")
		}
		if len(ops) != 3 {
			t.Fatalf("shared Q8 plan has %d ops, want 3", len(ops))
		}
		if ops[0].Code != opinfo.OpQuantQ8_1 ||
			ops[1].Code != opinfo.OpGemmSwigluQ8Tiled ||
			ops[2].Code != opinfo.OpGemm || ops[2].Flags&hip.GemmFlagMMQTiledAct == 0 ||
			ops[2].Flags&hip.GemmFlagMMQTiledLegacy == 0 {
			t.Fatalf("unexpected shared Q8 plan: %v", qwen4SharedOpNames(ops))
		}
		if ops[1].N[0] != hidden || ops[1].N[1] != shared || ops[1].N[2] != rows ||
			ops[1].U[0] != uint32(tensor.Q8_0) || ops[2].N[0] != shared || ops[2].N[1] != hidden {
			t.Fatalf("unexpected shared Q8 dimensions/flags: %+v %+v", ops[1], ops[2])
		}
	})
	t.Run("q8 split opt-out", func(t *testing.T) {
		m := makeModel(tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, core.Options{},
			Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{MoE: MoETuning{DisableSharedExpertFusion: true}}})
		ops, _ := build(m)
		if count(ops, func(op opinfo.OpInfo) bool { return op.Code == opinfo.OpGemmSwigluQ8Tiled }) != 0 ||
			count(ops, func(op opinfo.OpInfo) bool { return op.Code == opinfo.OpSiluMul }) != 1 ||
			count(ops, func(op opinfo.OpInfo) bool { return op.Code == opinfo.OpQuantQ8_1 }) != 2 {
			t.Fatalf("unexpected shared Q8 split plan: %v", qwen4SharedOpNames(ops))
		}
		if count(ops, func(op opinfo.OpInfo) bool { return op.Code == opinfo.OpGemm }) != 3 {
			t.Fatalf("shared Q8 split plan GEMM count = %v", qwen4SharedOpNames(ops))
		}
	})
	t.Run("k-quant wide F16", func(t *testing.T) {
		m := makeModel(tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, core.Options{},
			Qwen4ExpOptions{PrefillFastNumerics: true})
		ops, ready := build(m)
		if ready {
			t.Fatal("K-quant wide F16 shared route reported subIn Q8 reuse")
		}
		if count(ops, func(op opinfo.OpInfo) bool { return op.Code == opinfo.OpCastF16 }) != 1 ||
			count(ops, func(op opinfo.OpInfo) bool {
				return op.Code == opinfo.OpSiluMul && op.Flags&hip.SiluMulFlagOutF16 != 0
			}) != 1 ||
			count(ops, func(op opinfo.OpInfo) bool {
				return op.Code == opinfo.OpGemm && op.Flags&f16ActFlag != 0
			}) != 3 {
			t.Fatalf("unexpected K-quant wide F16 shared plan: %v", qwen4SharedOpNames(ops))
		}
	})
	t.Run("k-quant wide F16 split opt-out", func(t *testing.T) {
		m := makeModel(tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, core.Options{},
			Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{MoE: MoETuning{DisableSharedExpertFusion: true}}})
		ops, _ := build(m)
		if count(ops, func(op opinfo.OpInfo) bool { return op.Code == opinfo.OpCastF16 }) != 2 ||
			count(ops, func(op opinfo.OpInfo) bool {
				return op.Code == opinfo.OpSiluMul && op.Flags&hip.SiluMulFlagOutF16 != 0
			}) != 0 ||
			count(ops, func(op opinfo.OpInfo) bool { return op.Code == opinfo.OpSiluMul }) != 1 {
			t.Fatalf("unexpected K-quant split shared plan: %v", qwen4SharedOpNames(ops))
		}
	})
	t.Run("wmma pair F16 output", func(t *testing.T) {
		m := makeModel(tensor.F16, tensor.F16, tensor.Q4_K, core.Options{},
			Qwen4ExpOptions{PrefillFastNumerics: true})
		ops, _ := build(m)
		if len(ops) != 2 || ops[0].Code != opinfo.OpGemmSwiglu ||
			ops[0].Flags&hip.GemmSwigluFlagOutF16 == 0 ||
			ops[1].Code != opinfo.OpGemm || ops[1].Flags&0x8000 == 0 {
			t.Fatalf("unexpected WMMA F16 shared plan: %v", qwen4SharedOpNames(ops))
		}
	})
}
