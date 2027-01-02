//go:build hip && linux

package qwen4exp

import (
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4PrefillSharedOverlapEligibleAndPlan pins the P5.6 side-stream
// admission and the shared-expert plan split: the Q8_0 pair is eligible only
// with the gfx1151 fast route, an open side stream, and the default opt-in,
// the overlapped helper hoists the subIn quantization to the main stream and
// returns the gate/up plus down operations as the side range, and the plan op
// sequence is identical to the serial form.
func TestQwen4PrefillSharedOverlapEligibleAndPlan(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("shared-expert side-stream overlap is gfx1151-only, got %s", arch)
	}
	side, err := device.NewStream()
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, side.Close()) })
	alloc := func(bytes uint64) *hip.Buffer {
		buf, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, buf.Close()) })
		return buf
	}
	const hidden, shared, rows = int64(2048), int64(512), int64(128)
	tiledShared, err := hip.Q8TiledLayoutBytes(rows, shared)
	qwen4OK(t, err)
	tiledHidden, err := hip.Q8TiledLayoutBytes(rows, hidden)
	qwen4OK(t, err)
	gateRow, err := tensor.Q8_0.RowBytes(hidden)
	qwen4OK(t, err)
	downRow, err := tensor.Q8_0.RowBytes(shared)
	qwen4OK(t, err)
	q8Weights := func() map[string]weight {
		return map[string]weight{
			"blk.0.ffn_gate_shexp.weight": {Buf: alloc(uint64(gateRow) * uint64(shared)), DType: tensor.Q8_0},
			"blk.0.ffn_up_shexp.weight":   {Buf: alloc(uint64(gateRow) * uint64(shared)), DType: tensor.Q8_0},
			"blk.0.ffn_down_shexp.weight": {Buf: alloc(uint64(downRow) * uint64(hidden)), DType: tensor.Q8_0},
		}
	}
	model := func(q4 Qwen4ExpOptions, weights map[string]weight) *Qwen4Model {
		if weights == nil {
			weights = q8Weights()
		}
		return &Qwen4Model{
			ModelBase:  core.ModelBase{Device: device, Weights: weights},
			sideStream: side,
			config:     &modelqwen4exp.Config{HiddenSize: hidden, SharedFFNSize: shared},
			opts:       qwen4ModelOpts(core.Options{}, q4),
			prefill: qwen4PrefillBuffers{
				qwen4Activations: qwen4Activations{
					subIn:      alloc(uint64(rows*hidden) * 4),
					sharedGate: alloc(uint64(rows*shared) * 4),
					sharedUp:   alloc(uint64(rows*shared) * 4),
					sharedOut:  alloc(uint64(rows*hidden) * 4),
				},
				xQ8:      alloc(max(uint64(rows*hidden), tiledHidden)),
				xDS:      alloc(uint64(rows*(hidden/32)) * 8),
				sharedQ8: alloc(max(uint64(rows*shared), tiledShared)),
				sharedDS: alloc(uint64(rows*(shared/32)) * 8),
				xF16:     alloc(uint64(rows*hidden) * 2),
			},
		}
	}
	fast := model(Qwen4ExpOptions{PrefillFastNumerics: true}, nil)
	if !fast.qwen4PrefillSharedOverlapEligible(&qwen4PlanBuildContext{}, rows, hidden, shared,
		tensor.Q8_0, tensor.Q8_0, tensor.Q8_0) {
		t.Fatal("Q8_0 shared expert is not overlap-eligible")
	}
	for _, tc := range []struct {
		name           string
		m              *Qwen4Model
		rows           int64
		gate, up, down tensor.DType
		want           bool
	}{
		{"below fast floor", fast, qwen4FastPrefillMinRows - 1, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"opted out", model(Qwen4ExpOptions{
			PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{MoE: MoETuning{DisableSharedExpertOverlap: true}},
		}, nil), rows, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"no side stream", func() *Qwen4Model {
			m := model(Qwen4ExpOptions{PrefillFastNumerics: true}, nil)
			m.sideStream = nil
			return m
		}(), rows, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"shared fusion off", model(Qwen4ExpOptions{
			PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{MoE: MoETuning{DisableSharedExpertFusion: true}},
		}, nil), rows, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false},
		{"non-Q8 down", model(Qwen4ExpOptions{PrefillFastNumerics: true}, map[string]weight{
			"blk.0.ffn_gate_shexp.weight": {Buf: alloc(4), DType: tensor.Q8_0},
			"blk.0.ffn_up_shexp.weight":   {Buf: alloc(4), DType: tensor.Q8_0},
			"blk.0.ffn_down_shexp.weight": {Buf: alloc(4), DType: tensor.Q4_K},
		}), rows, tensor.Q8_0, tensor.Q8_0, tensor.Q4_K, false},
		{"non-Q8 gate", model(Qwen4ExpOptions{PrefillFastNumerics: true}, map[string]weight{
			"blk.0.ffn_gate_shexp.weight": {Buf: alloc(4), DType: tensor.F16},
			"blk.0.ffn_up_shexp.weight":   {Buf: alloc(4), DType: tensor.F16},
			"blk.0.ffn_down_shexp.weight": {Buf: alloc(4), DType: tensor.Q8_0},
		}), rows, tensor.F16, tensor.F16, tensor.Q8_0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.m.qwen4PrefillSharedOverlapEligible(&qwen4PlanBuildContext{}, tc.rows, hidden, shared,
				tc.gate, tc.up, tc.down); got != tc.want {
				t.Fatalf("overlap eligible = %t, want %t", got, tc.want)
			}
		})
	}

	build := func(overlap bool) (*hip.Plan, qwen4SharedExpertPlan) {
		p, err := device.NewPlan()
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, p.Close()) })
		plan, err := fast.addQwen4PrefillSharedExpertPlan(&qwen4PlanBuildContext{}, p, "blk.0.", rows, false, overlap)
		qwen4OK(t, err)
		return p, plan
	}
	serialPlan, serial := build(false)
	overlapPlan, overlap := build(true)
	if serial.parallel || overlap.parallel != true {
		t.Fatalf("parallel flags: serial=%t overlap=%t", serial.parallel, overlap.parallel)
	}
	if overlap.begin != 1 || overlap.end != 3 {
		t.Fatalf("overlap range = [%d,%d), want [1,3)", overlap.begin, overlap.end)
	}
	if !overlap.subInQ8Ready || !serial.subInQ8Ready {
		t.Fatalf("quantize reuse flags: serial=%t overlap=%t", serial.subInQ8Ready, overlap.subInQ8Ready)
	}
	serialOps, overlapOps := serialPlan.Ops(), overlapPlan.Ops()
	if len(serialOps) != 3 || len(overlapOps) != 3 {
		t.Fatalf("shared op counts: serial=%d overlap=%d", len(serialOps), len(overlapOps))
	}
	if overlapOps[0].Code != opinfo.OpQuantQ8_1 ||
		overlapOps[1].Code != opinfo.OpGemmSwigluQ8Tiled ||
		overlapOps[2].Code != opinfo.OpGemm {
		t.Fatalf("unexpected overlap shared ops: %v", qwen4SharedOpNames(overlapOps))
	}
	for i := range serialOps {
		if serialOps[i].Code != overlapOps[i].Code || serialOps[i].Flags != overlapOps[i].Flags ||
			serialOps[i].Route != overlapOps[i].Route || serialOps[i].N != overlapOps[i].N ||
			serialOps[i].U != overlapOps[i].U {
			t.Fatalf("serial/overlap shared op %d differ: %+v vs %+v", i, serialOps[i], overlapOps[i])
		}
	}

	// The helper requires the Q8_0 pair when overlap is requested; asking for
	// overlap on a non-Q8_0 model fails explicitly rather than silently
	// serializing.
	bad := model(Qwen4ExpOptions{PrefillFastNumerics: true}, map[string]weight{
		"blk.0.ffn_gate_shexp.weight": {Buf: alloc(4), DType: tensor.F16},
		"blk.0.ffn_up_shexp.weight":   {Buf: alloc(4), DType: tensor.F16},
		"blk.0.ffn_down_shexp.weight": {Buf: alloc(4), DType: tensor.Q4_K},
	})
	badPlan, err := device.NewPlan()
	qwen4OK(t, err)
	defer func() { qwen4OK(t, badPlan.Close()) }()
	if _, err := bad.addQwen4PrefillSharedExpertPlan(&qwen4PlanBuildContext{}, badPlan, "blk.0.", rows, false, true); err == nil ||
		!strings.Contains(err.Error(), "requires the Q8_0 shared pair") {
		t.Fatalf("non-Q8 overlap error = %v", err)
	}
}
