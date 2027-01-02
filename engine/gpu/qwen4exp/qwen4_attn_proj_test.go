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

// TestQwen4PrefillAttentionEpilogueEligible pins the admission of the fused
// QSA attention projection epilogues: the production wide F16 route, the
// measured head geometry, the gfx1151/fast-route gate, and the explicit A/B
// and measurement-override opt-outs.
func TestQwen4PrefillAttentionEpilogueEligible(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("fused attention projection epilogue is gfx1151-only, got %s", arch)
	}
	cfg := &modelqwen4exp.Config{
		HiddenSize: 2048, HeadDim: 256, RoPEDim: 64,
		IndexerHeadCount: 4, IndexerHeadDim: 128,
	}
	buf, err := device.Alloc(4)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, buf.Close()) })
	weights := map[string]weight{
		"blk.0.attn_q.weight":         {Buf: buf, DType: tensor.Q8_0},
		"blk.0.attn_k.weight":         {Buf: buf, DType: tensor.BF16},
		"blk.0.attn_v.weight":         {Buf: buf, DType: tensor.BF16},
		"blk.0.indexer.q_proj.weight": {Buf: buf, DType: tensor.BF16},
	}
	model := func(opts core.Options, q4 Qwen4ExpOptions) *Qwen4Model {
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device, Weights: weights},
			config:    cfg,
			blockSize: 16,
			kvType:    tensor.F16,
			width:     qwen4Widths{query: 4096, kv: 512, indexer: 512},
			opts:      qwen4ModelOpts(opts, q4),
			prefill:   qwen4PrefillBuffers{xF16: buf},
		}
	}
	fast := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true})
	for _, test := range []struct {
		name        string
		m           *Qwen4Model
		rows        int64
		query, idxQ bool
		kv          bool
	}{
		{"query", fast, 512, true, true, true},
		{"below the fast row floor", fast, qwen4FastPrefillMinRows - 1, false, false, false},
		{"opted out", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Attention: AttentionTuning{DisableFusion: true}}}),
			512, false, false, false},
		{"reference channel tile", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DenseTile: 128}}}),
			512, false, false, false},
		{"transpose thread layout", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DenseThreads: 256}}}),
			512, false, false, false},
		{"fast route off", model(core.Options{}, Qwen4ExpOptions{}), 512, false, false, false},
		{"dense F16 disabled", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableDenseF16: true}}}),
			512, false, false, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.usePrefillAttnQueryFusion(&qwen4PlanBuildContext{}, "blk.0.", test.rows); got != test.query {
				t.Fatalf("query fusion = %t, want %t", got, test.query)
			}
			if got := test.m.usePrefillAttnIndexerQueryFusion(&qwen4PlanBuildContext{}, "blk.0.", test.rows); got != test.idxQ {
				t.Fatalf("indexer query fusion = %t, want %t", got, test.idxQ)
			}
			if got := test.m.usePrefillAttnKVFusion(&qwen4PlanBuildContext{}, "blk.0.", test.rows, 512); got != test.kv {
				t.Fatalf("key/value fusion = %t, want %t", got, test.kv)
			}
		})
	}
	t.Run("wide rotation falls back", func(t *testing.T) {
		other := *cfg
		other.RoPEDim = 128
		m := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true})
		m.config = &other
		if m.usePrefillAttnQueryFusion(&qwen4PlanBuildContext{}, "blk.0.", 512) ||
			m.usePrefillAttnIndexerQueryFusion(&qwen4PlanBuildContext{}, "blk.0.", 512) ||
			m.usePrefillAttnKVFusion(&qwen4PlanBuildContext{}, "blk.0.", 512, 512) {
			t.Fatal("fused attention projection selected for a 128-wide rotation")
		}
	})
	t.Run("indexer head layout", func(t *testing.T) {
		other := *cfg
		other.IndexerHeadDim = 192
		m := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true})
		m.config = &other
		if m.usePrefillAttnIndexerQueryFusion(&qwen4PlanBuildContext{}, "blk.0.", 512) {
			t.Fatal("indexer query fusion selected for a non-256-tiling head width")
		}
	})
	t.Run("unsupported KV dtype", func(t *testing.T) {
		m := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true})
		m.kvType = tensor.BF16
		if m.usePrefillAttnKVFusion(&qwen4PlanBuildContext{}, "blk.0.", 512, 512) {
			t.Fatal("key/value fusion selected for an unsupported KV dtype")
		}
	})
}

// TestQwen4PrefillAttentionEpiloguePlan submits a fused query projection
// through the planner glue and checks the recorded wide-F16 GEMM and its
// attention fields.
func TestQwen4PrefillAttentionEpiloguePlan(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("fused attention projection epilogue is gfx1151-only, got %s", arch)
	}
	alloc := func(bytes uint64) *hip.Buffer {
		buf, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, buf.Close()) })
		return buf
	}
	const rows, nIn, nOut = 128, 2048, 8192
	rowBytes, err := tensor.Q8_0.RowBytes(nIn)
	qwen4OK(t, err)
	m := &Qwen4Model{
		ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
			"w": {Buf: alloc(uint64(rowBytes) * nOut), DType: tensor.Q8_0},
		}},
		config: &modelqwen4exp.Config{HiddenSize: nIn, HeadDim: 256, RoPEDim: 64,
			IndexerHeadCount: 4, IndexerHeadDim: 128},
		opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
	}
	x := alloc(uint64(rows*nIn) * 4)
	x16 := alloc(uint64(rows*nIn) * 2)
	out := alloc(uint64(rows*nOut) * 4)
	norm := alloc(256 * 4)
	m.prefill.xF16 = x16
	plan, err := device.NewPlan()
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, plan.Close()) })
	epi := &qwen4AttnProj{
		mode: hip.AttentionProjectionNormRope, normWeight: norm,
		headDim: 256, headStride: 512, rotDim: 64, eps: 1e-6, ropeBase: 1e7,
	}
	qwen4OK(t, m.addQwen4ProjectionsQ8(&qwen4PlanBuildContext{}, plan, x, 0, nIn, rows,
		alloc(uint64(rows*nIn)), alloc(uint64(rows*(nIn/32))*8), false,
		qwen4Projection{name: "w", out: out, width: nOut, attn: epi}))
	ops := plan.Ops()
	var gemms int
	for _, op := range ops {
		if op.Code != opinfo.OpGemm {
			continue
		}
		gemms++
		const f16Act = 0x8000
		if op.Flags&(f16Act|hip.GemmFlagAttnNormRope) != f16Act|hip.GemmFlagAttnNormRope {
			t.Fatalf("fused attention GEMM flags = %#x", op.Flags)
		}
		if op.N[3] != 256 || op.N[4] != 512 || op.N[5] != 64 ||
			op.U[2] != 0 || op.U[3] != 0 || op.Slots[3] != norm.ID() {
			t.Fatalf("fused attention GEMM fields: n=%v u=%v slots=%v", op.N, op.U, op.Slots)
		}
	}
	if gemms != 1 {
		t.Fatalf("gemm ops = %d, want 1", gemms)
	}
}
