//go:build hip && linux

package qwen4exp

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	hiproute "github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestSelectVerifyStreamingPath pins the small-row packed-span route predicate:
// rows 2..16 take every dense projection whose input width satisfies the
// streaming alignment, while a single row and an unaligned width keep their
// existing routes.
func TestSelectVerifyStreamingPath(t *testing.T) {
	for _, tc := range []struct {
		name          string
		dtype         tensor.DType
		rows, in, out int64
		want          bool
	}{
		{"q8_0 hc down", tensor.Q8_0, 4, 8192, 256, true},
		{"q8_0 hc up 256 input", tensor.Q8_0, 4, 256, 8192, true},
		{"q8_0 shared gate", tensor.Q8_0, 4, 2048, 512, true},
		{"q8_0 inject", tensor.Q8_0, 4, 8192, 4, true},
		{"f32 router", tensor.F32, 4, 2048, 256, true},
		{"bf16 narrow beta", tensor.BF16, 4, 2048, 32, true},
		{"q6_k output head", tensor.Q6_K, 4, 2048, 248320, true},
		{"q4_k two rows", tensor.Q4_K, 2, 2048, 8192, true},
		{"q4_k sixteen rows", tensor.Q4_K, 16, 2048, 8192, true},
		{"single row keeps decode route", tensor.Q8_0, 1, 8192, 256, false},
		{"seventeen rows", tensor.Q4_K, 17, 2048, 8192, false},
		{"unaligned q8_0 width", tensor.Q8_0, 4, 128, 512, false},
		{"unaligned f32 width", tensor.F32, 4, 128, 512, false},
		{"unsupported dtype", tensor.IQ3XXS, 4, 2048, 256, false},
		{"zero output", tensor.F32, 4, 2048, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := hiproute.SelectVerifyStreamingPath(tc.dtype, tc.rows, tc.in, tc.out); got != tc.want {
				t.Fatalf("SelectVerifyStreamingPath(%s, %d, %d, %d) = %t, want %t",
					tc.dtype, tc.rows, tc.in, tc.out, got, tc.want)
			}
		})
	}
}

// TestSelectQwen4VerifyRoutePath pins the model wrapper's verify row gate: the
// fast route selects the packed-span streaming path only for all-logits verify
// plans, while the tier-1 model and the explicit opt-out keep the old route.
func TestSelectQwen4VerifyRoutePath(t *testing.T) {
	tier1 := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
		PrefillFastNumerics: true,
	})}
	tier2 := &Qwen4Model{opts: qwen4ModelOpts(core.Options{},
		Qwen4ExpOptions{PrefillFastNumerics: true})}
	disabled := &Qwen4Model{opts: qwen4ModelOpts(core.Options{},
		Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableVerifyStreaming: true}}})}
	cases := []struct {
		name          string
		dtype         tensor.DType
		rows, in, out int64
	}{
		{"q8_0 hc down", tensor.Q8_0, 4, 8192, 256},
		{"q8_0 shared gate", tensor.Q8_0, 4, 2048, 512},
		{"f32 router", tensor.F32, 4, 2048, 256},
		{"bf16 narrow beta", tensor.BF16, 4, 2048, 32},
	}
	bcVerify := &qwen4PlanBuildContext{Mode: prefillAllLogits}
	bcLast := &qwen4PlanBuildContext{Mode: prefillLastLogit}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			if got := tier1.selectQwen4PrefillPath(bcLast, test.dtype, test.rows, test.in, test.out); got != hiproute.PrefillBatchedGemv {
				t.Fatalf("tier-1 verify path = %s, want batched-gemv", got)
			}
			if got := tier2.selectQwen4PrefillPath(bcVerify, test.dtype, test.rows, test.in, test.out); got != hiproute.PrefillStreaming {
				t.Fatalf("verify path = %s, want streaming", got)
			}
			if got := disabled.selectQwen4PrefillPath(bcVerify, test.dtype, test.rows, test.in, test.out); got != hiproute.PrefillBatchedGemv {
				t.Fatalf("disabled verify path = %s, want batched-gemv", got)
			}
		})
	}
	// Wide projections already took the streaming head at small rows; the verify
	// selector must keep that route for the 256-value hyper-connection up weight
	// and the output head.
	for _, test := range []struct {
		name    string
		dtype   tensor.DType
		in, out int64
	}{
		{"q8_0 hc up 256 input", tensor.Q8_0, 256, 8192},
		{"q6_k output head", tensor.Q6_K, 2048, 248320},
		{"q4_k two rows", tensor.Q4_K, 2048, 8192},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := tier2.selectQwen4PrefillPath(bcVerify, test.dtype, 4, test.in, test.out); got != hiproute.PrefillStreaming {
				t.Fatalf("wide verify path = %s, want streaming", got)
			}
		})
	}
	// A non-verify output mode keeps the tier-1 route even with the fast option.
	outside := &Qwen4Model{opts: qwen4ModelOpts(core.Options{},
		Qwen4ExpOptions{PrefillFastNumerics: true})}
	if got := outside.selectQwen4PrefillPath(bcLast, tensor.Q8_0, 4, 8192, 256); got != hiproute.PrefillBatchedGemv {
		t.Fatalf("non-verify small-row path = %s, want batched-gemv", got)
	}
}

// TestQwen4MTPVerifyRouteTable pins the current three-to-four-row verify plan
// route table on the tiny mixed fixture: every dense projection with a
// streaming-aligned input takes the packed-span multi-row head, the router and
// narrow projections leave the scalar batched GEMV, and the routed experts take
// the selected-expert kernels when the fast route is enabled.
func TestQwen4MTPVerifyRouteTable(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	r, err := NewQwen4RuntimeWithOptions(model, 64, core.Options{
		Blocks: 4, BlockSize: 16, PrefillChunk: 8,
		KVType: tensor.F32, KVTypeSet: true,
	}, Qwen4ExpOptions{PrefillFastNumerics: true})
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, r.Close()) })
	plan, err := r.session.prefillPlan(4, prefillAllLogits, 0)
	qwen4OK(t, err)

	names := make(map[uintptr]string, len(r.model.weights))
	for name, w := range r.model.weights {
		names[w.buf.ID()] = name
	}
	leaf := func(name string) string {
		if strings.HasPrefix(name, "blk.") {
			if dot := strings.Index(name[len("blk."):], "."); dot >= 0 {
				return name[len("blk.")+dot+1:]
			}
		}
		return name
	}
	got := make(map[string]map[string]bool)
	info := plan.Ops()
	for _, op := range info {
		route := fmt.Sprintf("%s/%d", op.Name(), op.Route)
		weights := make([]string, 0, len(op.Bufs))
		for slot := range op.Bufs {
			if op.Roles[slot] == opinfo.RoleWeight {
				if name := names[op.Bufs[slot]]; name != "" {
					weights = append(weights, leaf(name))
				}
			}
		}
		if len(weights) == 0 {
			weights = append(weights, "-")
		}
		for _, weight := range weights {
			if got[weight] == nil {
				got[weight] = make(map[string]bool)
			}
			got[weight][route] = true
		}
	}
	want := map[string][]string{
		"-": {
			"hc_read_mix/0", "hc_replicate/0", "hc_scale_silu/0",
			"hc_write_combine/0", "kv_write_batch_paged/3", "moe_reduce_add/0",
			"moe_route_selected/1", "ple_conv_add/0", "ple_dequant/0",
			"ple_gate_mul/0", "qsa_attention/0", "qsa_select/0",
			"recurrent_chunk/0", "rope_batch/1",
		},
		"attn_gate.weight":      {"lm_head/0"},
		"attn_k.weight":         {"lm_head/0"},
		"attn_k_norm.weight":    {"rmsnorm_heads_batch/1"},
		"attn_output.weight":    {"gemv_batch/1"},
		"attn_q.weight":         {"lm_head/0"},
		"attn_q_norm.weight":    {"rmsnorm_heads_batch/1"},
		"attn_qkv.weight":       {"lm_head/0"},
		"attn_v.weight":         {"lm_head/0"},
		"ffn_down_exps.weight":  {"moe_down_selected/5"},
		"ffn_down_shexp.weight": {"lm_head/0"},
		"ffn_gate_exps.weight":  {"moe_gate_up_selected/5"},
		"ffn_gate_inp.weight":   {"lm_head/0"},
		"ffn_gate_shexp.weight": {"gemv_pair/0"},
		"ffn_up_shexp.weight":   {"gemv_pair/0"},
		"hc_attn_down.weight":   {"lm_head/0"},
		"hc_attn_norm.weight":   {"hc_norm/0"},
		"hc_attn_up.weight":     {"gemv_batch/1"},
		"hc_ffn_down.weight":    {"lm_head/0"},
		"hc_ffn_norm.weight":    {"hc_norm/0"},
		"hc_ffn_up.weight":      {"gemv_batch/1"},
		"indexer.k_norm.weight": {"qsa_indexer_write/0"},
		"indexer.k_proj.weight": {"lm_head/0"},
		"indexer.q_norm.weight": {"rmsnorm_heads_batch/1"},
		"indexer.q_proj.weight": {"lm_head/0"},
		"output.weight":         {"lm_head/0"},
		"output_hc_down.weight": {"lm_head/0"},
		"output_hc_norm.weight": {"hc_norm/0"},
		"output_hc_up.weight":   {"gemv_batch/1"},
		"ple_key.weight":        {"lm_head/0"},
		"ple_norm_conv.weight":  {"hc_norm/0"},
		"ple_norm_key.weight":   {"hc_norm/0"},
		"ple_norm_query.weight": {"hc_norm/0"},
		"ple_value.weight":      {"lm_head/0"},
		"ssm_alpha.weight":      {"gemv_pair/0"},
		"ssm_beta.weight":       {"gemv_pair/0"},
		"ssm_out.weight":        {"gemv_batch/1"},
		"token_embd.weight":     {"embedding_batch/1"},
	}
	if got["hc_attn_inject.weight"] != nil || got["hc_ffn_inject.weight"] != nil {
		t.Error("verify route table kept a separate inject projection after the fused norm/inject route")
	}
	keys := make([]string, 0, len(got))
	for key := range got {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	for _, key := range keys {
		var routes []string
		for route := range got[key] {
			routes = append(routes, route)
		}
		slices.Sort(routes)
		wantRoutes, pinned := want[key]
		if !pinned {
			t.Errorf("unpinned verify weight %q routes=%v", key, routes)
			continue
		}
		slices.Sort(wantRoutes)
		if !slices.Equal(routes, wantRoutes) {
			t.Errorf("verify weight %q routes=%v, want %v", key, routes, wantRoutes)
		}
	}
	for key := range want {
		if got[key] == nil {
			t.Errorf("verify weight %q missing, want %v", key, want[key])
		}
	}

	// A row block above five rows keeps the same pair fusion: the launcher
	// switches to the multi-row streaming pair tile that matches the separate
	// LM head arithmetic.
	plan8, err := r.session.prefillPlan(8, prefillAllLogits, 0)
	qwen4OK(t, err)
	got8 := make(map[string]map[string]bool)
	for _, op := range plan8.Ops() {
		route := fmt.Sprintf("%s/%d", op.Name(), op.Route)
		for slot := range op.Bufs {
			if op.Roles[slot] != opinfo.RoleWeight {
				continue
			}
			name := names[op.Bufs[slot]]
			if name == "" {
				continue
			}
			if got8[leaf(name)] == nil {
				got8[leaf(name)] = make(map[string]bool)
			}
			got8[leaf(name)][route] = true
		}
	}
	for _, key := range []string{"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ssm_beta.weight", "ssm_alpha.weight"} {
		if !got8[key]["gemv_pair/0"] {
			t.Errorf("8-row verify weight %q routes=%v, want gemv_pair/0", key, got8[key])
		}
	}
}
