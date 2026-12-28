//go:build hip && linux

package qwen35

import (
	"fmt"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// TestGPUAttentionPathsAgree compares identical full-model prompts across the
// three prefill attention kernels: the tiled kernel (forced), the FP16 MMA
// kernel (default), and the legacy rocBLAS path. The KV pool is F16 so every
// arm reads the same stored values, and only the kernel changes.
func TestGPUAttentionPathsAgree(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_MODEL")
	if path == "" {
		t.Skip("YUUKA_TEST_MODEL unset")
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	model, err := modelqwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	// A 64-token prompt is the shortest chunk the FP16 MMA kernel accepts, and
	// it stays on the FP16 prefill route. The long prompt switches the prefill
	// GEMMs to the int8 Q8_1 route, which lands the two arms on different
	// activation grid points.
	n := 64
	repetitions := 7
	gate := 0.05
	if os.Getenv("YUUKA_TEST_ATTENTION_LONG") == "1" {
		n = 2048
		repetitions = 450
		gate = 0.3
	}
	// The 8:1 F16 MMA route can flip a near-tie MoE expert selection even when
	// the attention output is within the native bound; the approved contract
	// keeps the top-1 token and greedy continuation and uses the MoE route
	// envelope recorded in moe_real_test.go.
	if model.Config.IsMoE() {
		gate = moeAttentionRouteLogitTolerance
	}
	ids, err := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", repetitions))
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < n {
		t.Skipf("only %d tokens, need %d", len(ids), n)
	}
	ids = ids[:n]
	capacity := n + 64
	type arm struct {
		name  string
		opts  core.Options
		route Qwen35Options
		// mma and blas report the dispatch flag the model resolved to.
		mma  bool
		blas bool
	}
	arms := []arm{
		{name: "tiled", opts: core.Options{KVType: tensor.F16, KVTypeSet: true}, route: Qwen35Options{ForceTiledAttention: true}},
		{name: "mma", opts: core.Options{KVType: tensor.F16, KVTypeSet: true}, mma: true},
		{name: "blas", opts: core.Options{KVType: tensor.F16, KVTypeSet: true}, route: Qwen35Options{LegacyBlasAttention: true}, blas: true},
	}
	logits := make(map[string][]float32, len(arms))
	for _, a := range arms {
		rt, err := newRuntime(model, capacity, a.opts, a.route)
		if err != nil {
			t.Fatal(err)
		}
		if err := rt.SetPrefillChunk(512); err != nil {
			rt.Close()
			t.Fatal(err)
		}
		if got, want := rt.model.attentionBlasEnabled, a.blas; got != want {
			rt.Close()
			t.Fatalf("%s: BLAS attention enabled=%v, want %v", a.name, got, want)
		}
		got, err := rt.Forward(ids)
		rt.Close()
		if err != nil {
			t.Fatalf("%s: %v", a.name, err)
		}
		logits[a.name] = got
	}
	baseline := logits["tiled"]
	for _, a := range arms[1:] {
		got := logits[a.name]
		var maxDiff float64
		for i, v := range got {
			delta := math.Abs(float64(v - baseline[i]))
			if delta > maxDiff {
				maxDiff = delta
			}
		}
		t.Logf("model %s attention vs tiled: top1=%d/%d max_diff=%.6g", a.name,
			gputest.Top1(got), gputest.Top1(baseline), maxDiff)
		// The arms share everything but the attention kernel. The short-prompt
		// gate matches the tolerance the KV-format test uses; the long-prompt
		// gate matches the Q8_1 route's measured sensitivity, which moves logits
		// by the same amount as changing the KV storage format on one kernel.
		// The measurements are recorded in docs/benchmarks/qwen3.5_4b.md.
		if gputest.Top1(got) != gputest.Top1(baseline) || maxDiff > gate {
			t.Fatalf("%s attention exceeds the %g model-level logit gate (%.6g)",
				a.name, gate, maxDiff)
		}
	}
}

func TestGPULongSplitAttentionMatchesDirect(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_MODEL")
	if path == "" {
		t.Skip("YUUKA_TEST_MODEL unset")
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	model, err := modelqwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	type splitCase struct{ length, chunk int }
	cases := []splitCase{
		{8192, 2048},
	}
	prompts := []string{"The quick brown fox jumps over the lazy dog. "}
	capacity := 8192 + 16
	if os.Getenv("YUUKA_TEST_ATTENTION_LONG") == "1" {
		cases = append(cases, splitCase{7744, 512}, splitCase{14849, 1024}, splitCase{16384, 2048})
		prompts = append(prompts, "The only global variable sets the program's default concurrency limit. A second workload starts on Tuesday at six o'clock. ")
		capacity = 16384 + 16
	}
	type formatCase struct {
		dtype tensor.DType
		cases []splitCase
	}
	formats := []formatCase{{tensor.F16, cases}}
	if os.Getenv("YUUKA_TEST_ATTENTION_LONG") == "1" {
		aligned := []splitCase{{8192, 512}, {16384, 512}}
		formats = append(formats, formatCase{tensor.F32, aligned}, formatCase{tensor.Q8_0, aligned})
	}
	for _, format := range formats {
		t.Run(format.dtype.String(), func(t *testing.T) {
			rt, err := NewWithKVType(model, capacity, format.dtype)
			if err != nil {
				t.Fatal(err)
			}
			defer rt.Close()
			for i, text := range prompts {
				ids, err := tok.Encode(strings.Repeat(text, 2000))
				if err != nil {
					t.Fatal(err)
				}
				for _, tc := range format.cases {
					t.Run(fmt.Sprintf("prompt%d/length%d/chunk%d", i, tc.length, tc.chunk), func(t *testing.T) {
						if len(ids) < tc.length {
							t.Fatalf("prompt has %d tokens, want %d", len(ids), tc.length)
						}
						if err := rt.SetPrefillChunk(tc.chunk); err != nil {
							t.Fatal(err)
						}
						checkGPULongSplitAttention(t, rt, ids[:tc.length])
					})
				}
			}
		})
	}
}

func checkGPULongSplitAttention(t *testing.T, rt *Runtime, ids []int32) {
	t.Helper()
	m := rt.model
	scratch := m.prefill.attentionSplit
	if scratch == nil {
		t.Skip("model or device does not select the gfx1151 split route")
	}
	defer func() {
		m.prefill.attentionSplit = scratch
		m.prefillGen++
	}()
	run := func(split bool) [][]float32 {
		t.Helper()
		if err := rt.session.Reset(); err != nil {
			t.Fatal(err)
		}
		m.prefill.attentionSplit = nil
		if split {
			m.prefill.attentionSplit = scratch
		}
		m.prefillGen++
		return prefillAndGreedyLogits(t, rt, ids)
	}
	want := run(false)
	checkAttentionLogits(t, run(true), want, 0.30)
}

func prefillAndGreedyLogits(t *testing.T, rt *Runtime, ids []int32) [][]float32 {
	t.Helper()
	logits, err := rt.session.Prefill(ids, true)
	if err != nil {
		t.Fatal(err)
	}
	result := [][]float32{append([]float32(nil), logits...)}
	for range 3 {
		logits, err = rt.session.Decode(int32(gputest.Top1(logits)))
		if err != nil {
			t.Fatal(err)
		}
		result = append(result, append([]float32(nil), logits...))
	}
	return result
}

func checkAttentionLogits(t *testing.T, got, want [][]float32, tolerance float64) {
	t.Helper()
	for step := range want {
		var maxDiff float64
		for i, v := range got[step] {
			maxDiff = math.Max(maxDiff, math.Abs(float64(v-want[step][i])))
		}
		if math.IsNaN(maxDiff) || maxDiff > tolerance || gputest.Top1(got[step]) != gputest.Top1(want[step]) {
			t.Fatalf("step %d: max logit diff %.6g, top-1 %d vs %d",
				step, maxDiff, gputest.Top1(got[step]), gputest.Top1(want[step]))
		}
		t.Logf("step %d: max logit diff %.6g, top-1 %d", step, maxDiff, gputest.Top1(got[step]))
	}
}

// TestGPUQ8AttentionPathsAgree compares paged readers within one KV format.
func TestGPUQ8AttentionPathsAgree(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_MODEL")
	if path == "" {
		t.Skip("YUUKA_TEST_MODEL unset")
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	model, err := modelqwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	const promptA = "The quick brown fox jumps over the lazy dog. "
	const promptB = "The only global variable sets the program's default concurrency limit. A second workload starts on Tuesday at six o'clock. "
	type attentionCase struct {
		name, prompt  string
		length, chunk int
		tolerance     float64
	}
	cases := []attentionCase{{"short-tiled", promptA, 64, 64, 0.05}}
	if os.Getenv("YUUKA_TEST_ATTENTION_LONG") == "1" {
		for _, chunk := range []int{512, 1024, 2048} {
			cases = append(cases,
				attentionCase{fmt.Sprintf("8192-A-%d", chunk), promptA, 8192, chunk, 0.30},
				attentionCase{fmt.Sprintf("8192-B-%d", chunk), promptB, 8192, chunk, 0.30})
		}
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ids, err := tok.Encode(strings.Repeat(tc.prompt, tc.length/8+2))
			if err != nil {
				t.Fatal(err)
			}
			if len(ids) < tc.length {
				t.Fatalf("prompt has %d tokens, want %d", len(ids), tc.length)
			}
			run := func(forceTiled bool) [][]float32 {
				t.Helper()
				rt, err := newRuntime(model, tc.length+16, core.Options{
					KVType: tensor.Q8_0, KVTypeSet: true,
				}, Qwen35Options{ForceTiledAttention: forceTiled})
				if err != nil {
					t.Fatal(err)
				}
				defer rt.Close()
				if err := rt.SetPrefillChunk(tc.chunk); err != nil {
					t.Fatal(err)
				}
				return prefillAndGreedyLogits(t, rt, ids[:tc.length])
			}
			want := run(true)
			checkAttentionLogits(t, run(false), want, tc.tolerance)
		})
	}
}
