//go:build hip && linux

package qwen35

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
	qwen35ref "github.com/yuuka-ai/yuuka/model/qwen35/ref"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
)

// tinyMoEFixture writes the F32 tiny qwen35moe model, which exercises the
// router, the routed expert projections, and the shared expert through the same
// planner path as a real MoE GGUF.
func tinyMoEFixture(t *testing.T) (*gguf.Reader, *modelqwen35.Model, *tokenizer.Tokenizer) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny-qwen35moe.gguf")
	if err := fixture.WriteTinyQwen35MoE(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	model, err := modelqwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	return reader, model, tok
}

// TestTinyGPUMoEMatchesCPU checks the decode graph of an MoE model end to end:
// routing, the selected-expert kernels, the shared expert, and the residual
// accumulation must reproduce the CPU reference logits, before and after a
// reset that rebuilds the plan from scratch.
func TestTinyGPUMoEMatchesCPU(t *testing.T) {
	const capacity = 16
	_, model, tok := tinyMoEFixture(t)
	ids, err := tok.Encode("Hello")
	if err != nil {
		t.Fatal(err)
	}
	cpuState, err := qwen35ref.NewState(model.Config, capacity)
	if err != nil {
		t.Fatal(err)
	}
	cpuLogits, err := qwen35ref.Forward(model, ids, cpuState)
	if err != nil {
		t.Fatal(err)
	}

	qwen35RequireHIP(t)
	rt, err := New(model, capacity)
	qwen35OK(t, err)
	defer rt.Close()

	for pass := range 2 {
		if pass > 0 {
			if err := rt.Reset(); err != nil {
				t.Fatal(err)
			}
		}
		got, err := rt.Forward(ids)
		if err != nil {
			t.Fatalf("pass %d: %v", pass, err)
		}
		diff := gputest.MaxDiff(cpuLogits, got)
		if gputest.Top1(cpuLogits) != gputest.Top1(got) {
			t.Fatalf("pass %d: top-1 token differs: cpu %d gpu %d (max diff %.6g)",
				pass, gputest.Top1(cpuLogits), gputest.Top1(got), diff)
		}
		if diff > tolerances.Qwen35LogitMaxAbs {
			t.Fatalf("pass %d: max logit diff %.6g exceeds 2e-3", pass, diff)
		}
	}

	// The selected-expert fallback must also match the CPU reference when the
	// comparison advances through the session Step path after a reset and a
	// fresh prefill, not only through the batched Forward entry point.
	if err := rt.Reset(); err != nil {
		t.Fatal(err)
	}
	cpuState, err = qwen35ref.NewState(model.Config, capacity)
	if err != nil {
		t.Fatal(err)
	}
	cpuLogits, err = qwen35ref.Forward(model, ids, cpuState)
	if err != nil {
		t.Fatal(err)
	}
	got, err := rt.Forward(ids)
	if err != nil {
		t.Fatal(err)
	}
	for step := range 4 {
		if gputest.Top1(cpuLogits) != gputest.Top1(got) {
			t.Fatalf("step %d: top-1 token differs: cpu %d gpu %d", step,
				gputest.Top1(cpuLogits), gputest.Top1(got))
		}
		token := int32(gputest.Top1(got))
		got, err = rt.Step(token)
		if err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		cpuLogits, err = qwen35ref.Step(model, token, cpuState)
		if err != nil {
			t.Fatalf("step %d cpu: %v", step, err)
		}
		diff := gputest.MaxDiff(cpuLogits, got)
		if gputest.Top1(cpuLogits) != gputest.Top1(got) {
			t.Fatalf("step %d: top-1 token differs: cpu %d gpu %d (max diff %.6g)",
				step, gputest.Top1(cpuLogits), gputest.Top1(got), diff)
		}
		if diff > tolerances.Qwen35LogitMaxAbs {
			t.Fatalf("step %d: max logit diff %.6g exceeds 2e-3", step, diff)
		}
	}
}

// TestTinyGPUChunkedPrefillMoEMatchesCPU checks the grouped expert prefill path,
// including a partial final chunk, for chunk sizes that select the batched GEMV
// and WMMA routes for the router projection.
func TestTinyGPUChunkedPrefillMoEMatchesCPU(t *testing.T) {
	_, model, tok := tinyMoEFixture(t)
	ids, err := tok.Encode(strings.Repeat("Hello world. ", 8))
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < 40 {
		ids = append(ids, make([]int32, 40-len(ids))...)
	}
	ids = ids[:40]
	capacity := len(ids) + 8
	cpuState, err := qwen35ref.NewState(model.Config, capacity)
	if err != nil {
		t.Fatal(err)
	}
	cpuLogits, err := qwen35ref.Forward(model, ids, cpuState)
	if err != nil {
		t.Fatal(err)
	}

	qwen35RequireHIP(t)
	rt, err := New(model, capacity)
	qwen35OK(t, err)
	defer rt.Close()
	for _, chunk := range []int{3, 8} {
		if err := rt.SetPrefillChunk(chunk); err != nil {
			t.Fatalf("chunk %d: %v", chunk, err)
		}
		if err := rt.Reset(); err != nil {
			t.Fatal(err)
		}
		got, err := rt.Forward(ids)
		if err != nil {
			t.Fatalf("chunk %d: %v", chunk, err)
		}
		diff := gputest.MaxDiff(cpuLogits, got)
		if gputest.Top1(cpuLogits) != gputest.Top1(got) {
			t.Fatalf("chunk %d: top-1 token differs: cpu %d gpu %d (max diff %.6g)",
				chunk, gputest.Top1(cpuLogits), gputest.Top1(got), diff)
		}
		if diff > tolerances.Qwen35LogitMaxAbs {
			t.Fatalf("chunk %d: max logit diff %.6g exceeds 2e-3", chunk, diff)
		}
	}
}
