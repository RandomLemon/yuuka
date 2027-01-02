//go:build hip && linux

package qwen35

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
	qwen35ref "github.com/yuuka-ai/yuuka/model/qwen35/ref"
	"math"
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
)

func TestTinyGPUMatchesCPU(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-modelqwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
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
	ids, err := tok.Encode("Hello")
	if err != nil {
		t.Fatal(err)
	}

	cpuState, err := qwen35ref.NewState(model.Config, 16)
	if err != nil {
		t.Fatal(err)
	}
	cpuLogits, err := qwen35ref.Forward(model, ids, cpuState)
	if err != nil {
		t.Fatal(err)
	}

	qwen35RequireHIP(t)
	rt, err := New(model, 16)
	qwen35OK(t, err)
	defer rt.Close()
	gpuLogits, err := rt.Forward(ids)
	if err != nil {
		t.Fatal(err)
	}
	maxDiff := 0.0
	for i := range cpuLogits {
		diff := math.Abs(float64(cpuLogits[i] - gpuLogits[i]))
		if diff > maxDiff {
			maxDiff = diff
		}
	}
	if maxDiff > tolerances.Qwen35TinyLogitMaxAbs {
		t.Fatalf("tiny fixture GPU/CPU max abs diff %.6g", maxDiff)
	}
	if gputest.Argmax(cpuLogits) != gputest.Argmax(gpuLogits) {
		t.Fatalf("tiny fixture top-1 differs: cpu=%d gpu=%d",
			gputest.Argmax(cpuLogits), gputest.Argmax(gpuLogits))
	}

	if err := rt.Reset(); err != nil {
		t.Fatal(err)
	}
	again, err := rt.Forward(ids)
	if err != nil {
		t.Fatal(err)
	}
	if gputest.Argmax(again) != gputest.Argmax(gpuLogits) {
		t.Fatal("tiny fixture GPU reset changed the top-1 token")
	}
}

func TestTinyGPUKVFormats(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-modelqwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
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
	ids, err := tok.Encode("Hello")
	if err != nil {
		t.Fatal(err)
	}
	run := func(format tensor.DType) ([]int32, []float32) {
		qwen35RequireHIP(t)
		rt, err := NewWithKVType(model, 16, format)
		qwen35OK(t, err)
		defer rt.Close()
		logits, err := rt.Forward(ids)
		if err != nil {
			t.Fatal(err)
		}
		tokens := make([]int32, 0, 4)
		for range 4 {
			token := gputest.Argmax(logits)
			tokens = append(tokens, token)
			if len(tokens) < 4 {
				logits, err = rt.Step(token)
				if err != nil {
					t.Fatal(err)
				}
			}
		}
		return tokens, append([]float32(nil), logits...)
	}
	baseTokens, baseLogits := run(tensor.F32)
	for _, tc := range []struct {
		dtype tensor.DType
		tol   float64
	}{
		{tensor.F16, 1e-2},
		{tensor.Q8_0, 0.15},
	} {
		tokens, logits := run(tc.dtype)
		for i := range baseTokens {
			if tokens[i] != baseTokens[i] {
				t.Fatalf("%s token %d: got %v want %v", tc.dtype, i, tokens, baseTokens)
			}
		}
		maxDiff := 0.0
		for i := range baseLogits {
			diff := math.Abs(float64(logits[i] - baseLogits[i]))
			if diff > maxDiff {
				maxDiff = diff
			}
		}
		if maxDiff > tc.tol {
			t.Fatalf("%s logits differ from F32 by %.6g, tolerance %.6g",
				tc.dtype, maxDiff, tc.tol)
		}
		t.Logf("%s max logit diff %.6g", tc.dtype, maxDiff)
	}
}

func TestTinyGPULayerTrace(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-modelqwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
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
	ids, err := tok.Encode("Hello")
	if err != nil {
		t.Fatal(err)
	}
	cpuState, err := qwen35ref.NewState(model.Config, 16)
	if err != nil {
		t.Fatal(err)
	}
	cpuTraces := make(map[int][]float32)
	if _, err := qwen35ref.ForwardTrace(model, ids, cpuState, func(layer int, x []float32) {
		cpuTraces[layer] = append([]float32(nil), x...)
	}); err != nil {
		t.Fatal(err)
	}
	qwen35RequireHIP(t)
	rt, err := New(model, 16)
	qwen35OK(t, err)
	defer rt.Close()
	_, gpuTraces, err := rt.ForwardTrace(ids)
	if err != nil {
		t.Fatal(err)
	}
	if len(gpuTraces) != model.Config.BlockCount {
		t.Fatalf("GPU trace count %d, want %d", len(gpuTraces), model.Config.BlockCount)
	}
	for layer := range model.Config.BlockCount {
		want := cpuTraces[layer]
		got := gpuTraces[layer]
		if len(want) != len(got) {
			t.Fatalf("layer %d length %d vs %d", layer, len(got), len(want))
		}
		maxDiff := 0.0
		for i := range want {
			diff := math.Abs(float64(want[i] - got[i]))
			if diff > maxDiff {
				maxDiff = diff
			}
		}
		if maxDiff > tolerances.Qwen35TinyLogitMaxAbs {
			t.Fatalf("layer %d hidden state differs by %.6g", layer, maxDiff)
		}
		t.Logf("layer %d max abs diff %.6g", layer, maxDiff)
	}
}
