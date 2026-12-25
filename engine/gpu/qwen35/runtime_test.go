//go:build hip && linux

package qwen35

import (
	"context"
	qwen35ref "github.com/yuuka-ai/yuuka/model/qwen35/ref"
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/gguf"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func goldenPrompt(t *testing.T) (*gguf.Reader, *tokenizer.Tokenizer, *modelqwen35.Model, []int32) {
	t.Helper()
	path := os.Getenv("YUUKA_TEST_MODEL")
	if path == "" {
		t.Skip("YUUKA_TEST_MODEL is not set")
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
	ids, err := tok.Encode("The capital of France is")
	if err != nil {
		t.Fatal(err)
	}
	return reader, tok, model, ids
}

func TestGPUMatchesCPU(t *testing.T) {
	_, _, model, prompt := goldenPrompt(t)
	rt, err := New(model, 64)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	defer rt.Close()

	// CPU reference logits.
	cpuState, err := qwen35ref.NewState(model.Config, 64)
	if err != nil {
		t.Fatal(err)
	}
	cpuLogits, err := qwen35ref.Forward(model, prompt, cpuState)
	if err != nil {
		t.Fatal(err)
	}
	gpuLogits, err := rt.Forward(prompt)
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
	if maxDiff > 5.0 {
		t.Fatalf("GPU/CPU logits diverge: max abs diff %.3f", maxDiff)
	}
	cpuTop := argmax(cpuLogits)
	gpuTop := argmax(gpuLogits)
	if cpuTop != gpuTop {
		t.Fatalf("first token differs: cpu=%d gpu=%d (max logit diff %.3f)", cpuTop, gpuTop, maxDiff)
	}
	t.Logf("first step max logit diff %.6g", maxDiff)

	// Generate greedily on both paths.
	cpuTokens := make([]int32, 0, 6)
	gpuTokens := make([]int32, 0, 6)
	cpuLogitsCopy := append([]float32(nil), cpuLogits...)
	for i := 0; i < 6; i++ {
		cpuToken := argmax(cpuLogitsCopy)
		cpuTokens = append(cpuTokens, cpuToken)
		gpuToken := argmax(gpuLogits)
		gpuTokens = append(gpuTokens, gpuToken)
		if i+1 < 6 {
			cpuLogitsCopy, err = qwen35ref.Step(model, cpuToken, cpuState)
			if err != nil {
				t.Fatal(err)
			}
			gpuLogits, err = rt.Step(gpuToken)
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	want := []int32{11751, 13, 198, 32, 13, 2912}
	if !reflect.DeepEqual(cpuTokens, want) {
		t.Fatalf("CPU tokens %v, want %v", cpuTokens, want)
	}
	if !reflect.DeepEqual(gpuTokens, want) {
		t.Fatalf("GPU tokens %v, want %v", gpuTokens, want)
	}
}

// TestGPUDecodePathMatchesCPU exercises the single-token decode graph for every
// prompt token instead of the chunked prefill path used by TestGPUMatchesCPU.
// This is the path behind the recorded 4.58e-5 first-step logit difference.
func TestGPUDecodePathMatchesCPU(t *testing.T) {
	_, _, model, prompt := goldenPrompt(t)
	rt, err := New(model, 64)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	defer rt.Close()
	cpuState, err := qwen35ref.NewState(model.Config, 64)
	if err != nil {
		t.Fatal(err)
	}
	if err := rt.Reset(); err != nil {
		t.Fatal(err)
	}
	var cpuLogits, gpuLogits []float32
	for _, token := range prompt {
		cpuLogits, err = qwen35ref.Step(model, token, cpuState)
		if err != nil {
			t.Fatal(err)
		}
		gpuLogits, err = rt.Step(token)
		if err != nil {
			t.Fatal(err)
		}
	}
	maxDiff := 0.0
	for i := range cpuLogits {
		maxDiff = math.Max(maxDiff, math.Abs(float64(cpuLogits[i]-gpuLogits[i])))
	}
	if maxDiff > 1e-3 {
		t.Fatalf("decode-path logits differ by %.6g", maxDiff)
	}
	if argmax(cpuLogits) != argmax(gpuLogits) {
		t.Fatalf("decode-path top-1 differs: cpu=%d gpu=%d", argmax(cpuLogits), argmax(gpuLogits))
	}
	t.Logf("decode-path first-step max logit diff %.6g", maxDiff)
}

func TestGPUReset(t *testing.T) {
	_, _, model, prompt := goldenPrompt(t)
	rt, err := New(model, 32)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	defer rt.Close()
	first, err := rt.Forward(prompt)
	if err != nil {
		t.Fatal(err)
	}
	firstToken := argmax(first)
	if err := rt.Reset(); err != nil {
		t.Fatal(err)
	}
	second, err := rt.Forward(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if argmax(second) != firstToken {
		t.Fatalf("reset changed output: %d vs %d", firstToken, argmax(second))
	}
}

// argmax is the shared engine helper under the name the GPU tests use.
func argmax(values []float32) int32 { return engine.Argmax(values) }

func TestGPUGoldenPrompts(t *testing.T) {
	_, tok, model, _ := goldenPrompt(t)
	rt, err := New(model, 64)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	defer rt.Close()
	cases := []struct {
		prompt string
		want   []int32
	}{
		{"The capital of France is", []int32{11751, 13, 198, 32, 13, 2912}},
		{"1+1=", []int32{17, 3709, 17, 10, 17, 28}},
		{"Once upon a time", []int32{11, 303, 264, 1814, 2400, 314}},
	}
	for _, tc := range cases {
		if err := rt.Reset(); err != nil {
			t.Fatal(err)
		}
		ids, err := tok.Encode(tc.prompt)
		if err != nil {
			t.Fatal(err)
		}
		logits, err := rt.Forward(ids)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]int32, 0, len(tc.want))
		for i := 0; i < len(tc.want); i++ {
			token := argmax(logits)
			got = append(got, token)
			if i+1 < len(tc.want) {
				logits, err = rt.Step(token)
				if err != nil {
					t.Fatal(err)
				}
			}
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("%q: tokens %v, want %v", tc.prompt, got, tc.want)
		}
	}
}

func TestGPULayerTraceMatchesCPU(t *testing.T) {
	_, _, model, prompt := goldenPrompt(t)
	rt, err := New(model, 64)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	defer rt.Close()
	cpuState, err := qwen35ref.NewState(model.Config, 64)
	if err != nil {
		t.Fatal(err)
	}
	cpuTraces := make(map[int][]float32)
	if _, err := qwen35ref.ForwardTrace(model, prompt, cpuState, func(layer int, x []float32) {
		cpuTraces[layer] = append([]float32(nil), x...)
	}); err != nil {
		t.Fatal(err)
	}
	_, gpuTraces, err := rt.ForwardTrace(prompt)
	if err != nil {
		t.Fatal(err)
	}
	worstLayer := -1
	worstDiff := 0.0
	for layer := range model.Config.BlockCount {
		want := cpuTraces[layer]
		got := gpuTraces[layer]
		maxDiff := 0.0
		for i := range want {
			diff := math.Abs(float64(want[i] - got[i]))
			if diff > maxDiff {
				maxDiff = diff
			}
		}
		if maxDiff > worstDiff {
			worstDiff = maxDiff
			worstLayer = layer
		}
		if maxDiff > 0.1 {
			t.Fatalf("layer %d hidden state differs by %.6g", layer, maxDiff)
		}
	}
	t.Logf("worst layer %d max abs hidden diff %.6g", worstLayer, worstDiff)
}

func TestGPURealModelKVFormats(t *testing.T) {
	_, _, model, prompt := goldenPrompt(t)
	run := func(kvType tensor.DType) ([]int32, []float32) {
		rt, err := NewWithKVType(model, 64, kvType)
		if err != nil {
			t.Skipf("HIP runtime unavailable: %v", err)
		}
		defer rt.Close()
		logits, err := rt.Forward(prompt)
		if err != nil {
			t.Fatal(err)
		}
		tokens := make([]int32, 0, 6)
		for i := 0; i < 6; i++ {
			token := argmax(logits)
			tokens = append(tokens, token)
			if i+1 < 6 {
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
		{tensor.F16, 0.05},
		{tensor.Q8_0, 0.5},
	} {
		tokens, logits := run(tc.dtype)
		if !reflect.DeepEqual(tokens, baseTokens) {
			t.Fatalf("%s tokens %v, want %v", tc.dtype, tokens, baseTokens)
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

func TestGPURealModelSpeculativeMatchesGreedy(t *testing.T) {
	_, tok, model, _ := goldenPrompt(t)
	rt, err := New(model, 128)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	defer rt.Close()
	runner, err := engine.NewWithRuntime(rt, tok, nil)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog.")
	if err != nil {
		t.Fatal(err)
	}
	baseline, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
		MaxTokens: 24,
		IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	speculative, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
		MaxTokens: 24,
		IgnoreEOS: true,
		Speculative: &engine.SpeculativeOptions{
			MaxDraft: 4,
			MinMatch: 2,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(speculative.Tokens, baseline.Tokens) {
		t.Fatalf("speculative tokens %v, want %v", speculative.Tokens, baseline.Tokens)
	}
	t.Logf("baseline decode %.3fs, speculative decode %.3fs, draft=%d accepted=%d",
		baseline.DecodeTime.Seconds(), speculative.DecodeTime.Seconds(),
		speculative.DraftTokens, speculative.AcceptedDraft)
}
