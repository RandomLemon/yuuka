package ref

import (
	"bytes"
	"encoding/binary"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"testing"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
)

func buildLlamaReference(t *testing.T) string {
	t.Helper()
	root := os.Getenv("YUUKA_TEST_LLAMA_ROOT")
	if root == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Fatal(err)
		}
		root = filepath.Join(home, "strix-llama.cpp")
	}
	lib := filepath.Join(root, "build", "bin")
	out := filepath.Join(t.TempDir(), "llama_reference")
	compile := exec.CommandContext(t.Context(), "c++", "-std=c++17", "-O3", "-march=native", "-fopenmp", "-ffp-contract=off",
		"-I"+filepath.Join(root, "include"), "-I"+filepath.Join(root, "ggml", "include"),
		"testdata/llama_reference.cpp", filepath.Join(lib, "libllama.so"),
		filepath.Join(lib, "libggml-base.so"), "-Wl,-rpath,"+lib, "-o", out)
	if msg, err := compile.CombinedOutput(); err != nil {
		t.Fatalf("compile strix-llama.cpp oracle: %v\n%s", err, msg)
	}
	return out
}

func llamaReference(t *testing.T, oracle, path, mode string, tokens []int32, layerWidth int) *bytes.Reader {
	t.Helper()
	args := []string{path, strconv.Itoa(min(runtime.GOMAXPROCS(0), 16)), strconv.Itoa(layerWidth), mode}
	for _, id := range tokens {
		args = append(args, strconv.FormatInt(int64(id), 10))
	}
	cmd := exec.CommandContext(t.Context(), oracle, args...)
	data, err := cmd.Output()
	if err != nil {
		if exit, ok := err.(*exec.ExitError); ok {
			t.Fatalf("strix-llama.cpp oracle: %v\n%s", err, exit.Stderr)
		}
		t.Fatal(err)
	}
	return bytes.NewReader(data)
}

func referenceVector(t *testing.T, r *bytes.Reader, size int) []float32 {
	t.Helper()
	var n uint32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil || int(n) != size {
		t.Fatalf("oracle vector size %d, want %d: %v", n, size, err)
	}
	data := make([]float32, size)
	if err := binary.Read(r, binary.LittleEndian, data); err != nil {
		t.Fatal(err)
	}
	return data
}

func vectorError(t *testing.T, got, want []float32) (maxAbs, relativeRMS float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("trace vector length %d, want %d", len(got), len(want))
	}
	var sum, power float64
	for i, v := range got {
		ref := float64(want[i])
		diff := math.Abs(float64(v) - ref)
		if math.IsNaN(diff) || math.IsInf(diff, 0) {
			t.Fatalf("nonfinite comparison at %d: %g versus %g", i, v, want[i])
		}
		sum += diff * diff
		power += ref * ref
		maxAbs = max(maxAbs, diff)
	}
	if power == 0 {
		t.Fatal("oracle trace has zero energy")
	}
	return maxAbs, math.Sqrt(sum / power)
}

func TestRealQwen4ExpCPUAlignment(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to run the strix-llama.cpp CPU comparison")
	}
	if testing.Short() {
		t.Skip("skipping real-model CPU alignment in -short mode")
	}
	m, err := qwen4exp.Load(openModel(t, path))
	if err != nil {
		t.Fatal(err)
	}
	tokens := []int32{248044, 9707, 1917}
	oracle := buildLlamaReference(t)
	st, err := NewState(m.Config, 64)
	if err != nil {
		t.Fatal(err)
	}
	residuals := make([][]float32, len(m.Layers))
	logits, err := ForwardTrace(m, tokens, st, Trace{Layer: func(pos, layer int, residual []float32) {
		if pos == len(tokens)-1 {
			residuals[layer] = slices.Clone(residual)
		}
	}})
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"native", "fp32"} {
		t.Run(mode, func(t *testing.T) {
			ref := llamaReference(t, oracle, path, mode, tokens, int(m.Config.HCWidth()))
			want := referenceVector(t, ref, len(logits))
			layers := make([]float64, len(residuals))
			for i, residual := range residuals {
				_, layers[i] = vectorError(t, residual, referenceVector(t, ref, int(m.Config.HCWidth())))
			}
			if ref.Len() != 0 {
				t.Fatalf("unexpected %d trailing oracle bytes", ref.Len())
			}
			maxAbs, rms := vectorError(t, logits, want)
			top, wantTop := slices.Index(logits, slices.Max(logits)), slices.Index(want, slices.Max(want))
			t.Logf("raw IDs %v, F16 KV, top-1 %d / %d, max logit delta %.6g, relative RMS %.6g, max layer relative RMS %.6g",
				tokens, top, wantTop, maxAbs, rms, slices.Max(layers))
			t.Logf("relative RMS by layer: %.4g", layers)
			if top != wantTop {
				t.Errorf("top-1 mismatch: got %d, reference %d", top, wantTop)
			}
			// Native GGML rounds activations for packed-weight dot products.
			// The FP32 control removes that difference before checking the graph.
			if mode == "fp32" && (maxAbs > tolerances.Qwen4LogitMaxAbs || rms > tolerances.Qwen4LogitRMS || slices.Max(layers) > tolerances.Qwen4LayerMaxAbs) {
				t.Error("FP32 control exceeded logit or layer residual tolerance")
			}
		})
	}
}
