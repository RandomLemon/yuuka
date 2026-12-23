//go:build hip && linux

package gpu

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

const (
	qwen4RealSteps      = 16
	qwen4SharedCapacity = 2080
)

// loadProfileTokens reads need little-endian int32 tokens from a profile file.
func loadProfileTokens(path string, need int) ([]int32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read profile tokens %q: %w", path, err)
	}
	if len(data)%4 != 0 || len(data)/4 < need {
		return nil, fmt.Errorf("profile token file %q has %d bytes, need at least %d aligned bytes", path, len(data), 4*need)
	}
	tokens := make([]int32, need)
	if err := binary.Read(bytes.NewReader(data[:4*need]), binary.LittleEndian, tokens); err != nil {
		return nil, fmt.Errorf("decode profile tokens %q: %w", path, err)
	}
	return tokens, nil
}

func TestRealQwen4ExpGPUPackedHCDown(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if testing.Short() || path == "" || os.Getenv("YUUKA_TEST_QWEN4_PACKED_HC_DOWN") != "1" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL and YUUKA_TEST_QWEN4_PACKED_HC_DOWN=1 for packed HC down parity")
	}
	if qwen4PrefillRowCap < qwen4HCFusionMinRows {
		t.Skipf("prefill row cap %d keeps the packed HC down route disabled", qwen4PrefillRowCap)
	}
	qwen4RequireHIP(t)
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	const capacity = 1071
	openStart := time.Now()
	// The packed HC down route rides the fused hyper-connection mix, which is a
	// tier-2 route, so the gate opts into tier 2 explicitly.
	r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity,
		Options{PrefillChunk: 512}, Qwen4ExpOptions{PrefillFastNumerics: true})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	m := r.model
	usage := m.MemoryUsage()
	allocs := m.Allocations()
	packedIDs := make(map[uintptr]bool, len(m.packedHCDown))
	for _, packed := range m.packedHCDown {
		packedIDs[packed.ID()] = true
	}
	wantBytes := uint64(len(packedIDs) * packedHCDownInput * packedHCDownOutput * 2)
	if !m.opts.PackedHCDown || wantBytes == 0 || usage.PackedHCDownBytes != wantBytes {
		t.Fatalf("packed HC down resident bytes %d, want %d", usage.PackedHCDownBytes, wantBytes)
	}
	t.Logf("packed HC down opened in %s, %d weights, %d packed bytes", time.Since(openStart).Round(time.Millisecond), len(packedIDs), wantBytes)
	forward := func(tokens []int32, enabled bool) []float32 {
		t.Helper()
		qwen4OK(t, m.SetPackedHCDown(enabled))
		qwen4OK(t, r.session.Reset())
		logits, err := r.Forward(tokens)
		qwen4OK(t, err)
		selected := false
		for rows, plan := range r.session.prefillPlans {
			for _, op := range plan.Ops() {
				if op.Code == hip.OpGemm && packedIDs[op.Bufs[0]] {
					if rows < 32 {
						t.Fatalf("packed HC down selected for a %d-row plan", rows)
					}
					selected = true
				}
			}
		}
		if selected != enabled {
			t.Fatalf("packed HC down plan selection %t, want %t", selected, enabled)
		}
		return slices.Clone(logits)
	}
	input := qwen4Tokens(1007)
	if tokenPath := os.Getenv("YUUKA_QWEN4_PROFILE_TOKENS"); tokenPath != "" {
		input, err = loadProfileTokens(tokenPath, len(input))
		qwen4OK(t, err)
	}
	for _, length := range []int{73, 543, 721, 1007} {
		want := forward(input[:length], false)
		got := forward(input[:length], true)
		if !slices.EqualFunc(want, got, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
			t.Fatalf("packed HC down changed final logits at %d tokens", length)
		}
	}
	if m.Allocations() != allocs || m.MemoryUsage() != usage {
		t.Fatal("switching packed HC down changed persistent residency")
	}
}

type qwen4SharedRealModel struct {
	mu         sync.Mutex
	path       string
	hcNormBF16 bool
	capacity   int
	rowLimit   int
	reader     *gguf.Reader
	spec       *qwen4exp.Model
	model      *Qwen4Model
}

func (s *qwen4SharedRealModel) acquire(
	t *testing.T,
	path string,
	minCapacity int,
	initChunk int,
	hcNormBF16 bool,
	rowLimit int,
) (*gguf.Reader, *qwen4exp.Model, *Qwen4Model, bool) {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.model != nil && s.path == path && s.hcNormBF16 == hcNormBF16 &&
		s.capacity >= minCapacity && s.rowLimit >= rowLimit {
		s.model.disableLastLayerCrop = false
		qwen4OK(t, s.model.SetPrefillChunk(min(initChunk, s.capacity)))
		return s.reader, s.spec, s.model, true
	}
	if s.model != nil {
		qwen4OK(t, s.model.Close())
		s.model = nil
	}
	if s.reader != nil {
		qwen4OK(t, s.reader.Close())
		s.reader = nil
	}
	s.spec = nil
	reader := openQwen4TestReader(t, path)
	spec, err := qwen4exp.Load(reader)
	if err != nil {
		_ = reader.Close()
		t.Fatal(err)
	}
	capTokens := max(minCapacity, qwen4SharedCapacity)
	blockSize, blocks, err := qwen4KVGeometry(spec.Config, capTokens)
	if err != nil {
		_ = reader.Close()
		t.Fatal(err)
	}
	model, err := OpenQwen4(reader, spec, Options{
		Blocks:       blocks,
		BlockSize:    blockSize,
		PrefillChunk: min(initChunk, capTokens),
	}, Qwen4ExpOptions{HCNormBF16: hcNormBF16, PrefillRowLimit: rowLimit})
	if err != nil {
		_ = reader.Close()
		t.Fatal(err)
	}
	s.path = path
	s.hcNormBF16 = hcNormBF16
	s.capacity = capTokens
	s.rowLimit = rowLimit
	s.reader = reader
	s.spec = spec
	s.model = model
	return reader, spec, model, false
}

// acquireSharedQwen4Runtime borrows the package-scoped Qwen4Model (avoiding a
// second 52 GiB weight upload across decode and prefill tests) while giving
// each test an isolated page table and session.
func acquireSharedQwen4Runtime(
	t *testing.T,
	path string,
	capacity int,
	initChunk int,
	hcNormBF16 bool,
	rowLimit int,
) (*gguf.Reader, *qwen4exp.Model, *Qwen4Runtime, bool, func()) {
	t.Helper()
	reader, spec, m, reused := sharedQwen4Real.acquire(t, path, capacity, initChunk, hcNormBF16, rowLimit)
	table := memory.NewTable(m.alloc)
	qwen4OK(t, table.Cover(capacity))
	session, err := m.NewSession(table, 0, nil, SessionOptions{Capacity: capacity, Trace: true})
	if err != nil {
		table.Release()
		t.Fatal(err)
	}
	rt := &Qwen4Runtime{model: m, session: session, table: table}
	release := func() {
		if rt.session != nil {
			qwen4OK(t, rt.session.Close())
			rt.session = nil
		}
		if rt.table != nil {
			rt.table.Release()
			rt.table = nil
		}
		m.disableLastLayerCrop = false
		qwen4OK(t, m.SetPrefillChunk(1))
	}
	return reader, spec, rt, reused, release
}

func qwen4ReferenceGreedy(t *testing.T, path string, tokens []int32) []int32 {
	t.Helper()
	root := os.Getenv("YUUKA_TEST_LLAMA_ROOT")
	if root == "" {
		home, err := os.UserHomeDir()
		qwen4OK(t, err)
		root = filepath.Join(home, "strix-llama.cpp")
	}
	lib := filepath.Join(root, "build", "bin")
	driver := filepath.Join(t.TempDir(), "qwen4_reference")
	build := exec.CommandContext(t.Context(), "c++", "-std=c++17", "-O3", "-fopenmp", "-ffp-contract=off",
		"-I"+filepath.Join(root, "include"), "-I"+filepath.Join(root, "ggml", "include"),
		"../../model/qwen4exp/testdata/llama_reference.cpp", filepath.Join(lib, "libllama.so"),
		filepath.Join(lib, "libggml-base.so"), "-Wl,-rpath,"+lib, "-o", driver)
	if output, err := build.CombinedOutput(); err != nil {
		t.Fatalf("compile strix-llama.cpp oracle: %v\n%s", err, output)
	}
	// The matched-precision control removes GGML's per-product operand
	// rounding, which otherwise drifts the greedy sequence of a quantized model
	// away from this FP32-accumulating kernel set after a few steps.
	args := []string{path, strconv.Itoa(min(runtime.GOMAXPROCS(0), 16)), "1", "greedy-fp32"}
	for _, token := range tokens {
		args = append(args, strconv.FormatInt(int64(token), 10))
	}
	call := exec.CommandContext(t.Context(), driver, args...)
	var stderr bytes.Buffer
	call.Stderr = &stderr
	data, err := call.Output()
	if err != nil {
		t.Fatalf("strix-llama.cpp greedy oracle: %v\n%s", err, stderr.String())
	}
	if len(data) != qwen4RealSteps*4 {
		t.Fatalf("oracle returned %d bytes, want %d", len(data), qwen4RealSteps*4)
	}
	want := make([]int32, qwen4RealSteps)
	_, err = binary.Decode(data, binary.LittleEndian, want)
	qwen4OK(t, err)
	return want
}

func qwen4PeakRSS(t *testing.T) uint64 {
	t.Helper()
	raw, err := os.ReadFile("/proc/self/status")
	qwen4OK(t, err)
	for _, line := range strings.Split(string(raw), "\n") {
		if value, ok := strings.CutPrefix(line, "VmHWM:"); ok {
			var kib uint64
			_, err := fmt.Sscanf(value, "%d kB", &kib)
			qwen4OK(t, err)
			return kib * 1024
		}
	}
	t.Fatal("VmHWM missing from /proc/self/status")
	return 0
}

func qwen4RelativeRMS(t *testing.T, got, want []float32) float64 {
	t.Helper()
	if len(got) != len(want) || len(got) == 0 {
		t.Fatalf("logit or trace length %d, want %d", len(got), len(want))
	}
	var delta, power float64
	for i, value := range want {
		d := float64(got[i]) - float64(value)
		delta += d * d
		power += float64(value) * float64(value)
	}
	result := math.Sqrt(delta / power)
	if math.IsNaN(result) || math.IsInf(result, 0) {
		t.Fatal("nonfinite relative RMS")
	}
	return result
}

// openQwen4TestReader opens the main GGUF with the optional auxiliary PLE
// shard from YUUKA_TEST_QWEN4_SHARD. It lets the real-model tests and
// benchmarks run on mixed-quantization checkpoints whose PLE table lives in
// its own file.
func openQwen4TestReader(t testing.TB, path string) *gguf.Reader {
	t.Helper()
	var shards []string
	if shard := os.Getenv("YUUKA_TEST_QWEN4_SHARD"); shard != "" {
		shards = append(shards, shard)
	}
	r, err := gguf.OpenWithShards(path, shards)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestRealQwen4ExpGPUDecode(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU decode test in -short mode")
	}
	prompt := []int32{248044, 9707, 1917}
	wantTokens := qwen4ReferenceGreedy(t, path, prompt)
	t.Logf("strix-llama.cpp fp32-product CPU greedy tokens: %v", wantTokens)
	const capacity = 256
	openStart := time.Now()
	_, model, r, reused, release := acquireSharedQwen4Runtime(t, path, capacity, 1, false, 0)
	defer release()
	t.Logf("HIP model open (reused=%t) completed in %v", reused, time.Since(openStart).Round(time.Millisecond))

	cpu, err := qwen4exp.NewStateWithFormat(model.Config, capacity, memory.KVF16)
	qwen4OK(t, err)
	cpuStart := time.Now()
	cpuLogits, cpuLayers := qwen4CPUTrace(t, model, cpu, prompt)
	t.Logf("CPU prompt trace completed in %v", time.Since(cpuStart).Round(time.Millisecond))
	u := r.MemoryUsage()
	available, err := qwen4MemAvailable()
	qwen4OK(t, err)
	t.Logf("device %s HIP %s, F16 KV, capacity %d, residency %+v, MemAvailable %.2f GiB, VmHWM %.2f GiB",
		r.model.device.Info().GCNArch, r.model.device.Info().HIPVersion, capacity, u,
		float64(available)/(1<<30), float64(qwen4PeakRSS(t))/(1<<30))
	pleBytes := uint64(len(model.PLETable.Data))
	if u.PLEHostMmapBytes != pleBytes || u.BackboneDeviceBytes == 0 || u.TotalDeviceBytes > available || available <= 30<<30 {
		t.Fatal("real-model memory placement exceeds the resident or UMA bounds")
	}
	logits, layers, err := r.ForwardTrace(prompt)
	qwen4OK(t, err)
	maxLogit := qwen4Compare(t, logits, cpuLogits, 1e-3)
	var maxLayer float64
	for i := range layers {
		maxLayer = max(maxLayer, qwen4RelativeRMS(t, layers[i], cpuLayers[i]))
	}
	logitRMS := qwen4RelativeRMS(t, logits, cpuLogits)
	t.Logf("prompt %v: GPU/CPU top-1 %d/%d, max logit abs %.6g, logit rel RMS %.6g, max layer rel RMS %.6g",
		prompt, qwen4Argmax(logits), qwen4Argmax(cpuLogits), maxLogit, logitRMS, maxLayer)
	if qwen4Argmax(logits) != wantTokens[0] || qwen4Argmax(cpuLogits) != wantTokens[0] || maxLayer > 3e-4 || logitRMS > 1e-4 {
		t.Fatal("real-model first logits or residual streams exceed the CPU parity bounds")
	}

	direct := make([][]float32, qwen4RealSteps+1)
	direct[0] = slices.Clone(logits)
	start := time.Now()
	for i, want := range wantTokens {
		if got := qwen4Argmax(logits); got != want {
			t.Fatalf("native reference greedy token %d: GPU %d, strix-llama.cpp %d", i, got, want)
		}
		logits, err = r.Step(want)
		qwen4OK(t, err)
		direct[i+1] = slices.Clone(logits)
	}
	t.Logf("direct decode over %d timed single-token steps: %.3f tok/s", qwen4RealSteps, qwen4RealSteps/time.Since(start).Seconds())

	// Reuse the backbone and page table. A fresh session rewrites the prompt's
	// visible paged rows and owns new recurrent and PLE state.
	qwen4OK(t, r.session.Close())
	graph, err := r.model.NewSession(r.table, 0, nil, SessionOptions{
		Capacity: capacity, EnableGraph: true, GraphMinSteps: 1,
	})
	qwen4OK(t, err)
	r.session = graph
	logits, err = r.Forward(prompt)
	qwen4OK(t, err)
	if !r.session.GraphActive() {
		t.Fatal("real-model graph did not capture")
	}
	qwen4Bitwise(t, logits, direct[0])
	start = time.Now()
	for i, token := range wantTokens {
		logits, err = r.Step(token)
		qwen4OK(t, err)
		qwen4Bitwise(t, logits, direct[i+1])
	}
	t.Logf("graph decode over %d timed single-token steps: %.3f tok/s", qwen4RealSteps, qwen4RealSteps/time.Since(start).Seconds())
	available, err = qwen4MemAvailable()
	qwen4OK(t, err)
	t.Logf("%d/%d exact greedy tokens and bitwise graph logits; final MemAvailable %.2f GiB, peak VmHWM %.2f GiB",
		qwen4RealSteps, qwen4RealSteps, float64(available)/(1<<30), float64(qwen4PeakRSS(t))/(1<<30))
	if available <= 30<<30 {
		t.Fatal("final UMA headroom is below 30 GiB")
	}
}

func TestRealQwen4ExpGPUPrefill(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU prefill test in -short mode")
	}
	hcNormBF16 := os.Getenv("YUUKA_TEST_QWEN4_HC_NORM_BF16") == "1"
	openStart := time.Now()
	reader, _, r, reused, release := acquireSharedQwen4Runtime(t, path, 2080, 512, hcNormBF16, 2048)
	defer release()
	t.Logf("HIP model open (reused=%t) completed in %v", reused, time.Since(openStart).Round(time.Millisecond))
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	passage, err := tok.Encode("Paris is the capital of France. France is a country in Europe. The Seine flows through Paris. ")
	qwen4OK(t, err)
	tail, err := tok.Encode("\nQuestion: What is the capital of France?\nAnswer:")
	qwen4OK(t, err)
	prompt := func(n int) []int32 {
		tokens := make([]int32, n)
		for i := range n - len(tail) {
			tokens[i] = passage[i%len(passage)]
		}
		copy(tokens[n-len(tail):], tail)
		tokens[0], tokens[16], tokens[33] = 248044, 248044, 248044
		return tokens
	}
	run := func(input []int32, chunk int, crop bool) ([]float32, []int32) {
		t.Helper()
		qwen4OK(t, r.SetPrefillChunk(chunk))
		if r.model.disableLastLayerCrop == crop {
			r.model.disableLastLayerCrop = !crop
			qwen4OK(t, r.session.closePrefillPlans())
		}
		qwen4OK(t, r.session.Reset())
		start := time.Now()
		logits, err := r.Forward(input)
		qwen4OK(t, err)
		elapsed := time.Since(start)
		first := slices.Clone(logits)
		next := make([]int32, 4)
		for i := range next {
			next[i] = qwen4Argmax(logits)
			logits, err = r.Step(next[i])
			qwen4OK(t, err)
		}
		for _, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatal("nonfinite logits after prefill and decode")
			}
		}
		t.Logf("prompt=%d chunk=%d crop=%t prefill=%s greedy=%v workspace=%d bytes",
			len(input), chunk, crop, elapsed.Round(time.Millisecond), next, r.MemoryUsage().PrefillBytes)
		return first, next
	}
	same := func(name string, got, want []int32) {
		t.Helper()
		if !slices.Equal(got, want) {
			t.Errorf("%s: greedy tokens %v, want %v", name, got, want)
		}
	}
	short := prompt(79)
	_, baseline := run(short, 1, true)
	for _, chunk := range []int{17, 128, 512} {
		_, got := run(short, chunk, true)
		same(fmt.Sprint(chunk), got, baseline)
	}
	wide := prompt(1055)
	_, wideBaseline := run(wide, 1, true)
	_, medium := run(wide, 512, true)
	_, large := run(wide, 1024, true)
	same("512-row wide prefill", medium, wideBaseline)
	same("1024-row prefill", large, wideBaseline)
	long := prompt(2060)
	_, small := run(long, 256, true)
	_, large = run(long, 512, true)
	same("first sparse eviction", large, small)
	_, largest := run(long, 2048, true)
	same("2048-row prefill", largest, small)
	cropped, _ := run(short, 128, true)
	uncropped, _ := run(short, 128, false)
	t.Logf("final-layer crop logit max delta %.8g", qwen4Compare(t, cropped, uncropped, 1e-4))
	available, err := qwen4MemAvailable()
	qwen4OK(t, err)
	t.Logf("final MemAvailable %.2f GiB", float64(available)/(1<<30))
	if available <= 30<<30 {
		t.Fatal("final UMA headroom is below 30 GiB")
	}
}

// TestRealQwen4ExpGPUPrefillMultiRowParity gates the tier-1 multi-row prefill
// routes. A 17-token prompt is compared against the pure-Go CPU reference with
// the decode gate's bounds, which is the longest prompt the CPU reference
// holds: it measures 5.6e-6 relative logit RMS at 3 tokens and 1.6e-5 at 17, and
// 3.3e-2 at 33 tokens independently of the chunk size. Every longer prompt uses
// the 16-row GPU path as the reference and requires the same logits, residual
// streams, and 64-token greedy continuation from each multi-row route.
func TestRealQwen4ExpGPUPrefillMultiRowParity(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model multi-row parity test in -short mode")
	}
	// 2060 prompt tokens plus the 64-token greedy continuation.
	const capacity = 2176
	reader, model, r, reused, release := acquireSharedQwen4Runtime(t, path, capacity, 16, false, 1024)
	defer release()
	t.Logf("HIP model open (reused=%t)", reused)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	head, err := tok.Encode("Paris is the capital of France. France is a country in Europe. The Seine flows through Paris. ")
	qwen4OK(t, err)
	prompt := func(n int) []int32 {
		tokens := make([]int32, n)
		for i := range n {
			tokens[i] = head[i%len(head)]
		}
		return tokens
	}
	trace := func(input []int32, chunk int) ([]float32, [][]float32, []int32) {
		t.Helper()
		qwen4OK(t, r.SetPrefillChunk(chunk))
		qwen4OK(t, r.session.Reset())
		logits, layers, err := r.ForwardTrace(input)
		qwen4OK(t, err)
		first := slices.Clone(logits)
		greedy := make([]int32, 64)
		for i := range greedy {
			greedy[i] = qwen4Argmax(logits)
			logits, err = r.Step(greedy[i])
			qwen4OK(t, err)
		}
		return first, layers, greedy
	}
	cpuTrace := func(input []int32) ([]float32, [][]float32) {
		t.Helper()
		cpu, err := qwen4exp.NewStateWithFormat(model.Config, capacity, memory.KVF16)
		qwen4OK(t, err)
		return qwen4CPUTrace(t, model, cpu, input)
	}
	parity := func(name string, gotLogits []float32, gotLayers [][]float32, gotGreedy []int32,
		wantLogits []float32, wantLayers [][]float32, wantGreedy []int32) {
		t.Helper()
		qwen4Compare(t, gotLogits, wantLogits, 1e-3)
		for i := range gotLayers {
			if rms := qwen4RelativeRMS(t, gotLayers[i], wantLayers[i]); rms > 3e-4 {
				t.Fatalf("%s: layer %d residual differs by %.6g", name, i, rms)
			}
		}
		if wantGreedy != nil && !slices.Equal(gotGreedy, wantGreedy) {
			t.Fatalf("%s: greedy continuation differs", name)
		}
	}

	// The CPU anchor is a property of the checkpoint, not of tier 1: the
	// 16-row reference path matches the pure-Go CPU reference on
	// Qwen4-35B-A3B and does not on the IQ3_S sibling. The bounds are asserted
	// only when the reference path itself meets them.
	anchor := prompt(17)
	cpuLogits, cpuLayers := cpuTrace(anchor)
	refLogits, refLayers, _ := trace(anchor, 16)
	cpuBounds := func(name string, gotLogits []float32, gotLayers [][]float32) (float64, float64, float64) {
		t.Helper()
		var maxLogit float64
		for i, v := range gotLogits {
			maxLogit = max(maxLogit, math.Abs(float64(v)-float64(cpuLogits[i])))
		}
		var maxLayer float64
		for i := range gotLayers {
			maxLayer = max(maxLayer, qwen4RelativeRMS(t, gotLayers[i], cpuLayers[i]))
		}
		rms := qwen4RelativeRMS(t, gotLogits, cpuLogits)
		t.Logf("%s vs CPU at 17 tokens: top-1 %d/%d, max logit abs %.6g, logit rel RMS %.6g, max layer rel RMS %.6g",
			name, qwen4Argmax(gotLogits), qwen4Argmax(cpuLogits), maxLogit, rms, maxLayer)
		return maxLogit, rms, maxLayer
	}
	refMax, refRMS, refLayer := cpuBounds("rows=16", refLogits, refLayers)
	cpuAnchored := refMax <= 1e-3 && refRMS <= 1e-4 && refLayer <= 3e-4
	if !cpuAnchored {
		t.Logf("16-row reference is outside the CPU parity bounds on this checkpoint; the CPU anchor is recorded, not asserted")
	}
	for _, rows := range []int{17, 32, 64, 128} {
		gotLogits, gotLayers, gotGreedy := trace(anchor, rows)
		if cpuAnchored {
			maxLogit, rms, maxLayer := cpuBounds(fmt.Sprintf("rows=%d", rows), gotLogits, gotLayers)
			if maxLogit > 1e-3 || rms > 1e-4 || maxLayer > 3e-4 {
				t.Fatalf("rows=%d exceeds the CPU parity bounds at 17 tokens", rows)
			}
		}
		parity(fmt.Sprintf("rows=%d prompt=17", rows), gotLogits, gotLayers, gotGreedy,
			refLogits, refLayers, nil)
	}

	for _, length := range []int{79, 543} {
		input := prompt(length)
		wantLogits, wantLayers, wantGreedy := trace(input, 16)
		for _, rows := range []int{17, 32, 64, 128} {
			gotLogits, gotLayers, gotGreedy := trace(input, rows)
			parity(fmt.Sprintf("rows=%d prompt=%d", rows, length), gotLogits, gotLayers, gotGreedy,
				wantLogits, wantLayers, wantGreedy)
		}
		t.Logf("prompt=%d matches the 16-row path at 17, 32, 64, and 128 rows", length)
	}

	for _, length := range []int{1055, 2060} {
		input := prompt(length)
		wantLogits, wantLayers, wantGreedy := trace(input, 16)
		for _, rows := range []int{17, 128} {
			gotLogits, gotLayers, gotGreedy := trace(input, rows)
			parity(fmt.Sprintf("rows=%d prompt=%d", rows, length), gotLogits, gotLayers, gotGreedy,
				wantLogits, wantLayers, wantGreedy)
		}
		t.Logf("prompt=%d matches the 16-row path at 17 and 128 rows", length)
	}
}

// TestRealQwen4ExpGSQCPUPrefill is the opt-in mixed-quantization gate for a
// checkpoint whose PLE table lives in a separate shard. It compares tier-1 GPU
// logits and greedy continuations against the pure-Go CPU reference on several
// short prompts, which exercises the IQ codebook expert decode and the BF16
// recurrent projections at small row counts.
func TestRealQwen4ExpGSQCPUPrefill(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" || os.Getenv("YUUKA_TEST_QWEN4_SHARD") == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL and YUUKA_TEST_QWEN4_SHARD for the GSQ mixed-quantization gate")
	}
	if testing.Short() {
		t.Skip("skipping GSQ mixed-quantization gate in -short mode")
	}
	const capacity = 128
	reader, model, r, reused, release := acquireSharedQwen4Runtime(t, path, capacity, 16, false, 128)
	defer release()
	t.Logf("HIP model open (reused=%t)", reused)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	prompts := []string{
		"The capital of France is",
		"Paris is the capital of France.",
		"The quick brown fox jumps over the lazy dog.",
	}
	var maxLogit, maxRMS, maxLayer float64
	for index, text := range prompts {
		ids, err := tok.Encode(text)
		qwen4OK(t, err)
		if len(ids) > 12 {
			ids = ids[:12]
		}
		if len(ids) < 3 {
			t.Fatalf("prompt %q tokenized to %d tokens", text, len(ids))
		}
		cpu, err := qwen4exp.NewStateWithFormat(model.Config, capacity, memory.KVF16)
		qwen4OK(t, err)
		cpuLogits, cpuLayers := qwen4CPUTrace(t, model, cpu, ids)
		qwen4OK(t, r.session.Reset())
		gotLogits, gotLayers, err := r.ForwardTrace(ids)
		qwen4OK(t, err)
		if qwen4Argmax(gotLogits) != qwen4Argmax(cpuLogits) {
			t.Fatalf("prompt %d (%d tokens): GPU top-1 %d, CPU %d",
				index, len(ids), qwen4Argmax(gotLogits), qwen4Argmax(cpuLogits))
		}
		var layerWorst float64
		for i := range gotLayers {
			layerWorst = max(layerWorst, qwen4RelativeRMS(t, gotLayers[i], cpuLayers[i]))
		}
		rms := qwen4RelativeRMS(t, gotLogits, cpuLogits)
		diff := qwen4Compare(t, gotLogits, cpuLogits, 1e-2)
		maxLogit = max(maxLogit, diff)
		maxRMS = max(maxRMS, rms)
		maxLayer = max(maxLayer, layerWorst)
		// Multi-prompt greedy continuation against the CPU reference.
		gpuTokens := make([]int32, 6)
		cpuTokens := make([]int32, 6)
		gpuStep, cpuStep := gotLogits, cpuLogits
		for step := range gpuTokens {
			gpuTokens[step] = qwen4Argmax(gpuStep)
			cpuTokens[step] = qwen4Argmax(cpuStep)
			if gpuTokens[step] != cpuTokens[step] {
				t.Fatalf("prompt %d step %d: GPU greedy %d, CPU greedy %d",
					index, step, gpuTokens[step], cpuTokens[step])
			}
			if step+1 == len(gpuTokens) {
				break
			}
			gpuStep, err = r.Step(gpuTokens[step])
			qwen4OK(t, err)
			cpuStep, err = model.Step(cpuTokens[step], cpu)
			qwen4OK(t, err)
			qwen4Compare(t, gpuStep, cpuStep, 1e-2)
		}
		t.Logf("prompt=%d tokens=%d logits max=%.6g relRMS=%.6g layerRMS=%.6g greedy=%v",
			index, len(ids), diff, rms, layerWorst, gpuTokens)
	}
	t.Logf("GSQ small-prompt CPU parity maxima: max logit abs %.6g, rel RMS %.6g, layer RMS %.6g",
		maxLogit, maxRMS, maxLayer)
	if maxLayer > 3e-4 || maxRMS > 1e-4 {
		t.Fatalf("GSQ CPU parity exceeds the documented anchor: logitRMS %.6g, layerRMS %.6g",
			maxRMS, maxLayer)
	}
}

// TestRealQwen4ExpGPUPrefillFastNumerics gates the fast prefill route, which is
// the production default above qwen4FastPrefillMinRows. It is skipped unless
// YUUKA_TEST_QWEN4_FAST_NUMERICS=1. Each arm is compared against the tier-1
// routes of the same checkpoint at the same chunk size: prefill-logit cosine
// >= 0.999, top-10 overlap >= 8/10, identical 64-token greedy continuations on
// the fixed lengths, and a teacher-forced perplexity drift <= 0.5% on the
// 73-token fixed prompt. The 512-row arm is the production cap; its lengths are
// limited to the set that fits the tier-1 reference budget.
func TestRealQwen4ExpGPUPrefillFastNumerics(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" || os.Getenv("YUUKA_TEST_QWEN4_FAST_NUMERICS") != "1" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL and YUUKA_TEST_QWEN4_FAST_NUMERICS=1 for the tier-2 gate")
	}
	if testing.Short() {
		t.Skip("skipping tier-2 gate in -short mode")
	}
	const capacity = 8192 + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	var stream []int32
	if tokenPath := os.Getenv("YUUKA_QWEN4_PROFILE_TOKENS"); tokenPath != "" {
		stream, err = loadProfileTokens(tokenPath, capacity)
		qwen4OK(t, err)
	} else {
		stream, err = tok.Encode(strings.Repeat(
			"Paris is the capital of France. France is a country in Europe. The Seine flows through Paris. ",
			capacity))
		qwen4OK(t, err)
	}
	fixed := []int{73, 128, 512, 2048, 8192}
	diverse := []int{347, 512, 1337, 8192}
	// The 512-row arm covers only the lengths that fit the tier-1 reference
	// budget: an 8192-token prompt would replay the slow tier-1 route for
	// sixteen chunks. 73 tokens stays below the fast row floor at every cap, so
	// the perplexity check needs only the 128-row arm.
	wideFixed := []int{128, 512, 2048}
	wideDiverse := []int{347, 1337}

	type arm struct {
		logits map[int][]float32
		greedy map[int][]int32
		ppl    float64
	}
	route := qwen4ExpertRouteEnv(t)
	t.Logf("expert_route=%s", route)
	run := func(fast bool, route hip.MoEPrefillRoute, chunk int, lengths []int, perplexity bool) arm {
		t.Helper()
		opts := Options{PrefillChunk: chunk}
		q4 := Qwen4ExpOptions{PrefillRowLimit: chunk, PrefillFastNumerics: fast, PrefillExpertRoute: route}
		// Test-only A/B opt-out. FORCING the int8 route rejects the two-row
		// plans this gate builds, so the int8 arm keeps Auto dispatch and turns
		// the F16 route off instead.
		q4.DisableMoEPrefillF16 = os.Getenv("YUUKA_QWEN4_DISABLE_MOE_F16") == "1"
		q4.DisableQSAPacked = os.Getenv("YUUKA_QWEN4_DISABLE_QSA_PACKED") == "1"
		q4.MoEF16ReferenceRoute = os.Getenv("YUUKA_QWEN4_MOE_F16_REFERENCE") == "1"
		q4.DisableMoEF16Wide = os.Getenv("YUUKA_QWEN4_NO_MOE_F16_WIDE") == "1"
		q4.DisablePrefillDenseF16 = os.Getenv("YUUKA_QWEN4_DISABLE_DENSE_F16") == "1"
		// YUUKA_QWEN4_NO_DENSE_PREFETCH=1 is the P5.1 A/B arm: it keeps the
		// pre-P5.1 wide F16 dense loop and launch order without register prefetch.
		q4.DisablePrefillDensePrefetch = os.Getenv("YUUKA_QWEN4_NO_DENSE_PREFETCH") == "1"
		// YUUKA_QWEN4_NO_HC_MIX_RETILE=1 is the P5.2 A/B arm: it keeps the
		// pre-P5.2 lane-shuffle up/read-mix epilogue and standalone scaled-SiLU pass.
		q4.DisablePrefillHCMixRetile = os.Getenv("YUUKA_QWEN4_NO_HC_MIX_RETILE") == "1"
		// YUUKA_QWEN4_NO_QSA_PIPELINE=1 is the P5.3 A/B arm: it keeps the pre-P5.3
		// dense WMMA attention route and four-query sparse packed tile.
		q4.DisablePrefillQSAPipeline = os.Getenv("YUUKA_QWEN4_NO_QSA_PIPELINE") == "1"
		// YUUKA_QWEN4_NO_GDN_ROWSPLIT=1 is the P5.4 A/B arm: it keeps the
		// prepared split-register recurrence and standalone gated RMSNorm pass.
		q4.DisablePrefillGDNRowSplit = os.Getenv("YUUKA_QWEN4_NO_GDN_ROWSPLIT") == "1"
		// YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1 is the P5.5 A/B arm: it keeps the
		// P5.3 whole-window QSA pipeline without the pre-budget dense split.
		q4.DisablePrefillQSADenseSplit = os.Getenv("YUUKA_QWEN4_NO_QSA_DENSE_SPLIT") == "1"
		// YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1 is the P5.6 A/B arm: it keeps
		// the Q8_0 shared expert on the main stream alongside the routed experts.
		q4.DisablePrefillSharedExpertOverlap = os.Getenv("YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP") == "1"
		// YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1 is the P6 A/B arm: it keeps the
		// route-0 16-channel paired kernel for the beta/alpha projections.
		q4.DisablePrefillPairWide = os.Getenv("YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE") == "1"
		if text := os.Getenv("YUUKA_QWEN4_DENSE_TILE"); text != "" {
			n, err := strconv.Atoi(text)
			qwen4OK(t, err)
			q4.PrefillDenseTile = n
		}
		if text := os.Getenv("YUUKA_QWEN4_DENSE_THREADS"); text != "" {
			n, err := strconv.Atoi(text)
			qwen4OK(t, err)
			q4.PrefillDenseThreads = n
		}
		q4.DisablePrefillHCQ8 = os.Getenv("YUUKA_QWEN4_DISABLE_HC_Q8") == "1"
		q4.DisablePrefillSSMConv = os.Getenv("YUUKA_QWEN4_DISABLE_SSM_CONV") == "1"
		q4.DisablePrefillReduceCombine = os.Getenv("YUUKA_QWEN4_DISABLE_REDUCE_COMBINE") == "1"
		q4.DisablePrefillHCCombineNorm = os.Getenv("YUUKA_QWEN4_NO_HC_COMBINE_NORM") == "1"
		q4.DisablePrefillAttentionFusion = os.Getenv("YUUKA_QWEN4_NO_ATTENTION_FUSION") == "1"
		q4.DisablePrefillSharedExpertFusion = os.Getenv("YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION") == "1"
		q4.DisablePrefillW8A8 = os.Getenv("YUUKA_QWEN4_NO_W8A8") == "1"
		// YUUKA_QWEN4_NO_MOE_OUT_F16=1 is the P6 A/B arm: it keeps the routed
		// expert down rows in FP32 instead of F16 for the fused reduce.
		q4.DisablePrefillMoEOutF16 = os.Getenv("YUUKA_QWEN4_NO_MOE_OUT_F16") == "1"
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity, opts, q4)
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		out := arm{logits: map[int][]float32{}, greedy: map[int][]int32{}}
		for _, length := range lengths {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:length])
			qwen4OK(t, err)
			out.logits[length] = slices.Clone(logits)
			greedy := make([]int32, 64)
			for i := range greedy {
				greedy[i] = qwen4Argmax(logits)
				logits, err = r.Step(greedy[i])
				qwen4OK(t, err)
			}
			out.greedy[length] = greedy
		}
		if !perplexity {
			return out
		}
		// Teacher-forced perplexity of the 73-token fixed prompt by prefix
		// replay: every position scores the next token from its own prefill.
		var total float64
		for i := 1; i < 73; i++ {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:i])
			qwen4OK(t, err)
			var sum float64
			for _, v := range logits {
				sum += math.Exp(float64(v))
			}
			total -= math.Log(math.Exp(float64(logits[stream[i]])) / sum)
		}
		out.ppl = math.Exp(total / 72)
		return out
	}
	cosine := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / math.Sqrt(na*nb)
	}
	top10 := func(a, b []float32) int {
		rank := func(x []float32) []int {
			idx := make([]int, len(x))
			for i := range idx {
				idx[i] = i
			}
			slices.SortStableFunc(idx, func(i, j int) int {
				return cmp.Compare(b[i], a[i])
			})
			return idx[:10]
		}
		seen := map[int]bool{}
		for _, i := range rank(a) {
			seen[i] = true
		}
		overlap := 0
		for _, i := range rank(b) {
			if seen[i] {
				overlap++
			}
		}
		return overlap
	}
	// Every cell is measured before the gate reports, so one run records the
	// whole drift table instead of stopping at the first miss.
	var failures []string
	check := func(name string, base, fast arm, lengths, fixedLengths []int) {
		t.Helper()
		for _, length := range lengths {
			cos := cosine(base.logits[length], fast.logits[length])
			overlap := top10(base.logits[length], fast.logits[length])
			equal := slices.Equal(base.greedy[length], fast.greedy[length])
			t.Logf("%s prompt=%d cosine=%.6f top10=%d/10 greedy_equal=%t",
				name, length, cos, overlap, equal)
			if cos < 0.999 || overlap < 8 {
				failures = append(failures, fmt.Sprintf("%s: prompt %d cosine %.6f, top-10 %d/10",
					name, length, cos, overlap))
			}
			if slices.Contains(fixedLengths, length) && !equal {
				failures = append(failures, fmt.Sprintf(
					"%s: fixed prompt %d greedy continuation differs from tier 1", name, length))
			}
		}
	}
	all := append(append([]int{}, fixed...), diverse...)
	baseTier1 := run(false, hip.MoEPrefillRouteAuto, qwen4PrefillRowCap, all, true)
	fastTier2 := run(true, route, qwen4PrefillRowCap, all, true)
	check("tier-2 128 rows", baseTier1, fastTier2, all, fixed)

	wide := append(append([]int{}, wideFixed...), wideDiverse...)
	wideTier1 := run(false, hip.MoEPrefillRouteAuto, qwen4FastPrefillRowCap, wide, false)
	wideTier2 := run(true, route, qwen4FastPrefillRowCap, wide, false)
	check("tier-2 512 rows", wideTier1, wideTier2, wide, wideFixed)

	for _, failure := range failures {
		t.Error(failure)
	}

	drift := math.Abs(fastTier2.ppl-baseTier1.ppl) / baseTier1.ppl
	t.Logf("teacher-forced PPL at 73 tokens: tier1 %.6f tier2 %.6f drift %.4f%%",
		baseTier1.ppl, fastTier2.ppl, drift*100)
	if drift > 0.005 {
		t.Fatalf("teacher-forced perplexity drift %.4f%% exceeds 0.5%%", drift*100)
	}
}

// TestRealQwen4MTPMatchesGreedy checks that the speculative loop emits exactly
// the plain greedy continuation on the real checkpoint. The verifier uses the
// target's argmax, so a draft error can only change acceptance, never the
// emitted tokens; this gate proves the device-resident MTP path preserves that
// contract for depth 2 and 3.
func TestRealQwen4MTPMatchesGreedy(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU MTP test in -short mode")
	}
	envInt := func(name string, fallback int) int {
		raw := os.Getenv(name)
		if raw == "" {
			return fallback
		}
		n, err := strconv.Atoi(raw)
		qwen4OK(t, err)
		return n
	}
	promptLen := envInt("YUUKA_QWEN4_MTP_PROMPT", 128)
	gen := envInt("YUUKA_QWEN4_MTP_DECODE", 32)
	chunk := envInt("YUUKA_QWEN4_MTP_CHUNK", 512)
	if promptLen <= 1 || gen <= 0 || chunk <= 0 {
		t.Fatalf("invalid MTP sizes prompt=%d decode=%d chunk=%d", promptLen, gen, chunk)
	}
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	var tokens []int32
	if tokensPath := os.Getenv("YUUKA_QWEN4_MTP_TOKENS"); tokensPath != "" {
		tokens, err = loadProfileTokens(tokensPath, promptLen)
		qwen4OK(t, err)
	} else {
		tokens, err = tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", promptLen))
		qwen4OK(t, err)
	}
	if len(tokens) < promptLen {
		t.Fatalf("token stream has %d tokens, need %d", len(tokens), promptLen)
	}
	tokens = tokens[:promptLen]
	r, err := NewQwen4RuntimeWithOptions(reader, model, promptLen+gen+64, Options{PrefillChunk: chunk},
		Qwen4ExpOptions{
			// Exercise the production fast prefill route by default; set
			// YUUKA_QWEN4_FAST_NUMERICS=0 for the tier-1 A/B arm.
			PrefillFastNumerics: os.Getenv("YUUKA_QWEN4_FAST_NUMERICS") != "0",
		})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()

	logits, err := r.session.Prefill(tokens, true)
	qwen4OK(t, err)
	plain := make([]int32, gen)
	for i := range plain {
		plain[i] = int32(qwen4Argmax(logits))
		logits, err = r.session.Decode(plain[i])
		qwen4OK(t, err)
	}
	for _, selected := range []bool{false, true} {
		if err := r.SetMoEVerifySelected(selected); err != nil {
			t.Fatalf("select verify route: %v", err)
		}
		for _, depth := range []int{2, 3} {
			out, drafted, accepted, prefill, decode, err := r.session.MTPDecodeTimed(tokens, gen, depth)
			qwen4OK(t, err)
			if len(out) != gen {
				t.Fatalf("selected=%t depth %d emitted %d tokens, want %d", selected, depth, len(out), gen)
			}
			for i := range plain {
				if out[i] != plain[i] {
					t.Fatalf("selected=%t depth %d token %d: MTP %d, greedy %d", selected, depth, i, out[i], plain[i])
				}
			}
			if accepted == 0 {
				t.Fatalf("selected=%t depth %d accepted no drafts", selected, depth)
			}
			tps := float64(gen) / decode.Seconds()
			t.Logf("selected=%t depth %d: %d/%d tokens match greedy, drafted=%d accepted=%d prefill=%.1fms decode=%.1fms tok/s=%.2f",
				selected, depth, gen, gen, drafted, accepted, float64(prefill.Microseconds())/1000,
				float64(decode.Microseconds())/1000, tps)
		}
	}

	// Adaptive depth grows to 4 on predictable text and backs off otherwise.
	if err := r.SetMoEVerifySelected(true); err != nil {
		t.Fatalf("enable verify route: %v", err)
	}
	if err := r.SetMTPAdaptiveDepth(true); err != nil {
		t.Fatalf("enable adaptive depth: %v", err)
	}
	out, drafted, accepted, prefill, decode, err := r.session.MTPDecodeTimed(tokens, gen, 4)
	qwen4OK(t, err)
	if len(out) != gen {
		t.Fatalf("adaptive emitted %d tokens, want %d", len(out), gen)
	}
	for i := range plain {
		if out[i] != plain[i] {
			t.Fatalf("adaptive token %d: MTP %d, greedy %d", i, out[i], plain[i])
		}
	}
	if accepted == 0 {
		t.Fatal("adaptive accepted no drafts")
	}
	t.Logf("adaptive maxDraft=4: %d/%d tokens match greedy, drafted=%d accepted=%d prefill=%.1fms decode=%.1fms tok/s=%.2f",
		gen, gen, drafted, accepted, float64(prefill.Microseconds())/1000,
		float64(decode.Microseconds())/1000, float64(gen)/decode.Seconds())

	// A varied prompt exercises partial acceptance: the repetitive stream above
	// accepts every draft, while this prompt measures a realistic ratio and
	// checks that the greedy continuation still matches plain decode.
	const diverseText = "The committee reviewed three proposals on Tuesday afternoon. " +
		"First, the harbor authority described a plan to raise the eastern seawall by " +
		"forty centimeters before the autumn storms arrive. Second, a local bakery " +
		"proposed converting the abandoned tram depot into a shared kitchen; the " +
		"budget included new ovens, ventilation ducts, and a small delivery van. " +
		"Finally, two engineers presented measurements from a solar array on the " +
		"museum roof, noting that output dropped sharply whenever clouds passed " +
		"overhead. After a lengthy discussion about permits and drainage, the chair " +
		"asked each group to return next month with revised cost estimates, a " +
		"schedule of milestones, and letters of support from nearby residents. " +
		"The minutes were recorded carefully, and the meeting adjourned at 6:42 p.m."
	diverseTokens, err := tok.Encode(diverseText)
	qwen4OK(t, err)
	if len(diverseTokens) > promptLen {
		diverseTokens = diverseTokens[:promptLen]
	}
	if len(diverseTokens) < 2 {
		t.Fatalf("diverse prompt encoded to %d tokens", len(diverseTokens))
	}
	if err := r.SetMTPAdaptiveDepth(false); err != nil {
		t.Fatalf("disable adaptive depth: %v", err)
	}
	qwen4OK(t, r.session.Reset())
	divLogits, err := r.session.Prefill(diverseTokens, true)
	qwen4OK(t, err)
	plainDiverse := make([]int32, gen)
	for i := range plainDiverse {
		plainDiverse[i] = int32(qwen4Argmax(divLogits))
		divLogits, err = r.session.Decode(plainDiverse[i])
		qwen4OK(t, err)
	}
	for _, depth := range []int{2, 3, 4} {
		divOut, divDrafted, divAccepted, divPrefill, divDecode, err :=
			r.session.MTPDecodeTimed(diverseTokens, gen, depth)
		qwen4OK(t, err)
		if len(divOut) != gen {
			t.Fatalf("diverse prompt depth %d emitted %d tokens, want %d", depth, len(divOut), gen)
		}
		for i := range plainDiverse {
			if divOut[i] != plainDiverse[i] {
				t.Fatalf("diverse prompt depth %d token %d: MTP %d, greedy %d",
					depth, i, divOut[i], plainDiverse[i])
			}
		}
		t.Logf("diverse prompt=%d depth %d: %d/%d tokens match greedy, drafted=%d accepted=%d ratio=%.3f prefill=%.1fms decode=%.1fms tok/s=%.2f",
			len(diverseTokens), depth, gen, gen, divDrafted, divAccepted,
			float64(divAccepted)/float64(max(divDrafted, 1)),
			float64(divPrefill.Microseconds())/1000, float64(divDecode.Microseconds())/1000,
			float64(gen)/divDecode.Seconds())
	}
	// The adaptive controller must keep the greedy contract on the varied
	// prompt while it backs off from the full draft depth.
	if err := r.SetMTPAdaptiveDepth(true); err != nil {
		t.Fatalf("enable adaptive depth for diverse prompt: %v", err)
	}
	adaptOut, adaptDrafted, adaptAccepted, adaptPrefill, adaptDecode, err :=
		r.session.MTPDecodeTimed(diverseTokens, gen, 4)
	qwen4OK(t, err)
	if len(adaptOut) != gen {
		t.Fatalf("diverse adaptive emitted %d tokens, want %d", len(adaptOut), gen)
	}
	for i := range plainDiverse {
		if adaptOut[i] != plainDiverse[i] {
			t.Fatalf("diverse adaptive token %d: MTP %d, greedy %d", i, adaptOut[i], plainDiverse[i])
		}
	}
	t.Logf("diverse adaptive prompt=%d maxDraft=4: %d/%d tokens match greedy, drafted=%d accepted=%d prefill=%.1fms decode=%.1fms tok/s=%.2f",
		len(diverseTokens), gen, gen, adaptDrafted, adaptAccepted,
		float64(adaptPrefill.Microseconds())/1000, float64(adaptDecode.Microseconds())/1000,
		float64(gen)/adaptDecode.Seconds())
	if err := r.SetMTPAdaptiveDepth(false); err != nil {
		t.Fatalf("disable adaptive depth after diverse prompt: %v", err)
	}
}

// runQwen4BitwiseAB compares a fast prefill route against its opt-out arm and
// checks repeated default prefill determinism at 128, 512, and 2048 prompt rows.
func runQwen4BitwiseAB(t *testing.T, label, failureFormat string, setDisable func(*Qwen4ExpOptions, bool)) {
	t.Helper()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skipf("skipping real-model GPU %s gate in -short mode", label)
	}
	const capacity = 2048 + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	collect := func(disable bool) map[int][]float32 {
		opts := Options{PrefillChunk: qwen4FastPrefillRowCap}
		q4 := Qwen4ExpOptions{
			PrefillRowLimit: qwen4FastPrefillRowCap, PrefillFastNumerics: true,
		}
		setDisable(&q4, disable)
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity, opts, q4)
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		out := make(map[int][]float32, 3)
		for _, n := range []int{128, 512, 2048} {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:n])
			qwen4OK(t, err)
			out[n] = slices.Clone(logits)
		}
		return out
	}
	current := collect(false)
	legacy := collect(true)
	currentAgain := collect(false)
	for _, n := range []int{128, 512, 2048} {
		bad := 0
		repeated := 0
		var maxDiff float32
		for i := range current[n] {
			if current[n][i] != legacy[n][i] {
				bad++
				d := current[n][i] - legacy[n][i]
				if d < 0 {
					d = -d
				}
				if d > maxDiff {
					maxDiff = d
				}
			}
			if currentAgain[n][i] != current[n][i] {
				repeated++
			}
		}
		t.Logf("%s A/B prompt=%d differing logits=%d repeated_different=%d max_abs=%g",
			label, n, bad, repeated, maxDiff)
		if bad != 0 || repeated != 0 {
			t.Fatalf(failureFormat, n, bad, maxDiff, repeated)
		}
	}
}

// TestRealQwen4ExpPrefillMoEWideBitwise gates the P4 fast gfx1151 wide MoE
// output tile against its 256-thread narrow A/B arm at the production 128, 512,
// and 2048 prompt cells. The wide route keeps the fast IQ decode, codebook LDS
// tables, and one-stage activation/weight prefetch; every logit must match the
// narrow tiled route bit for bit, and a repeated default prefill must reproduce
// the same logits.
func TestRealQwen4ExpPrefillMoEWideBitwise(t *testing.T) {
	runQwen4BitwiseAB(t, "P4", "P4 wide logits differ from the narrow arm at prompt %d (%d values, max %g; repeated %d)", func(q4 *Qwen4ExpOptions, disable bool) {
		q4.DisableMoEF16Wide = disable
	})
}

// TestRealQwen4ExpPrefillDensePrefetchBitwise gates the P5.1 wide F16 dense
// route against its pre-P5.1 legacy A/B arm at the production 128, 512, and
// 2048 prompt cells. The production arm adds one-stage activation/weight
// register prefetch and the grouped wide-output raster order; the legacy arm
// keeps the one-stage blocking loop and weight-fastest launch order. Every
// logit must match bit for bit, and a repeated default prefill must reproduce
// the same logits.
func TestRealQwen4ExpPrefillDensePrefetchBitwise(t *testing.T) {
	runQwen4BitwiseAB(t, "P5.1", "P5.1 dense prefetch logits differ from the legacy arm at prompt %d (%d values, max %g; repeated %d)", func(q4 *Qwen4ExpOptions, disable bool) {
		q4.DisablePrefillDensePrefetch = disable
	})
}

// TestRealQwen4ExpPrefillHCMixRetileBitwise gates the P5.2 hyper-connection
// up/read-mix route against its pre-P5.2 lane-shuffle A/B arm at the
// production 128, 512, and 2048 prompt cells. The production arm stages the
// four-stream gates and residual rows for the vectorized epilogue and folds
// the scaled-SiLU input stage where the split path applies it; the legacy arm
// keeps the lane-shuffle epilogue and standalone HC_SCALE_SILU. Every logit
// must match bit for bit, and a repeated default prefill must reproduce the
// same logits.
func TestRealQwen4ExpPrefillHCMixRetileBitwise(t *testing.T) {
	runQwen4BitwiseAB(t, "P5.2", "P5.2 HC mix retile logits differ from the legacy arm at prompt %d (%d values, max %g; repeated %d)", func(q4 *Qwen4ExpOptions, disable bool) {
		q4.DisablePrefillHCMixRetile = disable
	})
}

// TestRealQwen4ExpPrefillGDNRowSplitBitwise gates the P5.4 fused
// per-value-head row-split recurrent prefill route against the prepared
// split-register A/B arm at the production 128, 512, and 2048 prompt cells and
// one 512-row chunk at prefix 2048. Every logit and state result must match
// bit for bit; the recorded plan routes also distinguish the two arms.
func TestRealQwen4ExpPrefillGDNRowSplitBitwise(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU P5.4 gate in -short mode")
	}
	const capacity = 2560 + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	if len(stream) < capacity {
		t.Fatalf("tokenized prompt too short: %d < %d", len(stream), capacity)
	}
	type gdnArm struct {
		logits map[string][]float32
		routes map[uint32]int
	}
	collect := func(legacy bool) gdnArm {
		opts := Options{PrefillChunk: qwen4FastPrefillRowCap}
		q4 := Qwen4ExpOptions{
			PrefillRowLimit: qwen4FastPrefillRowCap, PrefillFastNumerics: true,
			DisablePrefillGDNRowSplit: legacy,
		}
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity, opts, q4)
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		out := gdnArm{
			logits: make(map[string][]float32, 4),
			routes: make(map[uint32]int),
		}
		for _, n := range []int{128, 512, 2048} {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:n])
			qwen4OK(t, err)
			out.logits[fmt.Sprintf("prompt=%d", n)] = slices.Clone(logits)
		}
		qwen4OK(t, r.session.Reset())
		_, err = r.session.Prefill(stream[:2048], false)
		qwen4OK(t, err)
		logits, err := r.Forward(stream[2048:2560])
		qwen4OK(t, err)
		out.logits["depth=2048 chunk=512"] = slices.Clone(logits)
		for _, plans := range []map[int]*hip.Plan{
			r.session.prefillPlans, r.session.prefillPlansAlt, r.session.logitsPlans,
		} {
			for _, plan := range plans {
				for _, op := range plan.Ops() {
					if op.Code == hip.OpRecurrentChunk {
						out.routes[op.Route]++
					}
				}
			}
		}
		return out
	}
	current := collect(false)
	legacyArm := collect(true)
	currentAgain := collect(false)
	for _, name := range []string{"prompt=128", "prompt=512", "prompt=2048", "depth=2048 chunk=512"} {
		bad := 0
		repeated := 0
		var maxDiff float32
		for i := range current.logits[name] {
			if current.logits[name][i] != legacyArm.logits[name][i] {
				bad++
				d := current.logits[name][i] - legacyArm.logits[name][i]
				if d < 0 {
					d = -d
				}
				if d > maxDiff {
					maxDiff = d
				}
			}
			if currentAgain.logits[name][i] != current.logits[name][i] {
				repeated++
			}
		}
		t.Logf("P5.4 A/B %s differing_logits=%d repeated_different=%d max_abs=%g",
			name, bad, repeated, maxDiff)
		if bad != 0 || repeated != 0 {
			t.Fatalf("P5.4 GDN row-split logits differ at %s (%d values, max %g; repeated %d)",
				name, bad, maxDiff, repeated)
		}
	}
	if current.routes[hip.RouteGDNRowSplit] == 0 || current.routes[0] != 0 {
		t.Fatalf("default GDN plan routes = %v, want only row-split", current.routes)
	}
	if legacyArm.routes[0] == 0 || legacyArm.routes[hip.RouteGDNRowSplit] != 0 {
		t.Fatalf("legacy GDN plan routes = %v, want only default route 0", legacyArm.routes)
	}
	t.Logf("P5.4 GDN routes: default=%v legacy=%v", current.routes, legacyArm.routes)
}

// TestRealQwen4ExpPrefillQSAVariantNumerics gates the P5.3 software-pipelined
// dense and sparse QSA tiles against the pre-P5.3 dense WMMA and four-query
// sparse routes at the production 128, 512, and 2048 prompt cells and one
// 512-row chunk at prefix 2048. The fast routes use different reduction orders,
// so the gate checks repeated-prefill determinism, top-10 agreement, cosine
// similarity, greedy continuity, and logged logit deltas rather than bitwise
// equality.
func TestRealQwen4ExpPrefillQSAVariantNumerics(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU P5.3 gate in -short mode")
	}
	const capacity = 2560 + 64
	const prompt = 2560
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", prompt))
	qwen4OK(t, err)
	if len(stream) < prompt {
		t.Fatalf("tokenized prompt too short: %d < %d", len(stream), prompt)
	}
	stream = stream[:prompt]
	type qsaArm struct {
		logits map[string][]float32
		greedy map[string][]int32
	}
	collect := func(legacy bool) qsaArm {
		opts := Options{PrefillChunk: qwen4FastPrefillRowCap}
		q4 := Qwen4ExpOptions{
			PrefillRowLimit: qwen4FastPrefillRowCap, PrefillFastNumerics: true,
			DisablePrefillQSAPipeline: legacy,
		}
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity, opts, q4)
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		out := qsaArm{
			logits: make(map[string][]float32, 4),
			greedy: make(map[string][]int32, 4),
		}
		record := func(name string, logits []float32) {
			t.Helper()
			out.logits[name] = slices.Clone(logits)
			tokens := make([]int32, 16)
			next := logits
			for i := range tokens {
				tokens[i] = int32(qwen4Argmax(next))
				if i+1 == len(tokens) {
					break
				}
				next, err = r.Step(tokens[i])
				qwen4OK(t, err)
			}
			out.greedy[name] = tokens
		}
		for _, n := range []int{128, 512, 2048} {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:n])
			qwen4OK(t, err)
			record(fmt.Sprintf("prompt=%d", n), logits)
		}
		qwen4OK(t, r.session.Reset())
		_, err = r.session.Prefill(stream[:2048], false)
		qwen4OK(t, err)
		logits, err := r.Forward(stream[2048:2560])
		qwen4OK(t, err)
		record("depth=2048 chunk=512", logits)
		return out
	}
	current := collect(false)
	legacyArm := collect(true)
	currentAgain := collect(false)
	currentLogits, legacyLogits := current.logits, legacyArm.logits
	legacyGreedy := legacyArm.greedy
	cosine := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / math.Sqrt(na*nb)
	}
	top10 := func(a, b []float32) int {
		rank := func(x []float32) []int {
			idx := make([]int, len(x))
			for i := range idx {
				idx[i] = i
			}
			slices.SortStableFunc(idx, func(i, j int) int {
				return cmp.Compare(x[j], x[i])
			})
			return idx[:10]
		}
		seen := map[int]bool{}
		for _, i := range rank(a) {
			seen[i] = true
		}
		overlap := 0
		for _, i := range rank(b) {
			if seen[i] {
				overlap++
			}
		}
		return overlap
	}
	var failures []string
	anyDifferent := false
	for _, name := range []string{"prompt=128", "prompt=512", "prompt=2048", "depth=2048 chunk=512"} {
		repeated := 0
		bad := 0
		var maxDiff float32
		for i := range currentLogits[name] {
			if currentAgain.logits[name][i] != currentLogits[name][i] {
				repeated++
			}
			if currentLogits[name][i] != legacyLogits[name][i] {
				bad++
				d := currentLogits[name][i] - legacyLogits[name][i]
				if d < 0 {
					d = -d
				}
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
		if bad != 0 {
			anyDifferent = true
		}
		cos := cosine(legacyLogits[name], currentLogits[name])
		overlap := top10(legacyLogits[name], currentLogits[name])
		sameArg := qwen4Argmax(legacyLogits[name]) == qwen4Argmax(currentLogits[name])
		greedyEqual := slices.Equal(legacyGreedy[name], current.greedy[name])
		t.Logf("P5.3 QSA %s differing=%d max_abs=%g cosine=%.8f top10=%d/10 argmax_equal=%t greedy_equal=%t repeated_different=%d",
			name, bad, maxDiff, cos, overlap, sameArg, greedyEqual, repeated)
		if repeated != 0 {
			failures = append(failures, fmt.Sprintf("%s repeated prefill differs in %d logits", name, repeated))
		}
		if cos < 0.99 || overlap < 8 || !sameArg || !greedyEqual {
			failures = append(failures, fmt.Sprintf("%s drift: cosine %.8f top10 %d/10 argmax_equal %t greedy_equal %t",
				name, cos, overlap, sameArg, greedyEqual))
		}
	}
	if !anyDifferent {
		failures = append(failures, "default and legacy QSA arms produced identical logits; the pipeline option may not be wired")
	}
	for _, failure := range failures {
		t.Error(failure)
	}
}

// TestRealQwen4ExpPrefillLargeChunk gates the P5.5 long-chunk path at a
// 4096-token prompt: a single 4096-row submission takes the pre-budget dense
// split for the first 2048 rows and the sparse packed tile for the rest. The
// pre-existing F16 expert route's row placement is chunk-size sensitive, so the
// 4096-row arm is held to the 2048-row fast arm by cosine, argmax, and a
// 16-token greedy continuation; repeated large prefills, the unsplit QSA arm,
// and the pre-P5.5 raster arm must all match bit for bit.
func TestRealQwen4ExpPrefillLargeChunk(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU P5.5 gate in -short mode")
	}
	const prompt = 4096
	const capacity = prompt + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	if len(stream) < prompt {
		t.Fatalf("tokenized prompt too short: %d < %d", len(stream), prompt)
	}
	open := func(disableSplit bool) *Qwen4Runtime {
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity,
			Options{PrefillChunk: qwen4FastPrefillRowCap},
			Qwen4ExpOptions{
				PrefillRowLimit:             qwen4MaxPrefillChunk,
				PrefillFastNumerics:         true,
				DisablePrefillQSADenseSplit: disableSplit,
			})
		qwen4OK(t, err)
		return r
	}
	collect := func(r *Qwen4Runtime, chunk int, oldRaster bool) ([]float32, []int, []uint32, []int32) {
		t.Helper()
		if oldRaster {
			qwen4OK(t, os.Setenv("YUUKA_QWEN4_NO_DENSE_LARGE_RASTER", "1"))
		} else {
			qwen4OK(t, os.Unsetenv("YUUKA_QWEN4_NO_DENSE_LARGE_RASTER"))
		}
		qwen4OK(t, r.SetPrefillChunk(chunk))
		qwen4OK(t, r.session.Reset())
		logits, err := r.Forward(stream[:prompt])
		qwen4OK(t, err)
		var rows []int
		var routes []uint32
		for _, plans := range []map[int]*hip.Plan{
			r.session.prefillPlans, r.session.prefillPlansAlt,
		} {
			for planRows, plan := range plans {
				if planRows == 1 {
					continue
				}
				rows = append(rows, planRows)
				for _, op := range plan.Ops() {
					if op.Code == hip.OpQSAAttention {
						routes = append(routes, op.Route)
					}
				}
			}
		}
		slices.Sort(rows)
		if len(routes) == 0 {
			t.Fatal("large-chunk plan has no QSA attention operations")
		}
		next := logits
		greedy := make([]int32, 16)
		for i := range greedy {
			greedy[i] = qwen4Argmax(next)
			if i+1 == len(greedy) {
				break
			}
			next, err = r.Step(greedy[i])
			qwen4OK(t, err)
		}
		return slices.Clone(logits), rows, routes, greedy
	}
	r := open(false)
	defer func() { qwen4OK(t, r.Close()) }()
	base, baseRows, baseRoutes, baseGreedy := collect(r, 2048, false)
	large, largeRows, largeRoutes, largeGreedy := collect(r, 4096, false)
	again, _, _, _ := collect(r, 4096, false)
	oldRaster, _, _, _ := collect(r, 4096, true)
	qwen4OK(t, os.Unsetenv("YUUKA_QWEN4_NO_DENSE_LARGE_RASTER"))
	if r.PrefillChunk() != 4096 {
		t.Fatalf("chunk after large resize = %d, want 4096", r.PrefillChunk())
	}
	if !slices.Equal(baseRows, []int{2048, 2048}) || !slices.Equal(largeRows, []int{4096}) {
		t.Fatalf("plan rows: 2048 arm=%v, 4096 arm=%v", baseRows, largeRows)
	}
	repeated, rasterDiffering, maxAbs := 0, 0, float32(0)
	var dot, normA, normB float64
	for i := range base {
		d := base[i] - large[i]
		dot += float64(base[i]) * float64(large[i])
		normA += float64(base[i]) * float64(base[i])
		normB += float64(large[i]) * float64(large[i])
		if d < 0 {
			d = -d
		}
		if d > maxAbs {
			maxAbs = d
		}
		if again[i] != large[i] {
			repeated++
		}
		if oldRaster[i] != large[i] {
			rasterDiffering++
		}
	}
	cosine := dot / math.Sqrt(normA*normB)
	baseArg, largeArg := qwen4Argmax(base), qwen4Argmax(large)
	t.Logf("P5.5 large chunk prompt=%d cosine=%.8f max_abs=%g argmax=%d/%d greedy_equal=%t repeated_different=%d raster_different=%d routes=%v/%v",
		prompt, cosine, maxAbs, baseArg, largeArg, slices.Equal(baseGreedy, largeGreedy),
		repeated, rasterDiffering, baseRoutes, largeRoutes)
	if repeated != 0 || rasterDiffering != 0 {
		t.Fatalf("large-chunk A/B arms differ: repeated=%d raster=%d", repeated, rasterDiffering)
	}
	if cosine < 0.99 || baseArg != largeArg || !slices.Equal(baseGreedy, largeGreedy) {
		t.Fatalf("large-chunk fast drift exceeds the gate: cosine %.8f argmax %d/%d greedy_equal=%t",
			cosine, baseArg, largeArg, slices.Equal(baseGreedy, largeGreedy))
	}
	for _, route := range append(baseRoutes, largeRoutes...) {
		if route != 0 {
			t.Fatalf("QSA route = %d, want default route 0", route)
		}
	}

	// The unsplit QSA A/B arm keeps the P5.3 whole-window choice and must stay
	// bit-identical to the dense split on the real checkpoint.
	unsplitRuntime := open(true)
	defer func() { qwen4OK(t, unsplitRuntime.Close()) }()
	unsplit, _, unsplitRoutes, _ := collect(unsplitRuntime, 4096, false)
	for i := range large {
		if unsplit[i] != large[i] {
			t.Fatalf("QSA dense split changed logit %d: split=%g unsplit=%g", i, large[i], unsplit[i])
		}
	}
	for _, route := range unsplitRoutes {
		if route != hip.RouteQSAPipeUnsplit {
			t.Fatalf("unsplit QSA route = %d, want %d", route, hip.RouteQSAPipeUnsplit)
		}
	}
}

// TestRealQwen4ExpPrefillSharedOverlapBitwise gates the P5.6 side-stream
// shared-expert overlap at the production 128, 512, and 2048 prompt cells.
// The overlap moves the shared Q8_0 gate/up and down operations onto the side
// stream while the routed experts run on the main stream, joining before the
// reduce. Every logit must match the serial arm bit for bit, repeated overlap
// prefills must match, the plan op sequence must be identical, and the
// registered side ranges must cover the shared operations on the overlap arm
// and none on the serial arm.
func TestRealQwen4ExpPrefillSharedOverlapBitwise(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU P5.6 gate in -short mode")
	}
	const capacity = 2048 + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	if len(stream) < 2048 {
		t.Fatalf("tokenized prompt too short: %d < 2048", len(stream))
	}
	type opKey struct {
		code, flags, route uint32
		n                  [6]int64
		u                  [4]uint32
	}
	type overlapArm struct {
		logits map[int][]float32
		keys   map[int][]opKey
		ranges map[int][]hip.ParallelRange
	}
	collect := func(disable bool) overlapArm {
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity,
			Options{PrefillChunk: qwen4FastPrefillRowCap},
			Qwen4ExpOptions{
				PrefillRowLimit: qwen4FastPrefillRowCap, PrefillFastNumerics: true,
				DisablePrefillSharedExpertOverlap: disable,
			})
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		if disable && r.model.sideStream != nil {
			t.Fatal("serial arm opened a side stream")
		}
		if !disable && r.model.sideStream == nil {
			t.Fatal("overlap arm has no side stream")
		}
		out := overlapArm{
			logits: make(map[int][]float32, 3),
			keys:   make(map[int][]opKey, 3),
			ranges: make(map[int][]hip.ParallelRange, 3),
		}
		for _, n := range []int{128, 512, 2048} {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:n])
			qwen4OK(t, err)
			out.logits[n] = slices.Clone(logits)
			plan := r.session.prefillPlans[n]
			if plan == nil {
				t.Fatalf("missing prefill plan for %d rows", n)
			}
			ops := plan.Ops()
			keys := make([]opKey, len(ops))
			for i, op := range ops {
				keys[i] = opKey{
					code: op.Code, flags: op.Flags, route: op.Route,
					n: op.N, u: op.U,
				}
			}
			out.keys[n] = keys
			ranges := plan.ParallelRanges()
			out.ranges[n] = ranges
			for ri, rg := range ranges {
				if rg.Begin < 0 || rg.Begin >= rg.End || rg.End > rg.Join ||
					rg.Join >= plan.OpCount() {
					t.Fatalf("invalid parallel range %d at %d rows: %+v (ops=%d)",
						ri, n, rg, plan.OpCount())
				}
				if ops[rg.Begin].Code != hip.OpGemmSwigluQ8Tiled ||
					ops[rg.End-1].Code != hip.OpGemm {
					t.Fatalf("range %d at %d rows does not cover the shared Q8 pair: begin=%s end=%s",
						ri, n, ops[rg.Begin].Name(), ops[rg.End-1].Name())
				}
			}
		}
		return out
	}
	current := collect(false)
	serial := collect(true)
	currentAgain := collect(false)
	for _, n := range []int{128, 512, 2048} {
		qwen4Bitwise(t, current.logits[n], serial.logits[n])
		qwen4Bitwise(t, current.logits[n], currentAgain.logits[n])
		if !slices.Equal(current.keys[n], serial.keys[n]) {
			t.Fatalf("overlap changed the %d-row plan op sequence", n)
		}
		if len(current.ranges[n]) == 0 {
			t.Fatalf("overlap plan has no side ranges at %d rows", n)
		}
		if len(serial.ranges[n]) != 0 {
			t.Fatalf("serial plan has %d side ranges at %d rows",
				len(serial.ranges[n]), n)
		}
		t.Logf("P5.6 overlap prompt=%d ranges=%d ops=%d bitwise=equal",
			n, len(current.ranges[n]), len(current.keys[n]))
	}
}

// TestRealQwen4ExpPrefillMoEOutF16Numerics gates the P6 F16 routed-expert
// down rows and vectorized half-read reduce against the FP32 opt-out arm at
// the production 128, 512, and 2048 prompt cells. The F16 rows change rounding,
// so the gate checks repeated-prefill determinism, cosine similarity (>= 0.99
// as in the other fast-route variant gate), top-10 agreement, identical argmax
// and greedy continuation, and that the arms actually select different reduce
// flags.
func TestRealQwen4ExpPrefillMoEOutF16Numerics(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU P6 F16 MoE output gate in -short mode")
	}
	const capacity = 2048 + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	if len(stream) < 2048 {
		t.Fatalf("tokenized prompt too short: %d < 2048", len(stream))
	}
	type outArm struct {
		logits map[int][]float32
		greedy map[int][]int32
		f16    map[int]int
	}
	collect := func(disable bool) outArm {
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity,
			Options{PrefillChunk: qwen4FastPrefillRowCap},
			Qwen4ExpOptions{
				PrefillRowLimit: qwen4FastPrefillRowCap, PrefillFastNumerics: true,
				DisablePrefillMoEOutF16: disable,
			})
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		out := outArm{
			logits: make(map[int][]float32, 3),
			greedy: make(map[int][]int32, 3),
			f16:    make(map[int]int, 3),
		}
		for _, n := range []int{128, 512, 2048} {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:n])
			qwen4OK(t, err)
			out.logits[n] = slices.Clone(logits)
			greedy := make([]int32, 16)
			next := logits
			for i := range greedy {
				greedy[i] = int32(qwen4Argmax(next))
				if i+1 == len(greedy) {
					break
				}
				next, err = r.Step(greedy[i])
				qwen4OK(t, err)
			}
			out.greedy[n] = greedy
			plan := r.session.prefillPlans[n]
			if plan == nil {
				t.Fatalf("missing prefill plan for %d rows", n)
			}
			count := 0
			for _, op := range plan.Ops() {
				if op.Code == hip.OpMoEReduceHCCombineQ8 {
					if op.Flags&hip.MoEF16FlagOutF16 != 0 {
						count++
					}
				}
			}
			out.f16[n] = count
		}
		return out
	}
	current := collect(false)
	fp32Arm := collect(true)
	currentAgain := collect(false)
	cosine := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / math.Sqrt(na*nb)
	}
	top10 := func(a, b []float32) int {
		rank := func(x []float32) []int {
			idx := make([]int, len(x))
			for i := range idx {
				idx[i] = i
			}
			slices.SortStableFunc(idx, func(i, j int) int {
				return cmp.Compare(x[j], x[i])
			})
			return idx[:10]
		}
		seen := map[int]bool{}
		for _, i := range rank(a) {
			seen[i] = true
		}
		overlap := 0
		for _, i := range rank(b) {
			if seen[i] {
				overlap++
			}
		}
		return overlap
	}
	var failures []string
	anyDifferent := false
	for _, n := range []int{128, 512, 2048} {
		repeated, bad := 0, 0
		var maxDiff float32
		for i := range current.logits[n] {
			if currentAgain.logits[n][i] != current.logits[n][i] {
				repeated++
			}
			if current.logits[n][i] != fp32Arm.logits[n][i] {
				bad++
				d := current.logits[n][i] - fp32Arm.logits[n][i]
				if d < 0 {
					d = -d
				}
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
		if bad != 0 {
			anyDifferent = true
		}
		cos := cosine(fp32Arm.logits[n], current.logits[n])
		overlap := top10(fp32Arm.logits[n], current.logits[n])
		sameArg := qwen4Argmax(fp32Arm.logits[n]) == qwen4Argmax(current.logits[n])
		greedyEqual := slices.Equal(fp32Arm.greedy[n], current.greedy[n])
		t.Logf("P6 F16 MoE output prompt=%d differing=%d max_abs=%g cosine=%.8f top10=%d/10 argmax_equal=%t greedy_equal=%t repeated_different=%d f16_flags=(%d,%d)",
			n, bad, maxDiff, cos, overlap, sameArg, greedyEqual, repeated, current.f16[n], fp32Arm.f16[n])
		if repeated != 0 {
			failures = append(failures, fmt.Sprintf("prompt %d repeated prefill differs in %d logits", n, repeated))
		}
		if cos < 0.99 || overlap < 8 || !sameArg || !greedyEqual {
			failures = append(failures, fmt.Sprintf("prompt %d drift: cosine %.8f top10 %d/10 argmax_equal %t greedy_equal %t",
				n, cos, overlap, sameArg, greedyEqual))
		}
		if current.f16[n] == 0 || fp32Arm.f16[n] != 0 {
			failures = append(failures, fmt.Sprintf("prompt %d reduce F16 flags default=%d opt-out=%d",
				n, current.f16[n], fp32Arm.f16[n]))
		}
	}
	if !anyDifferent {
		failures = append(failures, "default and FP32 MoE output arms produced identical logits; the option may not be wired")
	}
	for _, failure := range failures {
		t.Error(failure)
	}
}

// TestRealQwen4ExpPrefillPairWideBitwise gates the P6 64-output paired
// beta/alpha kernel at the production 128, 512, and 2048 prompt cells. The
// default selects the wide route (and schedules the pair before the other GDN
// projections) while DisablePrefillPairWide keeps route 0 after the other
// projections; every logit must match route 0 bit for bit, repeated wide
// prefills must match, and the recorded pair routes must distinguish the arms.
func TestRealQwen4ExpPrefillPairWideBitwise(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU P6 gate in -short mode")
	}
	const capacity = 2048 + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	if len(stream) < 2048 {
		t.Fatalf("tokenized prompt too short: %d < 2048", len(stream))
	}
	type pairArm struct {
		logits map[int][]float32
		routes map[int]map[uint32]int
	}
	collect := func(disable bool) pairArm {
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity,
			Options{PrefillChunk: qwen4FastPrefillRowCap},
			Qwen4ExpOptions{
				PrefillRowLimit: qwen4FastPrefillRowCap, PrefillFastNumerics: true,
				DisablePrefillPairWide: disable,
			})
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		out := pairArm{
			logits: make(map[int][]float32, 3),
			routes: make(map[int]map[uint32]int, 3),
		}
		for _, n := range []int{128, 512, 2048} {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:n])
			qwen4OK(t, err)
			out.logits[n] = slices.Clone(logits)
			plan := r.session.prefillPlans[n]
			if plan == nil {
				t.Fatalf("missing prefill plan for %d rows", n)
			}
			routes := make(map[uint32]int)
			for _, op := range plan.Ops() {
				if op.Code == hip.OpPrefillQ8Pair {
					routes[op.Route]++
				}
			}
			out.routes[n] = routes
		}
		return out
	}
	current := collect(false)
	route0 := collect(true)
	currentAgain := collect(false)
	for _, n := range []int{128, 512, 2048} {
		qwen4Bitwise(t, current.logits[n], route0.logits[n])
		qwen4Bitwise(t, current.logits[n], currentAgain.logits[n])
		if current.routes[n][hip.RoutePrefillPairWide] == 0 ||
			current.routes[n][0] != 0 {
			t.Fatalf("wide pair routes at %d rows = %v", n, current.routes[n])
		}
		if route0.routes[n][0] == 0 || route0.routes[n][hip.RoutePrefillPairWide] != 0 {
			t.Fatalf("route-0 pair routes at %d rows = %v", n, route0.routes[n])
		}
		if current.routes[n][hip.RoutePrefillPairWide] != route0.routes[n][0] {
			t.Fatalf("pair op counts at %d rows: wide=%d route0=%d", n,
				current.routes[n][hip.RoutePrefillPairWide], route0.routes[n][0])
		}
		t.Logf("P6 pair-wide prompt=%d wide_routes=%v route0_routes=%v bitwise=equal",
			n, current.routes[n], route0.routes[n])
	}
}

// TestRealQwen4ExpPrefillW8A8Bitwise gates the P3 fast gfx1151 route against
// its P2.4 A/B arm at the production 128, 512, and 2048 prompt cells. The
// tiled Q8 producers, fused HC F16 down projection, and F16 up/read-mix input
// must leave every logit bit-identical to the row-major direct plan.
func TestRealQwen4ExpPrefillW8A8Bitwise(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU P3 gate in -short mode")
	}
	const capacity = 2048 + 64
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	collect := func(disable bool) map[int][]float32 {
		opts := Options{PrefillChunk: qwen4FastPrefillRowCap}
		q4 := Qwen4ExpOptions{
			PrefillRowLimit: qwen4FastPrefillRowCap, PrefillFastNumerics: true,
			DisablePrefillW8A8: disable,
		}
		r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity, opts, q4)
		qwen4OK(t, err)
		defer func() { qwen4OK(t, r.Close()) }()
		out := make(map[int][]float32, 3)
		for _, n := range []int{128, 512, 2048} {
			qwen4OK(t, r.session.Reset())
			logits, err := r.Forward(stream[:n])
			qwen4OK(t, err)
			out[n] = slices.Clone(logits)
		}
		return out
	}
	fast := collect(false)
	direct := collect(true)
	for _, n := range []int{128, 512, 2048} {
		bad := 0
		var maxDiff float32
		for i := range fast[n] {
			if fast[n][i] != direct[n][i] {
				bad++
				d := fast[n][i] - direct[n][i]
				if d < 0 {
					d = -d
				}
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
		t.Logf("P3 A/B prompt=%d differing logits=%d max_abs=%g", n, bad, maxDiff)
		if bad != 0 {
			t.Fatalf("P3 fast logits differ from the P2.4 arm at prompt %d (%d values, max %g)",
				n, bad, maxDiff)
		}
	}
}
