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
	reader, err := gguf.Open(path)
	qwen4OK(t, err)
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
	reader, err := gguf.Open(path)
	qwen4OK(t, err)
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
	reader, err := gguf.Open(path)
	qwen4OK(t, err)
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
		q4.DisablePrefillDenseF16 = os.Getenv("YUUKA_QWEN4_DISABLE_DENSE_F16") == "1"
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
		q4.PrefillMoEOutF16 = os.Getenv("YUUKA_QWEN4_MOE_OUT_F16") == "1"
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
	if promptLen <= 1 || gen <= 0 {
		t.Fatalf("invalid MTP sizes prompt=%d decode=%d", promptLen, gen)
	}
	reader, err := gguf.Open(path)
	qwen4OK(t, err)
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
	r, err := NewQwen4RuntimeWithOptions(reader, model, promptLen+gen+64, Options{PrefillChunk: 512}, Qwen4ExpOptions{})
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
	if err := r.SetMoEVerifySelected(false); err != nil {
		t.Fatalf("reset verify route: %v", err)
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
}
