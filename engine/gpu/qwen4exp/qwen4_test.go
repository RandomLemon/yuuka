//go:build hip && linux

package qwen4exp

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
	hiproute "github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	qwen4ref "github.com/yuuka-ai/yuuka/model/qwen4exp/ref"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
)

// qwen4OK is the shared fatal assertion under this package's name. The
// implementation is gputest.OK: a model-open, weight-upload, allocation, or ABI
// failure fails the test instead of skipping it.
func qwen4OK(t *testing.T, err error) { gputest.OK(t, err) }

// qwen4ExpertRouteEnv returns the routed-expert prefill route selected by
// YUUKA_QWEN4_EXPERT_ROUTE for benchmark and differential runs. The empty
// value and "auto" keep the measured dispatch; an unknown value fails instead
// of silently profiling another route.
func qwen4ExpertRouteEnv(t testing.TB) hiproute.MoEPrefillRoute {
	t.Helper()
	switch route := os.Getenv("YUUKA_QWEN4_EXPERT_ROUTE"); route {
	case "", "auto":
		return hiproute.MoEPrefillRouteAuto
	case "mmq":
		return hiproute.MoEPrefillRouteMMQ
	case "q8":
		return hiproute.MoEPrefillRouteQ8
	case "f32":
		return hiproute.MoEPrefillRouteF32
	case "f16":
		return hiproute.MoEPrefillRouteF16
	default:
		t.Fatalf("YUUKA_QWEN4_EXPERT_ROUTE=%q is not auto, mmq, q8, f32, or f16", route)
		return hiproute.MoEPrefillRouteAuto
	}
}

// qwen4RequireHIP is the shared device probe under this package's name. The
// implementation is gputest.RequireHIP, the only place a GPU test may skip on
// an error; it probes once per process instead of once per test.
func qwen4RequireHIP(t *testing.T) { gputest.RequireHIP(t) }

func qwen4Load(t *testing.T, path string) (*gguf.Reader, *modelqwen4exp.Model) {
	t.Helper()
	reader, err := gguf.Open(path)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, reader.Close()) })
	model, err := modelqwen4exp.Load(reader)
	qwen4OK(t, err)
	return reader, model
}

func qwen4Fixture(t *testing.T, omit ...string) (*gguf.Reader, *modelqwen4exp.Model) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "modelqwen4exp.gguf")
	qwen4OK(t, fixture.WriteTinyQwen4Exp4Layer(path, omit...))
	return qwen4Load(t, path)
}

func qwen4Argmax(x []float32) int32 {
	return int32(slices.Index(x, slices.Max(x)))
}

func qwen4Compare(t *testing.T, got, want []float32, limit float64) float64 {
	t.Helper()
	if len(got) != len(want) || len(got) == 0 {
		t.Fatalf("logit or trace length %d, want %d", len(got), len(want))
	}
	var worst float64
	for i, v := range got {
		delta := math.Abs(float64(v) - float64(want[i]))
		if !(delta <= limit) {
			t.Fatalf("element %d: got %.8g, want %.8g, delta %.4g > %.4g", i, v, want[i], delta, limit)
		}
		worst = max(worst, delta)
	}
	return worst
}

func qwen4Bitwise(t *testing.T, a, b []float32) {
	t.Helper()
	qwen4Compare(t, a, b, 0)
	for i, value := range a {
		if math.Float32bits(value) != math.Float32bits(b[i]) {
			t.Fatalf("element %d differs bitwise", i)
		}
	}
}

func qwen4Tokens(n int) []int32 {
	tokens := make([]int32, n)
	for i := range tokens {
		if i%17 == 0 || i == 4 {
			tokens[i] = 256
		} else {
			tokens[i] = int32((i*37 + i/11 + 3) % 256)
		}
	}
	return tokens
}

func qwen4CPUTrace(t *testing.T, model *modelqwen4exp.Model, state *qwen4ref.State, tokens []int32) ([]float32, [][]float32) {
	t.Helper()
	last := state.Pos + len(tokens) - 1
	layers := make([][]float32, len(model.Layers))
	logits, err := qwen4ref.ForwardTrace(model, tokens, state, qwen4ref.Trace{
		Layer: func(pos, layer int, residual []float32) {
			if pos == last {
				layers[layer] = slices.Clone(residual)
			}
		},
	})
	qwen4OK(t, err)
	return logits, layers
}

func TestQwen4ValidateAndMemoryGate(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	_, err := qwen4Weights(model, 16)
	qwen4OK(t, err)
	if _, err := qwen4Weights(model, 15); err == nil || !strings.Contains(err.Error(), "ratio 4") {
		t.Fatalf("wanted compression ratio rejection, got %v", err)
	}
	for _, dtype := range []tensor.DType{tensor.IQ3XXS, tensor.Q2_0} {
		saved := model.Embedding.DType
		model.Embedding.DType = dtype
		_, err := qwen4Weights(model, 16)
		model.Embedding.DType = saved
		if err == nil || !strings.Contains(err.Error(), "unsupported HIP dtype") {
			t.Fatalf("wanted dense dtype %v rejection, got %v", dtype, err)
		}
	}
	usage := Qwen4MemoryUsage{BackboneDeviceBytes: 90, ActivationBytes: 5, TotalDeviceBytes: 95}
	if err := admitQwen4Memory(usage, 100, 200); err == nil || !strings.Contains(err.Error(), "reserve=10") {
		t.Fatalf("wanted UMA reserve rejection, got %v", err)
	}
	if err := admitQwen4Memory(usage, 200, 94); err == nil {
		t.Fatal("admission ignored the device total")
	}
	qwen4OK(t, admitQwen4Memory(usage, 200, 95))
	usage.PackedHCDownBytes = 10
	usage.TotalDeviceBytes += usage.PackedHCDownBytes
	if err := admitQwen4Memory(usage, 200, 100); err == nil || !strings.Contains(err.Error(), "packed_hc_down=10") {
		t.Fatalf("admission did not report the packed HC down budget: %v", err)
	}
	if _, err := OpenQwen4(model, core.Options{BlockSize: 16, Blocks: 4},
		Qwen4ExpOptions{PackedHCDown: true}); err == nil ||
		!strings.Contains(err.Error(), "capability unavailable") ||
		!strings.Contains(err.Error(), "10240 by 320") {
		t.Fatalf("packed HC down did not reject the fixture geometry with a capability error: %v", err)
	}
	if _, err := OpenQwen4(model, core.Options{
		BlockSize: 16, Blocks: 4, ForceMoEQ8: true,
	}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{MoE: MoETuning{ExpertRoute: hiproute.MoEPrefillRouteMMQ}}}); err == nil || !strings.Contains(err.Error(), "cannot be combined") {
		t.Fatalf("forced expert route did not reject the legacy A/B flag: %v", err)
	}
}

func TestQwen4PackedHCDownAdmission(t *testing.T) {
	const packedBytes = 10
	for _, tt := range []struct {
		name       string
		opts       Qwen4ExpOptions
		rows       int
		native     bool
		weightSize uint64
		want       uint64
		wantErr    string
	}{
		{name: "auto", rows: 32, native: true, weightSize: packedBytes, want: packedBytes},
		{name: "short chunk", rows: 31, native: true, weightSize: packedBytes},
		{name: "unsupported native capability", rows: 512, weightSize: packedBytes},
		{name: "ineligible weights", rows: 512, native: true},
		{name: "disabled", opts: Qwen4ExpOptions{DisablePackedHCDown: true}, rows: 32, native: true, weightSize: packedBytes},
		{name: "required native capability", opts: Qwen4ExpOptions{PackedHCDown: true}, rows: 32,
			weightSize: packedBytes, wantErr: "native gfx1151"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := selectQwen4PackedHCDown(tt.opts, tt.rows, tt.native, tt.weightSize)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("packed HC down selection error %v, want %q", err, tt.wantErr)
				}
				return
			}
			qwen4OK(t, err)
			if got != tt.want {
				t.Fatalf("selected %d packed bytes, want %d", got, tt.want)
			}
		})
	}

	base := Qwen4MemoryUsage{BackboneDeviceBytes: 90, ActivationBytes: 5, TotalDeviceBytes: 95}
	withPacked := base
	withPacked.PackedHCDownBytes = packedBytes
	withPacked.TotalDeviceBytes += packedBytes
	const uploadBytes = 4
	for _, tt := range []struct {
		name        string
		available   uint64
		deviceTotal uint64
		required    bool
		want        Qwen4MemoryUsage
		wantErr     string
	}{
		{name: "fits at UMA limit", available: 121, deviceTotal: 200, want: withPacked},
		{name: "upload staging exceeds packed UMA budget", available: 120, deviceTotal: 200, want: base},
		{name: "packed exceeds device capacity", available: 200, deviceTotal: 108, want: base},
		{name: "original exceeds device capacity", available: 200, deviceTotal: 98,
			wantErr: "packed_hc_down=0"},
		{name: "required packed exceeds budget", available: 120, deviceTotal: 200, required: true,
			wantErr: "packed_hc_down=10"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := admitQwen4Load(base, packedBytes, 0, uploadBytes, tt.available, tt.deviceTotal, tt.required, false)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("admission error %v, want %q", err, tt.wantErr)
				}
				return
			}
			qwen4OK(t, err)
			if got != tt.want {
				t.Fatalf("resident budget %+v, want %+v", got, tt.want)
			}
		})
	}
}

// TestQwen4GPUStagedWeightUpload pins that the model's device and stream upload
// a packed tensor larger than the chunk through the shared bounded uploader
// without changing a byte, including the trailing partial chunk. The chunk loop
// itself is covered in engine/gpu/core.
func TestQwen4GPUStagedWeightUpload(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	r, err := NewQwen4Runtime(model, 16)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	const chunk = 4096
	want := make([]byte, 3*chunk+193)
	for i := range want {
		want[i] = byte(i*37 + i/113)
	}
	m := r.Model
	uploader, err := core.NewUploader(m.Device, m.Stream, chunk, len(want))
	qwen4OK(t, err)
	defer func() { qwen4OK(t, uploader.Close()) }()
	if uploader.Stage() == nil {
		t.Fatal("an upload larger than the chunk did not get a staging buffer")
	}
	dst, err := m.Device.Alloc(uint64(len(want)))
	qwen4OK(t, err)
	defer func() { qwen4OK(t, dst.Close()) }()
	qwen4OK(t, uploader.Upload(dst, want))
	got := make([]byte, len(want))
	qwen4OK(t, m.Device.Download(got, dst))
	if !bytes.Equal(got, want) {
		t.Fatal("staged device upload changed packed bytes or the trailing chunk")
	}
}

func TestQwen4GPUMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	for _, tc := range []struct {
		dtype tensor.DType
		kv    memory.KVFormat
		limit float64
	}{{tensor.F32, memory.KVF32, tolerances.Qwen4LogitMaxAbs}, {tensor.F16, memory.KVF16, tolerances.Qwen4KVF16LogitMaxAbs}} {
		t.Run(tc.dtype.String(), func(t *testing.T) {
			cpu, err := qwen4ref.NewStateWithFormat(model.Config, 64, tc.kv)
			qwen4OK(t, err)
			gpu, err := NewQwen4RuntimeWithKVType(model, 64, tc.dtype)
			qwen4OK(t, err)
			defer func() { qwen4OK(t, gpu.Close()) }()
			tokens := qwen4Tokens(21)
			want, wantLayers := qwen4CPUTrace(t, model, cpu, tokens)
			got, layers, err := gpu.ForwardTrace(tokens)
			qwen4OK(t, err)
			if len(layers) != len(wantLayers) {
				t.Fatalf("trace has %d layers, want %d", len(layers), len(wantLayers))
			}
			for i := range layers {
				t.Logf("layer %d max abs %.4g", i, qwen4Compare(t, layers[i], wantLayers[i], tc.limit))
			}
			t.Logf("logits max abs %.4g", qwen4Compare(t, got, want, tc.limit))
			for i := range 8 {
				next := qwen4Argmax(want)
				if qwen4Argmax(got) != next {
					t.Fatalf("greedy step %d differs: %d vs %d", i, qwen4Argmax(got), next)
				}
				got, err = gpu.Step(next)
				qwen4OK(t, err)
				want, err = qwen4ref.Step(model, next, cpu)
				qwen4OK(t, err)
				qwen4Compare(t, got, want, tc.limit)
			}
		})
	}
}

func qwen4FusedMTPFixture(t *testing.T) (*gguf.Reader, *modelqwen4exp.Model) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "qwen4exp-fused-mtp.gguf")
	qwen4OK(t, fixture.WriteTinyQwen4ExpFusedMTP(path))
	return qwen4Load(t, path)
}

// TestQwen4FusedMTPDecodeMatchesCPU uploads the row views of the fused
// projections and uploads the MTP draft block to the device.
func TestQwen4FusedMTPDecodeMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4FusedMTPFixture(t)
	specs, err := qwen4Weights(model, 16)
	qwen4OK(t, err)
	for _, name := range []string{"blk.0.hc_attn_down_inject.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"} {
		if _, ok := reader.Tensor(name); !ok {
			t.Fatalf("fixture lost the fused tensor %q", name)
		}
	}
	for _, name := range []string{"blk.0.hc_attn_down.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_beta.weight"} {
		if _, ok := reader.Tensor(name); ok {
			t.Fatalf("split tensor %q must not exist in the fused fixture", name)
		}
	}
	injectUploaded, mtpUploaded := false, false
	for _, spec := range specs {
		switch spec.name {
		case "blk.3.nextn.eh_proj.weight", "blk.3.attn_q.weight":
			mtpUploaded = true
		case "blk.0.hc_attn_inject.weight":
			injectUploaded = true
			inject := model.Layers[0].AttnHC.Inject
			if spec.dtype != inject.DType || spec.bytes() != uint64(len(inject.Data)) {
				t.Fatalf("inject upload is %d bytes of %s, want the %d-byte row view",
					spec.bytes(), spec.dtype, len(inject.Data))
			}
		}
	}
	if !injectUploaded {
		t.Fatal("the fused injection row view was not uploaded")
	}
	if !mtpUploaded {
		t.Fatal("the MTP draft block was not uploaded")
	}
	for _, tc := range []struct {
		dtype tensor.DType
		kv    memory.KVFormat
		limit float64
	}{{tensor.F32, memory.KVF32, tolerances.Qwen4LogitMaxAbs}, {tensor.F16, memory.KVF16, tolerances.Qwen4KVF16LogitMaxAbs}} {
		t.Run(tc.dtype.String(), func(t *testing.T) {
			cpu, err := qwen4ref.NewStateWithFormat(model.Config, 64, tc.kv)
			qwen4OK(t, err)
			gpu, err := NewQwen4RuntimeWithKVType(model, 64, tc.dtype)
			qwen4OK(t, err)
			defer func() { qwen4OK(t, gpu.Close()) }()
			tokens := qwen4Tokens(21)
			want, wantLayers := qwen4CPUTrace(t, model, cpu, tokens)
			got, layers, err := gpu.ForwardTrace(tokens)
			qwen4OK(t, err)
			if len(layers) != len(wantLayers) || len(layers) != len(model.Layers) {
				t.Fatalf("trace has %d layers, want %d", len(layers), len(wantLayers))
			}
			for i := range layers {
				t.Logf("layer %d max abs %.4g", i, qwen4Compare(t, layers[i], wantLayers[i], tc.limit))
			}
			t.Logf("logits max abs %.4g", qwen4Compare(t, got, want, tc.limit))
			for i := range 8 {
				next := qwen4Argmax(want)
				if qwen4Argmax(got) != next {
					t.Fatalf("greedy step %d differs: %d vs %d", i, qwen4Argmax(got), next)
				}
				got, err = gpu.Step(next)
				qwen4OK(t, err)
				want, err = qwen4ref.Step(model, next, cpu)
				qwen4OK(t, err)
				qwen4Compare(t, got, want, tc.limit)
			}
		})
	}
}

// TestQwen4FusedMTPPrefillMatchesCPU pins the prefill row cap and the
// decoded-precision routes it selects.
func TestQwen4FusedMTPPrefillMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	const capacity = 160
	cpu, err := qwen4ref.NewStateWithFormat(model.Config, capacity, memory.KVF16)
	qwen4OK(t, err)
	gpu, err := NewQwen4RuntimeWithOptions(model, capacity, core.Options{PrefillChunk: qwen4PrefillRowCap + 5}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gpu.Close()) }()
	if got := gpu.PrefillChunk(); got != qwen4PrefillRowCap {
		t.Fatalf("prefill chunk %d, want the %d-row cap", got, qwen4PrefillRowCap)
	}
	tokens := qwen4Tokens(21)
	want, _ := qwen4CPUTrace(t, model, cpu, tokens)
	got, err := gpu.Forward(tokens)
	qwen4OK(t, err)
	qwen4Compare(t, got, want, tolerances.Qwen4KVF16LogitMaxAbs)
	planned := 0
	for key, plan := range planEntries(gpu.Session.plans.Production()) {
		if key.Rows > qwen4PrefillRowCap {
			t.Fatalf("%d-row plan exceeds the prefill cap", key.Rows)
		}
		for _, op := range plan.Ops() {
			if op.Code == opinfo.OpGemv && op.Route == opinfo.RouteGemvBatch &&
				op.N[1] == model.Config.HCCount {
				planned++
			}
		}
	}
	if planned == 0 {
		t.Fatal("no batched GEMV ran for the narrow injection projections")
	}
}

func TestQwen4GPUGraphReplay(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	direct, err := NewQwen4RuntimeWithOptions(model, 37, core.Options{PrefillChunk: 1}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, direct.Close()) }()
	graph, err := NewQwen4RuntimeWithOptions(model, 37, core.Options{EnableGraph: true, GraphMinSteps: 1, PrefillChunk: 1}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, graph.Close()) }()
	prompt := qwen4Tokens(19)
	want, err := direct.Forward(prompt)
	qwen4OK(t, err)
	got, err := graph.Forward(prompt)
	qwen4OK(t, err)
	if !graph.Session.GraphActive() {
		t.Fatal("decode graph capture did not activate after the first tail step")
	}
	for range 12 {
		qwen4Bitwise(t, got, want)
		token := qwen4Argmax(want)
		want, err = direct.Step(token)
		qwen4OK(t, err)
		got, err = graph.Step(token)
		qwen4OK(t, err)
	}
	qwen4Bitwise(t, got, want)
	// A profiled submission must stage the same PLE rows and advance history.
	ops, err := graph.ProfileStep(256)
	qwen4OK(t, err)
	if len(ops) == 0 {
		t.Fatal("profiled step returned no timings")
	}
	_, err = direct.Step(256)
	qwen4OK(t, err)
	want, err = direct.Step(17)
	qwen4OK(t, err)
	got, err = graph.Step(17)
	qwen4OK(t, err)
	qwen4Bitwise(t, got, want)
}

func TestQwen4GPUReplayFallback(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	const capacity = 32
	tokens := qwen4Tokens(22)
	expected, err := NewQwen4RuntimeWithOptions(model, capacity, core.Options{PrefillChunk: 1}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, expected.Close()) }()
	want, err := expected.PrefillLogits(tokens)
	qwen4OK(t, err)
	for _, tc := range []struct {
		name string
		fail func(*Qwen4Session) error
	}{
		{"parameters", func(s *Qwen4Session) error { return s.Dyn.Close() }},
		{"launch", func(s *Qwen4Session) error { return s.Graph.Graph().Close() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := NewQwen4RuntimeWithOptions(model, capacity, core.Options{EnableGraph: true, PrefillChunk: 1}, Qwen4ExpOptions{})
			qwen4OK(t, err)
			defer func() { qwen4OK(t, got.Close()) }()
			_, err = got.Forward(tokens[:19])
			qwen4OK(t, err)
			if !got.Session.GraphActive() {
				t.Fatal("expected graph before injected failure")
			}
			qwen4OK(t, tc.fail(got.Session))
			for i := 19; i < len(tokens); i++ {
				row, err := got.Step(tokens[i])
				qwen4OK(t, err)
				qwen4Bitwise(t, row, want[i])
			}
			if got.Session.GraphActive() || got.Session.Position() != len(tokens) {
				t.Fatal("graph fallback did not retire the graph or advance exactly once per step")
			}
		})
	}
}

func TestQwen4GPUSnapshotAndReset(t *testing.T) {
	qwen4RequireHIP(t)
	// Tied output also exercises reuse of the embedding allocation.
	_, model := qwen4Fixture(t, "output.weight")
	gpu, err := NewQwen4RuntimeWithOptions(model, 32, core.Options{PrefillChunk: 1, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gpu.Close()) }()
	tokens := qwen4Tokens(13)
	_, err = gpu.Forward(tokens[:7])
	qwen4OK(t, err)
	snapshot, position, err := gpu.SnapshotState()
	qwen4OK(t, err)
	if position != 7 {
		t.Fatalf("snapshot position %d", position)
	}
	bad := slices.Clone(snapshot)
	bad[len(bad)-int((4-1)*model.Config.IndexerHeadDim+1)*4] = 4
	if err := gpu.RestoreState(bad, position); err == nil {
		t.Fatal("malformed indexer tail was accepted")
	}
	unchanged, _, err := gpu.SnapshotState()
	qwen4OK(t, err)
	if !bytes.Equal(unchanged, snapshot) {
		t.Fatal("invalid restore changed the snapshot state")
	}
	want, err := gpu.PrefillLogits(tokens[7:])
	qwen4OK(t, err)
	qwen4OK(t, gpu.RestoreState(snapshot, position))
	got, err := gpu.PrefillLogits(tokens[7:])
	qwen4OK(t, err)
	for i := range want {
		qwen4Bitwise(t, got[i], want[i])
	}
	cpu, err := qwen4ref.NewStateWithFormat(model.Config, 32, memory.KVF32)
	qwen4OK(t, err)
	_, err = qwen4ref.Forward(model, tokens[:7], cpu)
	qwen4OK(t, err)
	qwen4OK(t, gpu.RestoreState(cpu.Snapshot(), position))
	got, err = gpu.PrefillLogits(tokens[7:])
	qwen4OK(t, err)
	for i := range want {
		qwen4Compare(t, got[i], want[i], 1e-5)
	}
	gpu.Reset()
	gotReset, err := gpu.Forward(tokens)
	qwen4OK(t, err)
	qwen4Bitwise(t, gotReset, want[len(want)-1])
}

func TestQwen4GPUCopyBlock(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	const capacity = 32
	gpu, err := OpenQwen4(model, core.Options{BlockSize: 16, Blocks: 4, PrefillChunk: 1, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gpu.Close()) }()
	source, fork := memory.NewTable(gpu.Allocator()), memory.NewTable(gpu.Allocator())
	defer source.Release()
	defer fork.Release()
	qwen4OK(t, source.Cover(capacity))
	qwen4OK(t, fork.Cover(capacity))
	s, err := gpu.NewSession(source, 0, nil, core.SessionOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, s.Close()) }()
	prefix := qwen4Tokens(17)
	_, err = s.Prefill(prefix, true)
	qwen4OK(t, err)
	snapshot, err := s.Snapshot()
	qwen4OK(t, err)
	for i, src := range source.Blocks() {
		qwen4OK(t, gpu.CopyBlock(fork.Blocks()[i], src))
	}
	// The short context keeps every compressed key visible. Verify the nonzero
	// first-page indexer data directly so a missing indexer copy cannot pass.
	for i, pool := range gpu.poolIdx {
		if pool == nil {
			continue
		}
		raw := make([]byte, pool.Bytes())
		qwen4OK(t, gpu.Device.Download(raw, pool))
		size := int(gpu.idxRow) * (gpu.blockSize / int(model.Config.CompressRatios[i]))
		src := source.Blocks()[0] * size
		dst := fork.Blocks()[0] * size
		if bytes.Equal(raw[src:src+size], make([]byte, size)) || !bytes.Equal(raw[src:src+size], raw[dst:dst+size]) {
			t.Fatal("indexer page copy did not preserve the populated source")
		}
	}
	f, err := gpu.NewSession(fork, len(prefix), snapshot, core.SessionOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, f.Close()) }()
	branches := []struct {
		session *Qwen4Session
		tokens  []int32
		cpu     *qwen4ref.State
	}{{session: s, tokens: []int32{13, 70, 3, 58}}, {session: f, tokens: []int32{93, 22, 256, 65}}}
	for i := range branches {
		b := &branches[i]
		b.cpu, err = qwen4ref.NewStateWithFormat(model.Config, capacity, memory.KVF32)
		qwen4OK(t, err)
		_, err = qwen4ref.Forward(model, prefix, b.cpu)
		qwen4OK(t, err)
	}
	for i := range branches[0].tokens {
		for _, b := range branches {
			got, err := b.session.Decode(b.tokens[i])
			qwen4OK(t, err)
			want, err := qwen4ref.Step(model, b.tokens[i], b.cpu)
			qwen4OK(t, err)
			qwen4Compare(t, got, want, 1e-5)
		}
	}
}

func TestQwen4GPUQSAEvictionBoundary(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	cpu, err := qwen4ref.NewStateWithFormat(model.Config, 2064, memory.KVF32)
	qwen4OK(t, err)
	gpu, err := NewQwen4RuntimeWithOptions(model, 2064, core.Options{PrefillChunk: 1, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gpu.Close()) }()
	tokens := qwen4Tokens(2053)
	_, err = qwen4ref.Prefill(model, tokens[:2050], cpu, false)
	qwen4OK(t, err)
	_, err = gpu.Forward(tokens[:2050])
	qwen4OK(t, err)
	for i := 2050; i < len(tokens); i++ {
		want, err := qwen4ref.Step(model, tokens[i], cpu)
		qwen4OK(t, err)
		got, err := gpu.Step(tokens[i])
		qwen4OK(t, err)
		t.Logf("visible %d max logit delta %.4g", i+1, qwen4Compare(t, got, want, tolerances.Qwen4LogitMaxAbs))
		if qwen4Argmax(got) != qwen4Argmax(want) {
			t.Fatalf("top-1 differs at visible length %d", i+1)
		}
	}
}

func TestQwen4GPUChunkedPrefillMatrix(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	const capacity = 80
	// 72 tokens make the 64-row entry of the chunk matrix a real 64-row chunk
	// followed by an 8-row tail.
	prompt := qwen4Tokens(72)
	for _, tc := range []struct {
		dtype  tensor.DType
		format memory.KVFormat
		limit  float64
	}{{tensor.F32, memory.KVF32, tolerances.Qwen4LogitMaxAbs}, {tensor.F16, memory.KVF16, tolerances.Qwen4KVF16LogitMaxAbs}} {
		t.Run(tc.dtype.String(), func(t *testing.T) {
			r, err := NewQwen4RuntimeWithOptions(model, capacity, core.Options{PrefillChunk: 1, KVType: tc.dtype, KVTypeSet: true}, Qwen4ExpOptions{})
			qwen4OK(t, err)
			defer func() { qwen4OK(t, r.Close()) }()
			if u := r.MemoryUsage(); u.PrefillBytes != 0 {
				t.Fatalf("single-token plan allocated %d prefill bytes", u.PrefillBytes)
			}
			cpu, err := qwen4ref.NewStateWithFormat(model.Config, capacity, tc.format)
			qwen4OK(t, err)
			want, err := qwen4ref.Forward(model, prompt, cpu)
			qwen4OK(t, err)
			baseline := [][]float32{slices.Clone(want)}
			for range 8 {
				want, err = qwen4ref.Step(model, qwen4Argmax(want), cpu)
				qwen4OK(t, err)
				baseline = append(baseline, slices.Clone(want))
			}
			for _, chunk := range []int{1, 7, 17, 64} {
				t.Run(fmt.Sprint(chunk), func(t *testing.T) {
					qwen4OK(t, r.SetPrefillChunk(chunk))
					qwen4OK(t, r.Session.Reset())
					got, err := r.Forward(prompt)
					qwen4OK(t, err)
					for i, want := range baseline {
						qwen4Compare(t, got, want, tc.limit)
						id := qwen4Argmax(want)
						if qwen4Argmax(got) != id {
							t.Fatalf("greedy token %d differs at chunk %d", i, chunk)
						}
						if i < len(baseline)-1 {
							got, err = r.Step(id)
							qwen4OK(t, err)
						}
					}
				})
			}
			oldPlan := r.Session.plans.Production().Get(prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: r.PrefillChunk()})
			qwen4OK(t, r.SetPrefillChunk(1))
			qwen4OK(t, r.Session.Reset())
			wantRows, err := r.PrefillLogits(prompt[:17])
			qwen4OK(t, err)
			if oldPlan == nil || r.Session.plans.Production().Len() != 0 || r.MemoryUsage().PrefillBytes != 0 {
				t.Fatal("resize did not release the multi-row workspace and invalidate cached plans")
			}
			qwen4OK(t, r.SetPrefillChunk(16))
			work := r.Model.specLogits
			qwen4OK(t, r.SetPrefillChunk(8))
			qwen4OK(t, r.SetPrefillChunk(16))
			if work == nil || r.Model.specLogits != work {
				t.Fatal("multi-row resize replaced the reusable logits buffer")
			}
			for _, n := range []int{5, 17} {
				qwen4OK(t, r.Session.Reset())
				got, err := r.PrefillLogits(prompt[:n])
				qwen4OK(t, err)
				for i := range got {
					qwen4Compare(t, got[i], wantRows[i], tolerances.Qwen4LogitRMS)
				}
			}
			qwen4OK(t, r.Session.Reset())
			cropped, err := r.Forward(prompt)
			qwen4OK(t, err)
			cropped = slices.Clone(cropped)
			r.Model.disableLastLayerCrop = true
			qwen4OK(t, r.Session.closePrefillPlans())
			qwen4OK(t, r.Session.Reset())
			full, err := r.Forward(prompt)
			qwen4OK(t, err)
			qwen4Compare(t, cropped, full, tolerances.Qwen4LogitRMS)
			if err := r.SetPrefillChunk(0); err == nil {
				t.Fatal("accepted a zero-sized prefill chunk")
			}
			qwen4OK(t, r.SetPrefillChunk(1))
			cur := r.MemoryUsage()
			work = r.Model.specLogits
			// Exhaust the device budget without allocating device memory.
			r.Model.usage.TotalDeviceBytes = r.Model.Device.Info().TotalMemory
			resizeErr := r.SetPrefillChunk(16)
			r.Model.usage = cur
			if resizeErr == nil || !strings.Contains(resizeErr.Error(), "UMA prefill resize denied") ||
				r.PrefillChunk() != 1 || r.Model.specLogits != work {
				t.Fatalf("prefill admission changed the active workspace: %v", resizeErr)
			}
		})
	}
}

func TestQwen4GPUChunkedPrefillEvictionBoundary(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	const capacity = 2064
	r, err := NewQwen4RuntimeWithOptions(model, capacity, core.Options{PrefillChunk: 256, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	cpu, err := qwen4ref.NewStateWithFormat(model.Config, capacity, memory.KVF32)
	qwen4OK(t, err)
	tokens := qwen4Tokens(2053)
	want, err := qwen4ref.Forward(model, tokens, cpu)
	qwen4OK(t, err)
	got, err := r.Forward(tokens)
	qwen4OK(t, err)
	t.Logf("visible %d max logit delta %.4g", len(tokens), qwen4Compare(t, got, want, tolerances.Qwen4LogitMaxAbs))
	if qwen4Argmax(got) != qwen4Argmax(want) {
		t.Fatal("top-1 differs after the first sparse eviction")
	}
	qwen4OK(t, r.Session.Reset())
	ops, err := r.ProfileChunk(tokens[:16], false)
	qwen4OK(t, err)
	if len(ops) == 0 || r.Session.Position() != 16 {
		t.Fatalf("profile returned %d operations and advanced to %d", len(ops), r.Session.Position())
	}
}

func TestQwen4PrefillReencodeAdmission(t *testing.T) {
	const reencodeBytes, uploadBytes = 10, 4
	base := Qwen4MemoryUsage{BackboneDeviceBytes: 90, ActivationBytes: 5, TotalDeviceBytes: 95}
	withCopy := base
	withCopy.PrefillReencodeBytes = reencodeBytes
	withCopy.TotalDeviceBytes += reencodeBytes
	for _, tt := range []struct {
		name        string
		packedBytes uint64
		reencode    uint64
		available   uint64
		deviceTotal uint64
		requirePack bool
		requireCopy bool
		want        Qwen4MemoryUsage
		wantErr     string
	}{
		{name: "copy fits", reencode: reencodeBytes, available: 130, deviceTotal: 200,
			requireCopy: true, want: withCopy},
		{name: "required copy exceeds budget", reencode: reencodeBytes, available: 115,
			deviceTotal: 200, requireCopy: true, wantErr: "prefill_reencode=10"},
		{name: "packed dropped for required copy", packedBytes: reencodeBytes, reencode: 7,
			available: 121, deviceTotal: 200, requireCopy: true,
			want: func() Qwen4MemoryUsage {
				u := base
				u.PrefillReencodeBytes = 7
				u.TotalDeviceBytes += 7
				return u
			}()},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := admitQwen4Load(base, tt.packedBytes, tt.reencode, uploadBytes,
				tt.available, tt.deviceTotal, tt.requirePack, tt.requireCopy)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("admission error %v, want %q", err, tt.wantErr)
				}
				return
			}
			qwen4OK(t, err)
			if got != tt.want {
				t.Fatalf("resident budget %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestQwen4PrefillReencodeEligibility(t *testing.T) {
	makeSpec := func(name string, dtype tensor.DType, expert, prefillMatrix, matrix bool) qwen4WeightSpec {
		return qwen4WeightSpec{name: name, dtype: dtype, packed: []byte{1}, rows: 4, cols: 64,
			matrix: matrix, expert: expert, prefillMatrix: prefillMatrix}
	}
	for _, tt := range []struct {
		name string
		spec qwen4WeightSpec
		want bool
	}{
		{"dense q4_k", makeSpec("blk.0.attn_q.weight", tensor.Q4_K, false, true, true), true},
		{"dense iq4_xs", makeSpec("blk.0.attn_k.weight", tensor.IQ4XS, false, true, true), true},
		{"dense q8_0", makeSpec("blk.0.ssm_out.weight", tensor.Q8_0, false, true, true), false},
		{"dense bf16", makeSpec("blk.0.attn_q.weight", tensor.BF16, false, true, true), false},
		{"dense iq2_xxs", makeSpec("blk.0.attn_q.weight", tensor.IQ2XXS, false, true, true), false},
		{"expert iq3_xxs", makeSpec("blk.0.ffn_gate_exps.weight", tensor.IQ3XXS, true, false, true), true},
		{"expert q2_0", makeSpec("blk.0.ffn_down_exps.weight", tensor.Q2_0, true, false, true), true},
		{"router", makeSpec("blk.0.ffn_gate_inp.weight", tensor.Q4_K, false, true, true), false},
		{"hc weight", makeSpec("blk.0.hc_attn_down.weight", tensor.Q4_K, false, true, true), false},
		{"embedding", makeSpec("token_embd.weight", tensor.IQ4XS, false, false, true), false},
		{"loose parameter", makeSpec("blk.0.ssm_conv1d.weight", tensor.F16, false, false, false), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := qwen4ReencodeEligible(tt.spec); got != tt.want {
				t.Fatalf("qwen4ReencodeEligible = %t, want %t", got, tt.want)
			}
		})
	}
}

// TestQwen4PrefillReencodeQ8 covers the opt-in load-time Q8_0 prefill copy:
// packed dense and expert weights are re-encoded for prefill while decode
// keeps the original weights, admission accounts for the extra bytes, and the
// prefill plan reads the re-encoded buffers.
func TestQwen4PrefillReencodeQ8(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	const capacity = 512
	opts := core.Options{PrefillChunk: qwen4FastPrefillMinRows, KVType: tensor.F16, KVTypeSet: true}
	base, err := NewQwen4RuntimeWithOptions(model, capacity, opts, Qwen4ExpOptions{
		PrefillFastNumerics: true,
	})
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, base.Close()) })
	reencoded, err := NewQwen4RuntimeWithOptions(model, capacity, opts, Qwen4ExpOptions{
		PrefillFastNumerics: true,
		ReencodePrefillQ8:   true,
	})
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, reencoded.Close()) })

	if u := base.Model.usage; u.PrefillReencodeBytes != 0 || len(base.Model.prefillWeights) != 0 {
		t.Fatalf("default open created a prefill re-encode copy: %+v", u)
	}
	if len(reencoded.Model.prefillWeights) == 0 || reencoded.Model.usage.PrefillReencodeBytes == 0 {
		t.Fatal("ReencodePrefillQ8 did not create a resident prefill copy")
	}
	if got, want := reencoded.Model.usage.TotalDeviceBytes,
		base.Model.usage.TotalDeviceBytes+reencoded.Model.usage.PrefillReencodeBytes; got != want {
		t.Fatalf("re-encode admission total %d, want base %d + copy %d",
			got, base.Model.usage.TotalDeviceBytes, reencoded.Model.usage.PrefillReencodeBytes)
	}
	for _, name := range []string{
		"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight",
		"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_shexp.weight",
	} {
		original := reencoded.Model.Weights[name]
		copyW, ok := reencoded.Model.prefillWeights[name]
		if !ok || original.DType == tensor.Q8_0 || copyW.DType != tensor.Q8_0 {
			t.Fatalf("%s: prefill copy dtype %v, original %v, present %t",
				name, copyW.DType, original.DType, ok)
		}
		if copyW.Buf.ID() == original.Buf.ID() {
			t.Fatalf("%s: prefill and decode share one buffer", name)
		}
	}
	for _, name := range []string{
		"token_embd.weight", "output.weight",
		"blk.0.hc_attn_down.weight", "blk.0.hc_attn_up.weight",
		"blk.0.ffn_gate_inp.weight", "blk.0.ssm_out.weight",
	} {
		if _, ok := reencoded.Model.prefillWeights[name]; ok {
			t.Fatalf("%s acquired an unexpected prefill re-encode copy", name)
		}
	}

	prompt := qwen4Tokens(qwen4FastPrefillMinRows)
	baseline, err := base.Forward(prompt)
	qwen4OK(t, err)
	got, err := reencoded.Forward(prompt)
	qwen4OK(t, err)
	if len(got) != len(baseline) {
		t.Fatalf("logit length %d, want %d", len(got), len(baseline))
	}
	var diffSq, baseSq float64
	var maxAbs float64
	for i := range got {
		d := float64(got[i] - baseline[i])
		diffSq += d * d
		baseSq += float64(baseline[i]) * float64(baseline[i])
		maxAbs = max(maxAbs, math.Abs(d))
	}
	relRMS := math.Sqrt(diffSq / max(baseSq, 1e-30))
	t.Logf("prefill re-encode logits vs fast baseline: max abs %.6g, relative RMS %.6g, top1 %d/%d",
		maxAbs, relRMS, qwen4Argmax(got), qwen4Argmax(baseline))
	if relRMS > 0.02 || qwen4Argmax(got) != qwen4Argmax(baseline) {
		t.Fatalf("re-encoded prefill drifted from the fast baseline: relative RMS %.6g", relRMS)
	}

	// The prefill plan must read the re-encoded buffers, and the decode plan
	// must keep every original weight.
	reencodedIDs := make(map[uintptr]bool, len(reencoded.Model.prefillWeights))
	for _, w := range reencoded.Model.prefillWeights {
		reencodedIDs[w.Buf.ID()] = true
	}
	prefillPlan := reencoded.Session.plans.Production().Get(prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: qwen4FastPrefillMinRows})
	if prefillPlan == nil {
		t.Fatal("missing cached prefill plan")
	}
	prefillUsesCopy, prefillUsesOriginal := false, false
	originalIDs := make(map[uintptr]bool)
	for _, w := range reencoded.Model.Weights {
		originalIDs[w.Buf.ID()] = true
	}
	qkvCopy := reencoded.Model.prefillWeights["blk.0.attn_qkv.weight"].Buf.ID()
	qkvOriginal := reencoded.Model.Weights["blk.0.attn_qkv.weight"].Buf.ID()
	for _, op := range prefillPlan.Ops() {
		for _, buf := range op.Bufs {
			if buf == qkvCopy {
				prefillUsesCopy = true
			}
			if buf == qkvOriginal {
				prefillUsesOriginal = true
			}
		}
	}
	if !prefillUsesCopy || prefillUsesOriginal {
		t.Fatalf("prefill plan qkv weight use: copy=%t original=%t",
			prefillUsesCopy, prefillUsesOriginal)
	}
	for _, op := range reencoded.Session.plan.Ops() {
		for _, buf := range op.Bufs {
			if reencodedIDs[buf] {
				t.Fatalf("decode plan reads a re-encoded prefill buffer on op %s", op.Name())
			}
		}
	}
}

// TestQwen4HCFusionKQuantOutlier covers the non-Q8_0 mixed hyper-connection
// layer: the Q4_K down/inject/up triple keeps the fused norm/quant and
// up/read-mix route, while an unsupported inject dtype or misaligned rank
// falls back to the split path.
func TestQwen4HCFusionKQuantOutlier(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	arch := device.Info().GCNArch
	if arch != "gfx1151" {
		t.Skipf("native HC fusion requires gfx1151, got %s", arch)
	}
	c := &modelqwen4exp.Config{HiddenSize: 2048, HCCount: 4, HCLowRank: 256}
	makeModel := func(down, inject, up tensor.DType, rank int64) *Qwen4Model {
		cfg := *c
		cfg.HCLowRank = rank
		w := func(dtype tensor.DType) weight { return weight{DType: dtype} }
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
				"hc.down.weight":   w(down),
				"hc.inject.weight": w(inject),
				"hc.up.weight":     w(up),
			}},
			config: &cfg,
			opts:   qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
		}
	}
	for _, tc := range []struct {
		name             string
		down, inject, up tensor.DType
		rank             int64
		want             bool
	}{
		{"q4_k outlier", tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, 256, true},
		{"q4_k down q8 inject", tensor.Q4_K, tensor.Q8_0, tensor.Q6_K, 256, true},
		{"q8_0 pair", tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, 256, true},
		{"unsupported up", tensor.Q4_K, tensor.Q4_K, tensor.BF16, 256, false},
		{"misaligned rank", tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, 192, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := makeModel(tc.down, tc.inject, tc.up, tc.rank)
			if got := m.usePrefillHCFusionQ8("hc.", 512); got != tc.want {
				t.Fatalf("usePrefillHCFusionQ8 = %t, want %t", got, tc.want)
			}
		})
	}
	makePair := func(down, inject, up, nextInject tensor.DType, disabled bool) *Qwen4Model {
		w := func(dtype tensor.DType) weight { return weight{DType: dtype} }
		opts := Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{HC: HCTuning{DisableReduceCombine: disabled}}}
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
				"a.down.weight":   w(down),
				"a.inject.weight": w(inject),
				"a.up.weight":     w(up),
				"b.down.weight":   w(down),
				"b.inject.weight": w(nextInject),
				"b.up.weight":     w(up),
			}},
			config: c,
			opts:   qwen4ModelOpts(core.Options{}, opts),
		}
	}
	for _, tc := range []struct {
		name                   string
		down, inject, up, next tensor.DType
		disabled               bool
		want                   bool
	}{
		{"q4_k outlier", tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, false, true},
		{"q8_0 pair", tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, tensor.Q8_0, false, true},
		{"mixed q8 inject", tensor.Q4_K, tensor.Q8_0, tensor.Q6_K, tensor.Q8_0, false, true},
		{"unsupported next inject", tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, tensor.BF16, false, false},
		{"disabled", tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, tensor.Q4_K, true, false},
	} {
		t.Run("reduce/combine "+tc.name, func(t *testing.T) {
			m := makePair(tc.down, tc.inject, tc.up, tc.next, tc.disabled)
			if got := m.usePrefillReduceCombine("a.", "b.", 512); got != tc.want {
				t.Fatalf("usePrefillReduceCombine = %t, want %t", got, tc.want)
			}
		})
	}
}

// TestQwen4DecodePairAndStreamingRoutes pins the fast-route gate of the narrow
// beta/alpha decode pair and checks that every decode matvec follows the shared
// quantization descriptor's streaming route contract.
func TestQwen4DecodePairAndStreamingRoutes(t *testing.T) {
	pairModel := func(opts core.Options, q4 Qwen4ExpOptions) *Qwen4Model {
		return &Qwen4Model{opts: qwen4ModelOpts(opts, q4)}
	}
	for _, tc := range []struct {
		name string
		m    *Qwen4Model
		a, b weight
		nIn  int64
		want bool
	}{
		{"fast bf16", pairModel(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			weight{DType: tensor.BF16}, weight{DType: tensor.BF16}, 2048, true},
		{"fast q4_k", pairModel(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			weight{DType: tensor.Q4_K}, weight{DType: tensor.Q4_K}, 2048, true},
		{"exact tier-1", pairModel(core.Options{}, Qwen4ExpOptions{}),
			weight{DType: tensor.BF16}, weight{DType: tensor.BF16}, 2048, false},
		{"no pair fusion", pairModel(core.Options{NoPairFusion: true}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			weight{DType: tensor.BF16}, weight{DType: tensor.BF16}, 2048, false},
		{"force gemv", pairModel(core.Options{ForceDecodeGemv: true}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			weight{DType: tensor.BF16}, weight{DType: tensor.BF16}, 2048, false},
		{"mixed dtypes", pairModel(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			weight{DType: tensor.BF16}, weight{DType: tensor.Q8_0}, 2048, false},
		{"misaligned step", pairModel(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			weight{DType: tensor.BF16}, weight{DType: tensor.BF16}, 256, false},
		{"unsupported dtype", pairModel(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			weight{DType: tensor.IQ2XXS}, weight{DType: tensor.IQ2XXS}, 2048, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.m.qwen4DecodePairEligible(tc.a, tc.b, tc.nIn); got != tc.want {
				t.Fatalf("qwen4DecodePairEligible = %t, want %t", got, tc.want)
			}
		})
	}
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	const capacity = 64
	build := func(fast bool) *Qwen4Runtime {
		r, err := NewQwen4RuntimeWithOptions(model, capacity,
			core.Options{PrefillChunk: 1, KVType: tensor.F32, KVTypeSet: true},
			Qwen4ExpOptions{PrefillFastNumerics: fast})
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, r.Close()) })
		return r
	}
	exact := build(false)
	fast := build(true)
	// Every non-pair matvec must follow the descriptor's decode route rule (the
	// exact route keeps the 512-output floor; the fast route uses the default).
	for _, test := range []struct {
		name  string
		r     *Qwen4Runtime
		floor int64
	}{
		{"exact", exact, qwen4ExactDecodeFloor},
		{"fast", fast, 0},
	} {
		weightByID := make(map[uintptr]weight, len(test.r.Model.Weights))
		for _, w := range test.r.Model.Weights {
			weightByID[w.Buf.ID()] = w
		}
		for _, op := range test.r.Session.plan.Ops() {
			var path hiproute.DecodeGemvPath
			switch op.Code {
			case opinfo.OpGemv:
				path = hiproute.DecodeGemvPerRow
			case opinfo.OpLMHead:
				path = hiproute.DecodeGemvStreaming
			default:
				continue
			}
			w, ok := weightByID[op.Bufs[0]]
			if !ok {
				t.Fatalf("%s plan matvec %s has an unknown weight buffer", test.name, op.Name())
			}
			want := hiproute.SelectDecodeGemvPathWithFloor(w.DType, op.N[0], op.N[1], false, test.floor)
			if path != want {
				t.Fatalf("%s plan matvec %s %dx%d dtype %s runs %s, want %s",
					test.name, op.Name(), op.N[0], op.N[1], w.DType, path, want)
			}
		}
	}
}

func TestQwen4PrefillHCMixedInject(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if device.Info().GCNArch != "gfx1151" {
		t.Skip("native HC fusion requires gfx1151")
	}
	stream, err := device.NewStream()
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, stream.Close()) })
	const rows, hidden, streams, rank = 32, 128, 4, 64
	const width = hidden * streams
	alloc := func(bytes uint64) *hip.Buffer {
		b, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, b.Close()) })
		return b
	}
	packed := func(n int, bits uint16, dtype tensor.DType) weight {
		data := make([]byte, n*2)
		for i := range n {
			binary.LittleEndian.PutUint16(data[i*2:], bits+uint16(i%5))
		}
		buf := alloc(uint64(len(data)))
		qwen4OK(t, device.Upload(buf, data))
		return weight{Buf: buf, DType: dtype}
	}
	floats := func(n int, value func(int) float32) *hip.Buffer {
		data := make([]byte, n*4)
		for i := range n {
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(value(i)))
		}
		buf := alloc(uint64(len(data)))
		qwen4OK(t, device.Upload(buf, data))
		return buf
	}
	m := &Qwen4Model{
		ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
			"norm.weight":   {Buf: floats(width, func(int) float32 { return 1 }), DType: tensor.F32},
			"down.weight":   packed(width*rank, 0x3b80, tensor.BF16),
			"up.weight":     packed(rank*width, 0x3c80, tensor.BF16),
			"inject.weight": packed(width*streams, 0x2000, tensor.F16),
		}},
		prefillBLAS: true,
		opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
			PrefillFastNumerics: true,
		}),
		config: &modelqwen4exp.Config{HiddenSize: hidden, HCCount: streams, HCLowRank: rank, RMSNormEps: 1e-6},
		width:  qwen4Widths{hc: width},
	}
	pf := &m.prefill
	pf.residual = floats(rows*width, func(i int) float32 { return 0.5 + float32(i%17)*0.01 })
	pf.hcNorm, pf.hcGate = alloc(rows*width*4), alloc(rows*width*4)
	pf.hcLowRank, pf.hcInject = alloc(rows*rank*4), alloc(rows*streams*4)
	pf.hcInjectAlt, pf.hcLowRankBF16 = alloc(rows*streams*4), alloc(rows*rank*2)
	pf.subIn, pf.xF16, pf.yF16 = alloc(rows*hidden*4), alloc(rows*width*2), alloc(rows*width*4)
	execute := func(add func(*hip.Plan) error) []float32 {
		plan, err := device.NewPlan()
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, plan.Close()) })
		qwen4OK(t, add(plan))
		qwen4OK(t, plan.Execute(stream, 0, 0, true, nil))
		qwen4OK(t, stream.Synchronize())
		out := make([]float32, rows*hidden)
		qwen4OK(t, device.DownloadFloats(out, pf.subIn))
		return out
	}
	want := execute(func(p *hip.Plan) error {
		return m.addQwen4HCMix(&qwen4PlanBuildContext{}, p, &pf.qwen4Activations, "", rows, 0, true, m.fastPrefill(rows))
	})
	got := execute(func(p *hip.Plan) error {
		_, err := m.addPrefillHCMix(&qwen4PlanBuildContext{}, p, "", rows, false, nil, true)
		return err
	})
	qwen4Compare(t, got, want, 1e-5)
}

func TestSelectQwen4PrefillPath(t *testing.T) {
	tier1 := &Qwen4Model{}
	tier2 := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
		PrefillFastNumerics: true,
	})}
	blocked := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableDenseMultiRow: true}}})}
	cases := []struct {
		name          string
		dtype         tensor.DType
		rows, in, out int64
		want          hiproute.PrefillPath
		fast          hiproute.PrefillPath
	}{
		// Rows below qwen4FastPrefillMinRows take the tier-1 route in both
		// columns: the fast route exists only above its row floor.
		{"bf16 inject", tensor.BF16, 512, 10240, 4, hiproute.PrefillBatchedGemv, hiproute.PrefillTile},
		{"bf16 narrow 32", tensor.BF16, 17, 2560, 32, hiproute.PrefillBatchedGemv, hiproute.PrefillBatchedGemv},
		{"bf16 recurrent gate", tensor.BF16, 512, 2560, 48, hiproute.PrefillBatchedGemv, hiproute.PrefillTile},
		{"bf16 down below BLAS", tensor.BF16, 17, 10240, 320, hiproute.PrefillBatchedGemv, hiproute.PrefillBatchedGemv},
		{"bf16 down BLAS", tensor.BF16, 32, 10240, 320, hiproute.PrefillBatchedGemv, hiproute.PrefillBatchedGemv},
		{"bf16 up irregular", tensor.BF16, 73, 320, 10240, hiproute.PrefillBatchedGemv, hiproute.PrefillBatchedGemv},
		{"bf16 up 128", tensor.BF16, 128, 320, 10240, hiproute.PrefillBatchedGemv, hiproute.PrefillBLAS},
		{"bf16 up 512", tensor.BF16, 512, 320, 10240, hiproute.PrefillBatchedGemv, hiproute.PrefillBLAS},
		{"bf16 up 1024", tensor.BF16, 1024, 320, 10240, hiproute.PrefillBatchedGemv, hiproute.PrefillBLAS},
		{"bf16 indexer BLAS", tensor.BF16, 128, 2560, 512, hiproute.PrefillBatchedGemv, hiproute.PrefillBLAS},
		{"iq4nl short", tensor.IQ4NL, 16, 640, 2560, hiproute.PrefillStreaming, hiproute.PrefillStreaming},
		{"iq4nl medium", tensor.IQ4NL, 64, 640, 2560, hiproute.PrefillBatchedGemv, hiproute.PrefillBatchedGemv},
		{"iq4nl mmq 128", tensor.IQ4NL, 128, 640, 2560, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
		{"iq4nl mmq 512", tensor.IQ4NL, 512, 640, 2560, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
		{"iq4nl unaligned K", tensor.IQ4NL, 512, 672, 2560, hiproute.PrefillBatchedGemv, hiproute.PrefillWMMA},
		{"iq4xs short", tensor.IQ4XS, 16, 2560, 6144, hiproute.PrefillStreaming, hiproute.PrefillStreaming},
		{"iq4xs medium", tensor.IQ4XS, 64, 2560, 6144, hiproute.PrefillBatchedGemv, hiproute.PrefillBatchedGemv},
		{"iq4xs mmq boundary", tensor.IQ4XS, 128, 2560, 6144, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
		{"iq4xs mmq irregular", tensor.IQ4XS, 347, 2560, 640, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
		{"iq4xs mmq aligned", tensor.IQ4XS, 512, 2560, 6144, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
		{"q8_0 qkv", tensor.Q8_0, 512, 2048, 12288, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
		{"q8_0 shared expert gate", tensor.Q8_0, 512, 2048, 512, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
		{"q8_0 below the fast row floor", tensor.Q8_0, 127, 2048, 12288, hiproute.PrefillBatchedGemv, hiproute.PrefillBatchedGemv},
		{"q4_k down", tensor.Q4_K, 512, 512, 2048, hiproute.PrefillStreamingWS, hiproute.PrefillMMQ},
		{"q8_0 shared expert down", tensor.Q8_0, 512, 512, 2048, hiproute.PrefillStreamingWS, hiproute.PrefillMMQ},
		{"q8_0 hc inject", tensor.Q8_0, 512, 8192, 260, hiproute.PrefillBatchedGemv, hiproute.PrefillWMMA},
		{"q4_k rows above the WS cap", tensor.Q4_K, 1024, 2048, 8192, hiproute.PrefillBatchedGemv, hiproute.PrefillMMQ},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			if got := tier1.selectQwen4PrefillPath(&qwen4PlanBuildContext{}, test.dtype, test.rows, test.in, test.out); got != test.want {
				t.Fatalf("tier-1 prefill path = %s, want %s", got, test.want)
			}
			if got := tier2.selectQwen4PrefillPath(&qwen4PlanBuildContext{}, test.dtype, test.rows, test.in, test.out); got != test.fast {
				t.Fatalf("tier-2 prefill path = %s, want %s", got, test.fast)
			}
		})
	}
	t.Run("dense multi-row disabled", func(t *testing.T) {
		if got := blocked.selectQwen4PrefillPath(&qwen4PlanBuildContext{}, tensor.Q8_0, 512, 512, 2048); got != hiproute.PrefillBatchedGemv {
			t.Fatalf("blocked prefill path = %s, want %s", got, hiproute.PrefillBatchedGemv)
		}
	})
}

// TestQwen4DenseF16ShapeEligible pins the measured shape table of the wide F16
// dense route. The route is gfx1151-only and needs at least 128 rows, so the
// selector is the shape tier of the decision; the model option and device arch
// are checked separately.
func TestQwen4DenseF16ShapeEligible(t *testing.T) {
	cases := []struct {
		name          string
		dtype         tensor.DType
		rows, in, out int64
		want          bool
	}{
		{"q8_0 hc up", tensor.Q8_0, 128, 256, 8192, true},
		{"q8_0 hc up 512", tensor.Q8_0, 512, 256, 8192, true},
		{"q8_0 ssm_out short", tensor.Q8_0, 128, 4096, 2048, false},
		{"q8_0 ssm_out", tensor.Q8_0, 256, 4096, 2048, true},
		{"q8_0 attn_output", tensor.Q8_0, 512, 4096, 2048, true},
		{"q8_0 ssm_out 1024 rows", tensor.Q8_0, 1024, 4096, 2048, true},
		{"q8_0 attn_output 2048 rows", tensor.Q8_0, 2048, 4096, 2048, true},
		{"q8_0 qkv short", tensor.Q8_0, 128, 2048, 8192, true},
		{"q8_0 qkv full chunk", tensor.Q8_0, 512, 2048, 8192, true},
		{"q8_0 qkv 2048 rows", tensor.Q8_0, 2048, 2048, 8192, true},
		{"q8_0 shared gate", tensor.Q8_0, 512, 2048, 512, false},
		{"q8_0 hc down", tensor.Q8_0, 512, 8192, 256, false},
		{"q8_0 hc inject", tensor.Q8_0, 512, 8192, 260, false},
		{"q8_0 below row floor", tensor.Q8_0, 127, 256, 8192, false},
		{"q8_0 unaligned K", tensor.Q8_0, 512, 200, 8192, false},
		{"bf16 indexer q", tensor.BF16, 512, 2048, 512, true},
		{"bf16 indexer k", tensor.BF16, 512, 2048, 128, false},
		{"bf16 ple key", tensor.BF16, 512, 2048, 8192, true},
		{"q4_k hc up", tensor.Q4_K, 512, 256, 8192, false},
		{"q4_k attn q", tensor.Q4_K, 512, 2048, 8192, true},
		{"q4_k attn gate", tensor.Q4_K, 128, 2048, 4096, true},
		{"q5_k shared down", tensor.Q5_K, 512, 512, 2048, true},
		{"q6_k ssm out", tensor.Q6_K, 2048, 4096, 2048, true},
		{"iq4_xs attn q", tensor.IQ4XS, 512, 2048, 8192, true},
		{"iq4_xs ssm out", tensor.IQ4XS, 128, 4096, 2048, true},
		{"iq4_xs unmeasured output", tensor.IQ4XS, 512, 2048, 6144, false},
		{"q4_k 4096 rows", tensor.Q4_K, 4096, 2048, 8192, true},
		{"q4_k 16384 rows", tensor.Q4_K, 16384, 2048, 8192, true},
		{"q4_k 16385 rows", tensor.Q4_K, 16385, 2048, 8192, false},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			if got := qwen4DenseF16ShapeEligible("gfx1151", test.dtype, test.rows, test.in, test.out); got != test.want {
				t.Fatalf("qwen4DenseF16ShapeEligible = %t, want %t", got, test.want)
			}
			// A device string with a feature suffix must agree with the bare
			// measured architecture name.
			if got := qwen4DenseF16ShapeEligible("gfx1151:xnack-", test.dtype, test.rows, test.in, test.out); got != test.want {
				t.Fatalf("qwen4DenseF16ShapeEligible(gfx1151:xnack-) = %t, want %t", got, test.want)
			}
		})
	}
	if !qwen4QSAWideScoreShape(&modelqwen4exp.Config{IndexerHeadCount: 4, IndexerHeadDim: 128}, tensor.F16, "gfx1151:xnack-") {
		t.Fatal("QSA wide-score predicate disagrees on gfx1151:xnack-")
	}
}

// TestQwen4PrefillSSMConvEligible pins the admission of the fused four-tap
// convolution: the production 256-channel/512-thread wide F16 tile, the
// prepared 128-state recurrence, a four-tap kernel, and the measured dense
// shape table's PrefillF16 route. The measurement overrides and the explicit
// opt-out keep the split projection and convolution.
func TestQwen4PrefillSSMConvEligible(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	arch := device.Info().GCNArch
	if arch != "gfx1151" {
		t.Skipf("fused SSM convolution is gfx1151-only, got %s", arch)
	}
	c := &modelqwen4exp.Config{SSMStateSize: 128, SSMConvKernel: 4, HiddenSize: 2048}
	model := func(opts core.Options, q4 Qwen4ExpOptions) *Qwen4Model {
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device},
			config:    c,
			opts:      qwen4ModelOpts(opts, q4),
		}
	}
	fast := model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true})
	for _, test := range []struct {
		name          string
		m             *Qwen4Model
		rows, in, out int64
		dtype         tensor.DType
		want          bool
	}{
		{"q8_0 qkv", fast, 512, 2048, 8192, tensor.Q8_0, true},
		{"q8_0 qkv 2048 rows", fast, 2048, 2048, 8192, tensor.Q8_0, true},
		{"bf16 ple key", fast, 512, 2048, 8192, tensor.BF16, true},
		{"q4_k qkv", fast, 512, 2048, 8192, tensor.Q4_K, true},
		{"iq4_xs qkv", fast, 512, 2048, 8192, tensor.IQ4XS, true},
		{"q8_0 gate width", fast, 512, 2048, 512, tensor.Q8_0, false},
		{"f16 weights", fast, 512, 2048, 8192, tensor.F16, false},
		{"below the fast row floor", fast, qwen4FastPrefillMinRows - 1, 2048, 8192, tensor.Q8_0, false},
		{"unaligned K", fast, 512, 200, 8192, tensor.Q8_0, false},
		{"opted out", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableSSMConv: true}}}),
			512, 2048, 8192, tensor.Q8_0, false},
		{"legacy delta net", model(core.Options{LegacyDeltaNet: true}, Qwen4ExpOptions{PrefillFastNumerics: true}),
			512, 2048, 8192, tensor.Q8_0, false},
		{"reference channel tile", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DenseTile: 128}}}),
			512, 2048, 8192, tensor.Q8_0, false},
		{"transpose thread layout", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DenseThreads: 256}}}),
			512, 2048, 8192, tensor.Q8_0, false},
		{"dense F16 disabled", model(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableDenseF16: true}}}),
			512, 2048, 8192, tensor.Q8_0, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.qwen4PrefillSSMConvEligible(&qwen4PlanBuildContext{}, test.rows, test.dtype, test.in, test.out); got != test.want {
				t.Fatalf("qwen4PrefillSSMConvEligible = %t, want %t", got, test.want)
			}
		})
	}
	t.Run("non-four-tap kernel", func(t *testing.T) {
		other := *c
		other.SSMConvKernel = 3
		m := &Qwen4Model{
			ModelBase: core.ModelBase{Device: device},
			config:    &other,
			opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
				PrefillFastNumerics: true,
			}),
		}
		if m.qwen4PrefillSSMConvEligible(&qwen4PlanBuildContext{}, 512, tensor.Q8_0, 2048, 8192) {
			t.Fatal("fused SSM convolution selected for a three-tap kernel")
		}
	})
	t.Run("other state size", func(t *testing.T) {
		other := *c
		other.SSMStateSize = 64
		m := &Qwen4Model{
			ModelBase: core.ModelBase{Device: device},
			config:    &other,
			opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
				PrefillFastNumerics: true,
			}),
		}
		if m.qwen4PrefillSSMConvEligible(&qwen4PlanBuildContext{}, 512, tensor.Q8_0, 2048, 8192) {
			t.Fatal("fused SSM convolution selected for a 64-state recurrence")
		}
	})
}

// TestQwen4PrefillSSMConvPlan submits the fused projection through the planner
// and checks the recorded operation: the epilogue form is a single F16 GEMM
// carrying the convolution flag, with the raw rows and taps in the extra
// slots.
func TestQwen4PrefillSSMConvPlan(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	arch := device.Info().GCNArch
	if arch != "gfx1151" {
		t.Skipf("fused SSM convolution is gfx1151-only, got %s", arch)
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
		config: &modelqwen4exp.Config{SSMStateSize: 128, SSMConvKernel: 4, HiddenSize: 2048},
		opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
			PrefillFastNumerics: true,
		}),
	}
	x, x16, raw, out := alloc(uint64(rows*nIn)*4), alloc(uint64(rows*nIn)*2),
		alloc(uint64(rows*nOut)*4), alloc(uint64(rows*nOut)*4)
	taps := alloc(uint64(nOut) * 4 * 4)
	m.prefill.xF16 = x16
	plan, err := device.NewPlan()
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, plan.Close()) })
	conv := &qwen4SSMConv{raw: raw, weights: taps}
	qwen4OK(t, m.addQwen4ProjectionsQ8(&qwen4PlanBuildContext{}, plan, x, 0, nIn, rows, alloc(uint64(rows*nIn)),
		alloc(uint64(rows*(nIn/32))*8), false,
		qwen4Projection{name: "w", out: out, width: nOut, ssmConv: conv}))
	ops := plan.Ops()
	var gemms int
	for _, op := range ops {
		if op.Code == opinfo.OpGemm {
			gemms++
			const f16Act, ssmConv = 0x8000, 0x20000
			if op.Flags&(f16Act|ssmConv) != f16Act|ssmConv {
				t.Fatalf("fused GEMM flags = %#x, want F16 activation and SSM convolution", op.Flags)
			}
			if op.U[0] != uint32(tensor.Q8_0) || op.U[2] != 256 || op.U[3] != 512 {
				t.Fatalf("fused GEMM selectors = %v, want Q8_0 and the 256/512 tile", op.U)
			}
			if op.Route != 0 {
				t.Fatalf("default fused GEMM route = %d, want 0", op.Route)
			}
		}
	}
	if gemms != 1 {
		t.Fatalf("gemm ops = %d, want 1", gemms)
	}

	legacyModel := &Qwen4Model{
		ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
			"w": {Buf: alloc(uint64(rowBytes) * nOut), DType: tensor.Q8_0},
		}},
		config: &modelqwen4exp.Config{SSMStateSize: 128, SSMConvKernel: 4, HiddenSize: 2048},
		opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
			PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableDensePrefetch: true}},
		}),
	}
	legacyModel.prefill.xF16 = x16
	legacyPlan, err := device.NewPlan()
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, legacyPlan.Close()) })
	qwen4OK(t, legacyModel.addQwen4ProjectionsQ8(&qwen4PlanBuildContext{}, legacyPlan, x, 0, nIn, rows,
		alloc(uint64(rows*nIn)), alloc(uint64(rows*(nIn/32))*8), false,
		qwen4Projection{name: "w", out: out, width: nOut, ssmConv: conv}))
	var legacyGEMMs int
	for _, op := range legacyPlan.Ops() {
		if op.Code != opinfo.OpGemm {
			continue
		}
		legacyGEMMs++
		if op.Route != opinfo.RouteGemmF16Legacy {
			t.Fatalf("legacy fused GEMM route = %d, want %d", op.Route, opinfo.RouteGemmF16Legacy)
		}
	}
	if legacyGEMMs != 1 {
		t.Fatalf("legacy gemm ops = %d, want 1", legacyGEMMs)
	}
}

// TestQwen4SharedQuantizesSubIn pins whether the shared expert gate/up pair
// feeds the default Q8_1 staging that the routed experts reuse.
func TestQwen4SharedQuantizesSubIn(t *testing.T) {
	fast := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
		PrefillFastNumerics: true,
	})}
	tier1 := &Qwen4Model{}
	for _, test := range []struct {
		name          string
		m             *Qwen4Model
		rows          int64
		gate, up      tensor.DType
		hidden, width int64
		want          bool
	}{
		{"q8_0 mmq pair", fast, 512, tensor.Q8_0, tensor.Q8_0, 2048, 512, true},
		{"bf16 blas pair", fast, 512, tensor.BF16, tensor.BF16, 2048, 512, false},
		{"mixed q8_0 gate", fast, 512, tensor.Q8_0, tensor.BF16, 2048, 512, true},
		{"mixed q8_0 up", fast, 512, tensor.BF16, tensor.Q8_0, 2048, 512, true},
		{"tier-1 rows", tier1, 512, tensor.Q8_0, tensor.Q8_0, 2048, 512, false},
		{"below fast row floor", fast, qwen4FastPrefillMinRows - 1, tensor.Q8_0, tensor.Q8_0, 2048, 512, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.qwen4SharedQuantizesSubIn(&qwen4PlanBuildContext{}, test.rows, test.hidden, test.width, test.gate, test.up); got != test.want {
				t.Fatalf("qwen4SharedQuantizesSubIn = %t, want %t", got, test.want)
			}
		})
	}
}

func TestQwen4ProjectionsQ8Reuse(t *testing.T) {
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	alloc := func(bytes uint64) *hip.Buffer {
		buf, err := device.Alloc(bytes)
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, buf.Close()) })
		return buf
	}
	const rows, nIn, nOut = 512, 256, 128
	rowBytes, err := tensor.Q8_0.RowBytes(nIn)
	qwen4OK(t, err)
	m := &Qwen4Model{
		ModelBase: core.ModelBase{Device: device, Weights: map[string]weight{
			"w": {Buf: alloc(uint64(rowBytes) * nOut), DType: tensor.Q8_0},
		}},
		opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
			PrefillFastNumerics: true,
		}),
	}
	x, qs, ds, out := alloc(uint64(rows*nIn)*4), alloc(uint64(rows*nIn)),
		alloc(uint64(rows*(nIn/32))*8), alloc(uint64(rows*nOut)*4)
	build := func(ready bool) []opinfo.OpInfo {
		plan, err := device.NewPlan()
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, plan.Close()) })
		qwen4OK(t, m.addQwen4ProjectionsQ8(&qwen4PlanBuildContext{}, plan, x, 0, nIn, rows, qs, ds, ready,
			qwen4Projection{name: "w", out: out, width: nOut}))
		return plan.Ops()
	}
	count := func(ops []opinfo.OpInfo, code uint32) int {
		n := 0
		for _, op := range ops {
			if op.Code == code {
				n++
			}
		}
		return n
	}
	for _, test := range []struct {
		name  string
		ready bool
		want  int
	}{
		{"cold staging quantizes once", false, 1},
		{"ready staging reuses the Q8 pair", true, 0},
	} {
		t.Run(test.name, func(t *testing.T) {
			ops := build(test.ready)
			if got := count(ops, opinfo.OpQuantQ8_1); got != test.want {
				t.Fatalf("quantize ops = %d, want %d", got, test.want)
			}
			if got := count(ops, opinfo.OpGemm); got != 1 {
				t.Fatalf("gemm ops = %d, want 1", got)
			}
		})
	}
}

func TestQwen4FastPrefillRows(t *testing.T) {
	fast := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
		PrefillFastNumerics: true,
	})}
	exact := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableDenseMultiRow: true}}})}
	for _, test := range []struct {
		rows int64
		want bool
	}{
		{1, false},
		{qwen4FastPrefillMinRows - 1, false},
		{qwen4FastPrefillMinRows, true},
		{qwen4FastPrefillRowCap, true},
	} {
		if got := fast.fastPrefill(test.rows); got != test.want {
			t.Fatalf("fastPrefill(%d) = %t, want %t", test.rows, got, test.want)
		}
		if got := exact.fastPrefill(test.rows); got {
			t.Fatalf("fastPrefill(%d) = true without PrefillFastNumerics", test.rows)
		}
	}
	if qwen4FastPrefillRowCap < qwen4FastPrefillMinRows {
		t.Fatalf("fast row cap %d is below the row floor %d", qwen4FastPrefillRowCap, qwen4FastPrefillMinRows)
	}
	if got := fast.selectQwen4PrefillPath(&qwen4PlanBuildContext{}, tensor.Q8_0, qwen4FastPrefillMinRows-1, 2048, 12288); got == hiproute.PrefillMMQ {
		t.Fatalf("Q8_0 at %d rows took the int8 route", qwen4FastPrefillMinRows-1)
	}
	if got := fast.selectQwen4PrefillPath(&qwen4PlanBuildContext{}, tensor.Q8_0, qwen4FastPrefillMinRows, 2048, 12288); got != hiproute.PrefillMMQ {
		t.Fatalf("Q8_0 at %d rows took %s, want %s", qwen4FastPrefillMinRows, got, hiproute.PrefillMMQ)
	}
}
func TestQwen4QSAPrefillStripRows(t *testing.T) {
	const topK = 2048
	for _, tc := range []struct {
		name                  string
		rows, capacity, table int64
		pool, minRatio, ratio int64
		wide                  bool
		want                  int64
		extra                 uint64
	}{
		{"measured pool", 512, 65600, 65600, 65600, 4, 4, true, 128, 7347200},
		{"medium pool and full table", 512, 131072, 131072, 131072, 4, 4, true, 64, 8 << 20},
		{"large pool and full table", 512, 262144, 262144, 262144, 4, 4, true, 16, 8 << 20},
		{"large pool and shorter table", 512, 65600, 65600, 262144, 4, 4, true, 128, 8 << 20},
		{"wide short tail", 73, 65600, 65600, 262144, 4, 4, true, 73, 8 << 20},
		{"medium short tail", 127, 131071, 131072, 131072, 4, 4, true, 64, 8 << 20},
		{"short tail retains its row count", 7, 65600, 65600, 65600, 4, 4, true, 7, 7347200},
		{"dense model pool", 512, 2048, 2048, 2048, 4, 4, true, 16, 0},
		{"dense session in larger pool", 512, 2051, 2064, 65600, 4, 4, true, 16, 7347200},
		{"first sparse capacity", 512, 2052, 2064, 65600, 4, 4, true, 128, 7347200},
		{"nonmeasured shape", 512, 65600, 65600, 65600, 4, 4, false, 16, 0},
		{"mixed ratios use layer stride", 512, 131072, 131072, 262144, 2, 4, true, 128, 8 << 20},
		{"mixed ratios retain dense layer", 512, 2052, 2064, 65600, 2, 8, true, 16, 8 << 20},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Every plan shares the model allocation for its maximum chunk.
			scratch := qwen4QSAScoreAllocBytes(512, tc.pool, tc.minRatio, topK, tc.wide)
			base := uint64(16 * (tc.pool / tc.minRatio) * 4)
			if got := scratch - base; got != tc.extra {
				t.Fatalf("extra score scratch = %d bytes, want %d", got, tc.extra)
			}
			got := qwen4QSAPrefillStripRows(tc.rows, tc.capacity, tc.table,
				tc.ratio, topK, tc.wide, scratch)
			if got != tc.want {
				t.Fatalf("strip rows = %d, want %d", got, tc.want)
			}
			if needed := uint64(got * (tc.table / tc.ratio) * 4); needed > scratch {
				t.Fatalf("planner needs %d score bytes, allocated %d", needed, scratch)
			}
		})
	}
}

func TestQwen4QSAWideScoreShape(t *testing.T) {
	cfg := &modelqwen4exp.Config{IndexerHeadCount: 4, IndexerHeadDim: 128}
	if !qwen4QSAWideScoreShape(cfg, tensor.F16, "gfx1151:xnack-") {
		t.Fatal("gfx1151 F16 scoring shape rejected")
	}
	if qwen4QSAWideScoreShape(cfg, tensor.F16, "gfx1100") ||
		qwen4QSAWideScoreShape(cfg, tensor.F32, "gfx1151") {
		t.Fatal("wide scoring selected with a different device or indexer storage")
	}
	cfg.IndexerHeadDim = 64
	if qwen4QSAWideScoreShape(cfg, tensor.F16, "gfx1151") {
		t.Fatal("wide scoring selected for a 64-wide indexer")
	}
}

func TestQwen4QSAPrefillScoreAllocation(t *testing.T) {
	qwen4RequireHIP(t)
	dev, err := hip.Open(0)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, dev.Close()) }()
	m := &Qwen4Model{
		ModelBase: core.ModelBase{Device: dev},
		idxType:   tensor.F16,
		blocks:    4100,
		blockSize: 16,
		config: &modelqwen4exp.Config{IndexerHeadCount: 4, IndexerHeadDim: 128,
			IndexerTopK: 2048, CompressRatios: []int64{4}},
	}
	want := uint64(16 * (65600 / 4) * 4)
	if arch, _, _ := strings.Cut(dev.Info().GCNArch, ":"); arch == "gfx1151" {
		want = 128 * (65600 / 4) * 4
	}
	for _, spec := range m.prefillSpecs(512) {
		if spec.Target != &m.prefill.idxScores {
			continue
		}
		if spec.Bytes != want {
			t.Fatalf("prefill allocation specifies %d B of score scratch, want %d B", spec.Bytes, want)
		}
		buf, err := dev.Alloc(spec.Bytes)
		qwen4OK(t, err)
		defer func() { qwen4OK(t, buf.Close()) }()
		if buf.Bytes() != want {
			t.Fatalf("allocated score scratch = %d B, want %d B", buf.Bytes(), want)
		}
		return
	}
	t.Fatal("prefill score scratch missing from allocation specs")
}
