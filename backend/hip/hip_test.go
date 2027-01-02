//go:build hip && linux

package hip

import (
	"encoding/binary"
	"errors"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
)

func openTestDevice(t *testing.T) *Device {
	t.Helper()
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	return dev
}

func TestDeviceInfo(t *testing.T) {
	dev := openTestDevice(t)
	info := dev.Info()
	if info.Name == "" || info.TotalMemory == 0 {
		t.Fatalf("unexpected device info: %+v", info)
	}
	if ABIVersion() == 0 {
		t.Fatal("ABI version is zero")
	}
	t.Logf("%+v", info)
}

func TestAddEmbeddingValidation(t *testing.T) {
	dev := openTestDevice(t)
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	weights, err := dev.Alloc(256)
	if err != nil {
		t.Fatal(err)
	}
	defer weights.Close()
	out, err := dev.Alloc(256 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	for _, tc := range []struct {
		cols, rowBytes int64
		dtype          tensor.DType
	}{
		{64, 36, tensor.Q4_0},
		{64, 44, tensor.Q5_0},
	} {
		if err := plan.AddEmbedding(weights, out, tc.cols, tc.rowBytes, tc.dtype); err != nil {
			t.Fatalf("AddEmbedding(%s): %v", tc.dtype, err)
		}
	}
	if err := plan.AddEmbedding(weights, out, 64, 36, tensor.Q2_K); err == nil {
		t.Fatal("unsupported embedding dtype was accepted")
	}
	if err := plan.AddEmbedding(weights, out, 64, 35, tensor.Q4_0); err == nil {
		t.Fatal("embedding row-byte mismatch was accepted")
	}
}

func TestCaptureGraphUnsupportedError(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	q, err := dev.Alloc(32)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	k, err := dev.Alloc(128)
	if err != nil {
		t.Fatal(err)
	}
	defer k.Close()
	v, err := dev.Alloc(128)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	out, err := dev.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	scores, err := dev.Alloc(32)
	if err != nil {
		t.Fatal(err)
	}
	defer scores.Close()
	dynamic, err := dev.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	defer dynamic.Close()

	if err := plan.AddAttention(q, k, v, out, scores, 1, 1, 4, 4, 8, 0.5); err != nil {
		t.Fatal(err)
	}
	if _, err := plan.CaptureGraph(stream, dynamic, true); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("CaptureGraph error = %v, want ErrUnsupported", err)
	}
}

func TestGraphDynamicAdvance(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()
	dynamic, err := dev.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	defer dynamic.Close()
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if err := plan.AddDynamicAdvance(0); err == nil {
		t.Fatal("zero advance delta was accepted")
	}
	if err := plan.AddDynamicAdvance(1); err != nil {
		t.Fatal(err)
	}
	if err := plan.Execute(stream, 0, 0, true, event); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("direct dynamic advance error = %v, want ErrUnsupported", err)
	}
	graph, err := plan.CaptureGraph(stream, dynamic, true)
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	if err := dev.SetDynamic(stream, dynamic, 5, 7); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := graph.Replay(stream, event); err != nil {
			t.Fatal(err)
		}
		if err := event.Wait(); err != nil {
			t.Fatal(err)
		}
	}
	raw := make([]byte, 8)
	if err := dev.Download(raw, dynamic); err != nil {
		t.Fatal(err)
	}
	if token := binary.LittleEndian.Uint32(raw[0:]); token != 5 {
		t.Fatalf("dynamic token = %d, want 5", token)
	}
	if position := binary.LittleEndian.Uint32(raw[4:]); position != 9 {
		t.Fatalf("dynamic position = %d, want 9", position)
	}
}

func TestPlanCopy(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()
	src, err := dev.Alloc(4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	dst, err := dev.Alloc(4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()
	input := []float32{1, -2, 3, 4}
	if err := dev.Upload(src, floatsToBytes(input)); err != nil {
		t.Fatal(err)
	}
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if err := plan.AddCopy(dst, src, 4); err != nil {
		t.Fatal(err)
	}
	if err := plan.Execute(stream, 0, 0, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	out := make([]byte, 16)
	if err := dev.Download(out, dst); err != nil {
		t.Fatal(err)
	}
	got := bytesToFloats(out)
	for i := range input {
		if got[i] != input[i] {
			t.Fatalf("index %d: got %v want %v", i, got[i], input[i])
		}
	}
}

func TestPlanGemvQ8_0(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()

	const nIn, nOut = 64, 3
	weights := make([]byte, nOut*(nIn/32)*34)
	for row := 0; row < nOut; row++ {
		for block := 0; block < nIn/32; block++ {
			base := row*(nIn/32)*34 + block*34
			binary.LittleEndian.PutUint16(weights[base:], tensor.Float32ToFloat16(0.25))
			for i := 0; i < 32; i++ {
				weights[base+2+i] = byte(int8((row+1)*(i%7) - 3))
			}
		}
	}
	x := make([]float32, nIn)
	for i := range x {
		x[i] = float32(i%9) - 4
	}
	matrix := tensor.Matrix{Data: weights, Rows: nOut, Cols: nIn, DType: tensor.Q8_0}
	want := make([]float32, nOut)
	if err := cpu.MatVec(matrix, want, x); err != nil {
		t.Fatal(err)
	}

	wBuf, _ := dev.Alloc(uint64(len(weights)))
	defer wBuf.Close()
	xBuf, _ := dev.Alloc(uint64(len(x) * 4))
	defer xBuf.Close()
	outBuf, _ := dev.Alloc(nOut * 4)
	defer outBuf.Close()
	if err := dev.Upload(wBuf, weights); err != nil {
		t.Fatal(err)
	}
	if err := dev.Upload(xBuf, floatsToBytes(x)); err != nil {
		t.Fatal(err)
	}
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if err := plan.AddGemv(wBuf, xBuf, outBuf, nIn, nOut, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if err := plan.Execute(stream, 0, 0, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	out := make([]byte, nOut*4)
	if err := dev.Download(out, outBuf); err != nil {
		t.Fatal(err)
	}
	got := bytesToFloats(out)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4*(1+math.Abs(float64(want[i]))) {
			t.Fatalf("row %d: got %v want %v", i, got[i], want[i])
		}
	}
}

func TestPlanCopyAt(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	buf, err := dev.Alloc(6 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Close()
	if err := dev.UploadFloats(buf, []float32{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddCopyAt(buf, 0, buf, 16, 2); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddCopyAt(buf, 0, buf, 4, 2); err == nil {
		t.Fatal("accepted overlapping copy")
	}
	if err := plan.AddCopyAt(buf, 0, buf, 20, 2); err == nil {
		t.Fatal("accepted out-of-bounds copy")
	}
	if err := plan.Execute(stream, 0, 0, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, 6)
	if err := dev.DownloadFloats(got, buf); err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{5, 6, 3, 4, 5, 6} {
		if got[i] != want {
			t.Fatalf("index %d: got %v want %v", i, got[i], want)
		}
	}
}

func TestRoPEBatchDisplacement(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	buf, err := dev.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Close()
	if err := dev.UploadFloats(buf, []float32{1, 0, 0, 0}); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddRoPEBatchOffsetAt(buf, 0, 1, 1, 4, 4, 4, 10000, 4, 2); err != nil {
		t.Fatal(err)
	}
	if err := plan.Execute(stream, 0, math.MaxInt32, true, event); err == nil {
		t.Fatal("accepted RoPE position outside int32")
	}
	if err := plan.Execute(stream, 0, 3, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, 4)
	if err := dev.DownloadFloats(got, buf); err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{math.Cos(5), 0, math.Sin(5), 0} {
		if diff := math.Abs(float64(got[i]) - want); math.IsNaN(diff) || diff > 1e-6 {
			t.Fatalf("component %d at position 5: got %v want %v", i, got[i], want)
		}
	}
}

func TestPlanOffsets(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()
	src, _ := dev.Alloc(2 * 4 * 4)
	defer src.Close()
	dst, _ := dev.Alloc(2 * 4 * 4)
	defer dst.Close()
	input := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	if err := dev.Upload(src, floatsToBytes(input)); err != nil {
		t.Fatal(err)
	}
	if err := dev.Upload(dst, make([]byte, 32)); err != nil {
		t.Fatal(err)
	}
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	// Normalize only the second four-element head.
	if err := plan.AddL2NormAt(src, 16, dst, 16, 1, 4, 1e-6, 1); err != nil {
		t.Fatal(err)
	}
	if err := plan.Execute(stream, 0, 0, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	out := make([]byte, 32)
	if err := dev.Download(out, dst); err != nil {
		t.Fatal(err)
	}
	got := bytesToFloats(out)
	if got[0] != 0 || got[1] != 0 || got[2] != 0 || got[3] != 0 {
		t.Fatalf("unexpected first head: %v", got[:4])
	}
	norm := float32(math.Sqrt(25 + 36 + 49 + 64 + 1e-6))
	for i := 0; i < 4; i++ {
		want := input[4+i] / norm
		if math.Abs(float64(got[4+i]-want)) > 1e-4 {
			t.Fatalf("index %d: got %v want %v", 4+i, got[4+i], want)
		}
	}
}

func floatsToBytes(values []float32) []byte {
	out := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(value))
	}
	return out
}

func bytesToFloats(data []byte) []float32 {
	out := make([]float32, len(data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out
}

func TestPlanGemmF16(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()

	const nIn, nOut, batch = 35, 4, 3
	weights := make([]byte, nOut*nIn*2)
	values := make([]float32, nOut*nIn)
	for i := range values {
		values[i] = float32((i%13)-6) * 0.25
		half := tensor.Float32ToFloat16(values[i])
		binary.LittleEndian.PutUint16(weights[i*2:], half)
	}
	// Decode the stored half values so the reference uses the exact weights
	// uploaded to the device.
	for i := 0; i < nOut*nIn; i++ {
		values[i] = tensor.Float16ToFloat32(binary.LittleEndian.Uint16(weights[i*2:]))
	}
	x := make([]float32, nIn*batch)
	for i := range x {
		x[i] = float32((i%7)-3) * 0.5
	}
	want := make([]float32, nOut*batch)
	for row := 0; row < batch; row++ {
		for col := 0; col < nOut; col++ {
			var sum float32
			for i := 0; i < nIn; i++ {
				sum += x[row*nIn+i] * values[col*nIn+i]
			}
			want[row*nOut+col] = sum
		}
	}

	wBuf, err := dev.Alloc(uint64(len(weights)))
	if err != nil {
		t.Fatal(err)
	}
	defer wBuf.Close()
	xBuf, err := dev.Alloc(uint64(len(x) * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer xBuf.Close()
	outBuf, err := dev.Alloc(uint64(len(want) * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer outBuf.Close()
	if err := dev.Upload(wBuf, weights); err != nil {
		t.Fatal(err)
	}
	if err := dev.Upload(xBuf, floatsToBytes(x)); err != nil {
		t.Fatal(err)
	}
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if err := plan.AddGemmPathAt(wBuf, 0, xBuf, 0, outBuf, 0, nIn, nOut, batch, tensor.F16, route.GemmWMMA); err != nil {
		t.Fatal(err)
	}
	if err := plan.Execute(stream, 0, 0, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	out := make([]byte, len(want)*4)
	if err := dev.Download(out, outBuf); err != nil {
		t.Fatal(err)
	}
	got := bytesToFloats(out)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > tolerances.KernelRelativeMaxAbs*(1+math.Abs(float64(want[i]))) {
			t.Fatalf("index %d: got %v want %v", i, got[i], want[i])
		}
	}
}

func TestPlanGemvBatchQ8_0(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()

	const nIn, nOut, batch = 64, 3, 4
	weights := make([]byte, nOut*(nIn/32)*34)
	for row := 0; row < nOut; row++ {
		for block := 0; block < nIn/32; block++ {
			base := row*(nIn/32)*34 + block*34
			binary.LittleEndian.PutUint16(weights[base:], tensor.Float32ToFloat16(0.25))
			for i := 0; i < 32; i++ {
				weights[base+2+i] = byte(int8((row+1)*(i%7) - 3))
			}
		}
	}
	x := make([]float32, nIn*batch)
	for i := range x {
		x[i] = float32((i%11)-5) * 0.25
	}
	matrix := tensor.Matrix{Data: weights, Rows: nOut, Cols: nIn, DType: tensor.Q8_0}
	want := make([]float32, nOut*batch)
	for row := 0; row < batch; row++ {
		if err := cpu.MatVec(matrix, want[row*nOut:(row+1)*nOut], x[row*nIn:(row+1)*nIn]); err != nil {
			t.Fatal(err)
		}
	}

	wBuf, _ := dev.Alloc(uint64(len(weights)))
	defer wBuf.Close()
	xBuf, _ := dev.Alloc(uint64(len(x) * 4))
	defer xBuf.Close()
	outBuf, _ := dev.Alloc(uint64(len(want) * 4))
	defer outBuf.Close()
	if err := dev.Upload(wBuf, weights); err != nil {
		t.Fatal(err)
	}
	if err := dev.Upload(xBuf, floatsToBytes(x)); err != nil {
		t.Fatal(err)
	}
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if err := plan.AddGemvBatch(wBuf, xBuf, outBuf, nIn, nOut, batch, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddGemvBatch(wBuf, xBuf, outBuf, nIn, nOut, 17, tensor.Q8_0); err == nil {
		t.Fatal("batch 17 was accepted")
	}
	if err := plan.Execute(stream, 0, 0, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	out := make([]byte, len(want)*4)
	if err := dev.Download(out, outBuf); err != nil {
		t.Fatal(err)
	}
	got := bytesToFloats(out)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4*(1+math.Abs(float64(want[i]))) {
			t.Fatalf("index %d: got %v want %v", i, got[i], want[i])
		}
	}
}
