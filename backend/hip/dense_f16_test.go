//go:build hip && linux

package hip

import (
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestGemmF16WideRoute exercises the public plan path of the wide F16 dense
// GEMM (GemmF16). The native hip_gemm_f16_correctness test pins the kernel
// against the F16-operand reference; this test checks the Go plan plumbing,
// bridge validation, and that the result follows the dequantized weights within
// the F16 operand rounding the route introduces.
func TestGemmF16WideRoute(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	const nIn, nOut, rows = 256, 128, 128
	packed, decoded := packedTestRows(t, tensor.Q8_0, nIn, nOut, 5)
	x := make([]float32, rows*nIn)
	for i := range x {
		x[i] = float32((i*11+i/13)%31-15) / 64
	}
	ref := make([]float32, rows*nOut)
	peak := 0.0
	for r := 0; r < rows; r++ {
		for c := 0; c < nOut; c++ {
			var sum float64
			for k := 0; k < nIn; k++ {
				sum += float64(x[r*nIn+k]) * float64(decoded[c*nIn+k])
			}
			ref[r*nOut+c] = float32(sum)
			peak = math.Max(peak, math.Abs(sum))
		}
	}

	w := testBuffer(t, dev, len(packed))
	mustHIP(t, dev.Upload(w, packed))
	xb := testBuffer(t, dev, rows*nIn*4)
	mustHIP(t, dev.UploadFloats(xb, x))
	out := testBuffer(t, dev, rows*nOut*4)
	mustHIP(t, plan.AddGemmPathAt(w, 0, xb, 0, out, 0, nIn, nOut, rows, tensor.Q8_0, GemmF16))
	mustHIP(t, plan.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())

	got := make([]float32, len(ref))
	mustHIP(t, dev.DownloadFloats(got, out))
	tolerance := math.Max(1e-5, 2e-3*peak)
	for i := range got {
		if delta := math.Abs(float64(got[i] - ref[i])); !(delta <= tolerance) {
			t.Fatalf("element %d: got %g, want %g, delta %g exceeds %g", i, got[i], ref[i], delta, tolerance)
		}
	}
}

// TestGemmF16WideRouteRejects pins the plan-build errors of the route: an
// unsupported dtype, an under-filled row tile, an unaligned K, and a narrow
// output must fail instead of silently taking another route.
func TestGemmF16WideRouteRejects(t *testing.T) {
	dev := openTestDevice(t)
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	w := testBuffer(t, dev, 64*1024)
	x := testBuffer(t, dev, 512*512*4)
	out := testBuffer(t, dev, 512*512*4)
	cases := []struct {
		name          string
		dtype         tensor.DType
		rows, in, out int64
	}{
		{"q4_k weights", tensor.Q4_K, 512, 2048, 512},
		{"rows below tile", tensor.Q8_0, 127, 2048, 512},
		{"unaligned k", tensor.Q8_0, 512, 200, 512},
		{"narrow output", tensor.Q8_0, 512, 2048, 64},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := plan.AddGemmPathAt(w, 0, x, 0, out, 0, tc.in, tc.out, tc.rows, tc.dtype, GemmF16); err == nil {
				t.Fatalf("invalid wide F16 GEMM was accepted")
			}
		})
	}
	if err := plan.AddGemmPathAt(w, 0, x, 0, out, 0, 2048, 512, 512, tensor.Q8_0, GemmMMQ); err == nil {
		t.Fatal("int8 MMQ was accepted through AddGemmPathAt")
	}
}
