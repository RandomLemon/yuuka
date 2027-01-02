//go:build hip && linux

package hip

import (
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/tensor"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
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
	mustHIP(t, plan.AddGemmPathAt(w, 0, xb, 0, out, 0, nIn, nOut, rows, tensor.Q8_0, route.GemmF16))
	mustHIP(t, plan.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())

	got := make([]float32, len(ref))
	mustHIP(t, dev.DownloadFloats(got, out))
	tolerance := math.Max(1e-5, tolerances.KernelRelativeMaxAbs*peak)
	for i := range got {
		if delta := math.Abs(float64(got[i] - ref[i])); !(delta <= tolerance) {
			t.Fatalf("element %d: got %g, want %g, delta %g exceeds %g", i, got[i], ref[i], delta, tolerance)
		}
	}
}

// TestGemmF16ActRoute exercises the F16-activation form of the wide dense GEMM:
// one CAST_F16 pass feeds the 256-channel tile, and the result must be
// byte-identical to the FP32-activation reference route, because the cast is a
// round-to-nearest F16 conversion and both kernels consume the same halves.
func TestGemmF16ActRoute(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()

	const nIn, nOut, rows = 512, 256, 128
	packed, decoded := packedTestRows(t, tensor.Q8_0, nIn, nOut, 9)
	x := make([]float32, rows*nIn)
	for i := range x {
		x[i] = float32((i*17+i/7)%61-30) / 128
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
	x16 := testBuffer(t, dev, rows*nIn*2)
	outRef := testBuffer(t, dev, rows*nOut*4)
	outAct := testBuffer(t, dev, rows*nOut*4)
	outLegacy := testBuffer(t, dev, rows*nOut*4)

	planRef, err := dev.NewPlan()
	mustHIP(t, err)
	defer planRef.Close()
	mustHIP(t, planRef.AddGemmPathAt(w, 0, xb, 0, outRef, 0, nIn, nOut, rows, tensor.Q8_0, route.GemmF16))
	mustHIP(t, planRef.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())

	planAct, err := dev.NewPlan()
	mustHIP(t, err)
	defer planAct.Close()
	mustHIP(t, planAct.AddCastF16At(xb, 0, x16, 0, rows*nIn))
	mustHIP(t, planAct.AddGemmF16ActAt(w, 0, x16, 0, outAct, 0, nIn, nOut, rows, tensor.Q8_0, 256, 512, GemmF16Default))
	mustHIP(t, planAct.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())

	planLegacy, err := dev.NewPlan()
	mustHIP(t, err)
	defer planLegacy.Close()
	mustHIP(t, planLegacy.AddCastF16At(xb, 0, x16, 0, rows*nIn))
	mustHIP(t, planLegacy.AddGemmF16ActAt(w, 0, x16, 0, outLegacy, 0, nIn, nOut, rows, tensor.Q8_0, 256, 512, GemmF16Legacy))
	mustHIP(t, planLegacy.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())

	got := make([]float32, len(ref))
	mustHIP(t, dev.DownloadFloats(got, outRef))
	act := make([]float32, len(ref))
	mustHIP(t, dev.DownloadFloats(act, outAct))
	legacy := make([]float32, len(ref))
	mustHIP(t, dev.DownloadFloats(legacy, outLegacy))
	tolerance := math.Max(1e-5, tolerances.KernelRelativeMaxAbs*peak)
	for i := range got {
		if delta := math.Abs(float64(got[i] - ref[i])); !(delta <= tolerance) {
			t.Fatalf("element %d: got %g, want %g, delta %g exceeds %g", i, got[i], ref[i], delta, tolerance)
		}
		if math.Float32bits(act[i]) != math.Float32bits(got[i]) {
			t.Fatalf("element %d: F16-activation route %g, FP32 route %g", i, act[i], got[i])
		}
		if math.Float32bits(legacy[i]) != math.Float32bits(got[i]) {
			t.Fatalf("element %d: legacy wide route %g, default route %g", i, legacy[i], got[i])
		}
	}
	if ops := planAct.Ops(); len(ops) != 2 || ops[1].Route != 0 {
		t.Fatalf("default wide plan route = %+v, want route 0", ops)
	}
	if ops := planLegacy.Ops(); len(ops) != 2 || ops[1].Route != opinfo.RouteGemmF16Legacy {
		t.Fatalf("legacy wide plan route = %+v, want legacy route", ops)
	}
}

// TestGemmF16ActRouteRejects pins the F16-activation plan-build errors: a tile
// that does not divide the output width, an unknown wave layout, an unknown
// variant, and a weight span the buffer does not hold must fail.
func TestGemmF16ActRouteRejects(t *testing.T) {
	dev := openTestDevice(t)
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	w := testBuffer(t, dev, 64*1024)
	x16 := testBuffer(t, dev, 128*512*2)
	out := testBuffer(t, dev, 128*256*4)
	if err := plan.AddGemmF16ActAt(w, 0, x16, 0, out, 0, 512, 128, 128, tensor.Q8_0, 256, 512, GemmF16Default); err == nil {
		t.Fatal("256-channel tile with a 128-wide output was accepted")
	}
	if err := plan.AddGemmF16ActAt(w, 0, x16, 0, out, 0, 512, 256, 128, tensor.Q8_0, 256, 1024, GemmF16Default); err == nil {
		t.Fatal("unknown wave layout was accepted")
	}
	if err := plan.AddGemmF16ActAt(w, 0, x16, 0, out, 0, 512, 256, 128, tensor.Q8_0, 0, 512, GemmF16Default); err == nil {
		t.Fatal("a weight span the buffer does not hold was accepted")
	}
	if err := plan.AddGemmF16ActAt(w, 0, x16, 0, out, 0, 512, 256, 128, tensor.Q8_0, 256, 512, GemmF16Variant(7)); err == nil {
		t.Fatal("unknown wide F16 variant was accepted")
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
		{"q4_0 weights", tensor.Q4_0, 512, 2048, 512},
		{"rows below tile", tensor.Q8_0, 127, 2048, 512},
		{"unaligned k", tensor.Q8_0, 512, 200, 512},
		{"narrow output", tensor.Q8_0, 512, 2048, 64},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := plan.AddGemmPathAt(w, 0, x, 0, out, 0, tc.in, tc.out, tc.rows, tc.dtype, route.GemmF16); err == nil {
				t.Fatalf("invalid wide F16 GEMM was accepted")
			}
		})
	}
	if err := plan.AddGemmPathAt(w, 0, x, 0, out, 0, 2048, 512, 512, tensor.Q8_0, route.GemmMMQ); err == nil {
		t.Fatal("int8 MMQ was accepted through AddGemmPathAt")
	}
}
