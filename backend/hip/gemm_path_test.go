//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestGemmPathIsAlwaysExplicit pins that a plan never carries the AUTO path:
// SelectGemmPath resolves the measured implementation for a weight dtype, and
// every builder that accepts GemmAuto writes the resolved value into u[1].
func TestGemmPathIsAlwaysExplicit(t *testing.T) {
	for dtype, want := range map[tensor.DType]GemmPath{
		tensor.F32:   GemmF32Native,
		tensor.BF16:  GemmBF16Native,
		tensor.F16:   GemmWMMA,
		tensor.Q4_K:  GemmWMMA,
		tensor.Q8_0:  GemmWMMA,
		tensor.IQ4XS: GemmWMMA,
	} {
		if got := SelectGemmPath(dtype); got != want {
			t.Errorf("SelectGemmPath(%s) = %d, want %d", dtype, got, want)
		}
	}

	dev := openTestDevice(t)
	const nIn, nOut, rows = int64(256), int64(256), int64(8)
	weights := testBuffer(t, dev, int(nIn*nOut*4))
	input := testBuffer(t, dev, int(nIn*rows*4))
	out := testBuffer(t, dev, int(nOut*rows*4))
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	// The implicit builder and the explicit GemmAuto request both resolve.
	mustHIP(t, plan.AddGemmAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32))
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32, GemmAuto))
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.BF16, GemmAuto))
	// An explicit path is written as given.
	mustHIP(t, plan.AddGemmPathAt(weights, 0, input, 0, out, 0, nIn, nOut, rows, tensor.F32, GemmWMMA))

	ops := plan.Ops()
	if len(ops) != 4 {
		t.Fatalf("plan holds %d operations, want 4", len(ops))
	}
	for i, want := range []GemmPath{GemmF32Native, GemmF32Native, GemmBF16Native, GemmWMMA} {
		if got := GemmPath(ops[i].U[1]); got != want {
			t.Errorf("op %d path = %d, want %d", i, got, want)
		}
		if GemmPath(ops[i].U[1]) == GemmAuto {
			t.Errorf("op %d carries the AUTO path", i)
		}
	}
}
