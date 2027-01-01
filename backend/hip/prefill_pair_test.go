//go:build hip && linux

package hip

import (
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestPrefillPairVariantPlan pins ABI 50 on PREFILL_Q8_0_PAIR: the variant
// marshals to route 0 or route 1, the wide Q8_0 route matches route 0 bit for
// bit, BF16 plans use the same wide route, and the Go wrapper rejects unknown
// variants and shapes the wide kernel cannot serve.
func TestPrefillPairVariantPlan(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	const width, rank, rows = 2048, 32, 128
	packedA, _ := packedTestRows(t, tensor.Q8_0, width, rank, 7)
	packedB, _ := packedTestRows(t, tensor.Q8_0, width, rank, 13)
	x := make([]float32, rows*width)
	for i := range x {
		x[i] = float32((i*17+i/9)%29-14) / 64
	}
	wA, err := dev.Alloc(uint64(len(packedA)))
	mustHIP(t, err)
	defer wA.Close()
	mustHIP(t, dev.Upload(wA, packedA))
	wB, err := dev.Alloc(uint64(len(packedB)))
	mustHIP(t, err)
	defer wB.Close()
	mustHIP(t, dev.Upload(wB, packedB))
	act := testFloats(t, dev, x)
	baseA := testBuffer(t, dev, rows*rank*4)
	baseB := testBuffer(t, dev, rows*rank*4)
	wideA := testBuffer(t, dev, rows*rank*4)
	wideB := testBuffer(t, dev, rows*rank*4)

	mustHIP(t, plan.AddPrefillNarrowPairVariantAt(
		wA, 0, wB, 0, act, 0, baseA, 0, baseB, 0, width, rank, rows,
		tensor.Q8_0, PrefillPairDefault))
	mustHIP(t, plan.AddPrefillNarrowPairVariantAt(
		wA, 0, wB, 0, act, 0, wideA, 0, wideB, 0, width, rank, rows,
		tensor.Q8_0, PrefillPairWide))
	ops := plan.Ops()
	if len(ops) != 2 || ops[0].Route != 0 || ops[1].Route != opinfo.RoutePrefillPairWide {
		t.Fatalf("prefill pair op routes = %+v", []uint32{ops[0].Route, ops[1].Route})
	}
	mustHIP(t, plan.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())
	for i, pair := range [][2]*Buffer{{baseA, wideA}, {baseB, wideB}} {
		base := make([]float32, rows*rank)
		wide := make([]float32, rows*rank)
		mustHIP(t, dev.DownloadFloats(base, pair[0]))
		mustHIP(t, dev.DownloadFloats(wide, pair[1]))
		for j := range base {
			if math.Float32bits(base[j]) != math.Float32bits(wide[j]) {
				t.Fatalf("output %d element %d: route 0 %g, wide %g", i, j, base[j], wide[j])
			}
		}
	}

	if err := plan.AddPrefillNarrowPairVariantAt(
		wA, 0, wB, 0, act, 0, wideA, 0, wideB, 0, width, 16, rows,
		tensor.Q8_0, PrefillPairWide); err == nil {
		t.Fatal("wide prefill pair accepted a rank not divisible by 32")
	}
	if err := plan.AddPrefillNarrowPairVariantAt(
		wA, 0, wB, 0, act, 0, wideA, 0, wideB, 0, width, rank, rows,
		tensor.Q8_0, PrefillPairVariant(7)); err == nil {
		t.Fatal("unknown prefill pair variant accepted")
	}
	if err := plan.AddPrefillNarrowPairVariantAt(
		wA, 0, wB, 0, act, 0, wideA, 0, wideB, 0, 64, rank, rows,
		tensor.BF16, PrefillPairWide); err != nil {
		t.Fatalf("wide BF16 pair variant rejected: %v", err)
	}
}
