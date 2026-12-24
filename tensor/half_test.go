package tensor

import (
	"math"
	"testing"
)

func TestFloat16RoundTrip(t *testing.T) {
	values := []float32{0, 1, -1, 0.5, 65504, 6.103515625e-05, 5.960464477539063e-08, float32(math.Inf(1)), float32(math.Inf(-1))}
	for _, v := range values {
		half := Float32ToFloat16(v)
		got := Float16ToFloat32(half)
		if math.IsInf(float64(v), 0) {
			if !math.IsInf(float64(got), int(math.Copysign(1, float64(v)))) {
				t.Fatalf("half round trip %v -> %v", v, got)
			}
			continue
		}
		if v == 0 {
			if got != 0 || math.Signbit(float64(got)) != math.Signbit(float64(v)) {
				t.Fatalf("zero round trip %v -> %v", v, got)
			}
			continue
		}
		if math.Abs(float64(got-v)) > math.Abs(float64(v))*0.001 {
			t.Fatalf("half round trip %v -> %v", v, got)
		}
	}
}

func TestBFloat16ToFloat32(t *testing.T) {
	for _, bits := range []uint16{0, 0x8000, 1, 0x3fc0, 0xc020, 0x7f80, 0x7fc1} {
		if got := math.Float32bits(BFloat16ToFloat32(bits)); got != uint32(bits)<<16 {
			t.Errorf("BF16 bits %04x decoded as %08x", bits, got)
		}
	}
}
