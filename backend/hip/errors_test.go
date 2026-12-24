//go:build hip && linux

package hip

import (
	"errors"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestStatusErrorCodeClassification(t *testing.T) {
	cases := []struct {
		code    uint32
		want    error
		notWant error
	}{
		{statusCodeInvalidArgument, ErrInvalidArgument, ErrDevice},
		{statusCodeUnsupported, ErrUnsupported, ErrInvalidArgument},
		{statusCodeDevice, ErrDevice, ErrAllocation},
		{statusCodeAllocation, ErrAllocation, ErrDevice},
		{statusCodeInternal, ErrInternal, ErrDevice},
		{999, ErrInternal, ErrUnsupported}, // unknown codes map to ErrInternal
	}
	for _, tc := range cases {
		err := statusErrorCode(tc.code, "unit_op", "native detail")
		if !errors.Is(err, tc.want) {
			t.Fatalf("code %d error = %v, want errors.Is %v", tc.code, err, tc.want)
		}
		if errors.Is(err, tc.notWant) {
			t.Fatalf("code %d error %v must not match %v", tc.code, err, tc.notWant)
		}
		if !strings.Contains(err.Error(), "unit_op") || !strings.Contains(err.Error(), "native detail") {
			t.Fatalf("code %d error %v lost context or message", tc.code, err)
		}
	}
}

func TestHIPStatusErrorsEndToEnd(t *testing.T) {
	// Out-of-range device index returns INVALID_ARGUMENT.
	if _, err := Open(1 << 20); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Open out-of-range index error = %v, want ErrInvalidArgument", err)
	}
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	// Zero-byte allocation returns INVALID_ARGUMENT.
	if _, err := dev.Alloc(0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Alloc(0) error = %v, want ErrInvalidArgument", err)
	}
	// 64 TiB exceeds UMA addressable RAM: hipMalloc fails with ALLOCATION.
	big, err := dev.Alloc(uint64(64) << 40)
	if err == nil {
		_ = big.Close()
		t.Skip("device unexpectedly allocated 64 TiB virtual allocation")
	}
	if !errors.Is(err, ErrAllocation) {
		t.Fatalf("Alloc(64 TiB) error = %v, want ErrAllocation", err)
	}
}

func TestCapabilityPrechecksWrapErrUnsupported(t *testing.T) {
	unknown := tensor.DType(999)
	if err := checkMoEDType(unknown, 128); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("checkMoEDType unknown error = %v, want ErrUnsupported", err)
	}
	if err := checkGemvDType(unknown, 256); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("checkGemvDType unknown error = %v, want ErrUnsupported", err)
	}
	if _, err := KVRowBytes(unknown, 64); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("KVRowBytes unknown error = %v, want ErrUnsupported", err)
	}
	// Narrow pair dtype whitelist removed: C++ yuuka_plan_add is authoritative
	// and classifies unsupported dtypes as ErrUnsupported through statusError.
	dev := openTestDevice(t)
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	b, err := dev.Alloc(1 << 20)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	err = p.AddPrefillNarrowPairVariantAt(b, 0, b, 0, b, 0, b, 0, b, 0,
		512, 512, 32, tensor.IQ3S, PrefillPairDefault)
	if !errors.Is(err, ErrUnsupported) {
		t.Fatalf("narrow pair IQ3_S rejection = %v, want ErrUnsupported from C++ validator", err)
	}
}
