//go:build hip && linux

package hip

import (
	"errors"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestAddGemvRejectsUndersizedBuffer(t *testing.T) {
	dev := openTestDevice(t)
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	w, err := dev.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	x, err := dev.Alloc(256 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	out, err := dev.Alloc(4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if err := plan.AddGemv(w, x, out, 256, 4, tensor.Q4_K); err == nil {
		t.Fatal("undersized weight buffer was accepted")
	}
	if plan.OpCount() != 0 {
		t.Fatalf("rejected operation was added: %d", plan.OpCount())
	}
}

func TestAttentionHeadDimUnsupported(t *testing.T) {
	var plan Plan
	cases := []struct {
		name string
		err  error
	}{
		{
			name: "prefill",
			err:  plan.AddAttentionPrefillAt(nil, 0, nil, nil, nil, 0, 1, 1, 257, 257, 1, 1, 1),
		},
		{
			name: "paged decode",
			err:  plan.AddAttentionPagedAt(nil, nil, nil, nil, nil, nil, 1, 1, 257, 257, 1, 1, 1, 1),
		},
		{
			name: "paged prefill",
			err:  plan.AddAttentionPrefillPagedResolvedAt(nil, 0, nil, nil, nil, 0, nil, nil, 1, 1, 257, 257, 1, 1, 1, 1, tensor.F32, 0, false, AttentionPrefillPagedRoute{}),
		},
	}
	for _, tc := range cases {
		if !errors.Is(tc.err, ErrUnsupported) {
			t.Errorf("%s: error = %v, want ErrUnsupported", tc.name, tc.err)
		}
	}
}
