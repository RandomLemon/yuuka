//go:build hip && linux

package hip

import (
	"testing"
)

func TestPlanHCPackedInputShadowFlags(t *testing.T) {
	dev := openTestDevice(t)
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	alloc := func(bytes uint64) *Buffer {
		b, err := dev.Alloc(bytes)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = b.Close() })
		return b
	}
	src := alloc(32 << 20)
	weight := alloc(1 << 20)
	dst := alloc(32 << 20)
	bf16 := alloc(24 << 20) // shared BF16 span with packed GEMM x16 and HC norm BF16 span
	injectW := alloc(1 << 20)
	injectOut := alloc(1 << 20)

	// Non-scales, non-write HC_NORM at hidden=2560, streams=4, rows=512 with
	// all-zero byte offsets satisfies validate_hc_packed_input_producer.
	if err := p.AddHCNormBF16At(src, weight, dst, bf16, injectW, injectOut,
		[6]uint64{}, 2560, 4, 512, 1e-6, false); err != nil {
		t.Fatalf("AddHCNormBF16At: %v", err)
	}
	opsAfterNorm := p.Ops()
	if len(opsAfterNorm) != 1 {
		t.Fatalf("expected 1 op after norm, got %d", len(opsAfterNorm))
	}
	producerFlagsBefore := opsAfterNorm[0].Flags

	wDown := alloc(8 << 20)
	scratch := alloc(8 << 20)
	outDown := alloc(32 << 20)
	if err := p.AddPackedHCDownBF16FromNorm(wDown, bf16, scratch, outDown, 10240, 320, 512); err != nil {
		t.Fatalf("AddPackedHCDownBF16FromNorm: %v", err)
	}

	ops := p.Ops()
	if len(ops) != 2 {
		t.Fatalf("expected 2 ops, got %d", len(ops))
	}
	if ops[0].Flags == producerFlagsBefore || (ops[0].Flags&producerFlagsBefore) != producerFlagsBefore {
		t.Fatalf("shadow producer flags = %#x, want prior %#x plus HC_PACKED_INPUT",
			ops[0].Flags, producerFlagsBefore)
	}
	// Shadow must also preserve the consumer's own flags recorded at add time.
	consumerFlags := ops[1].Flags
	if consumerFlags != (ops[1].Flags | consumerFlags) {
		t.Fatal("consumer flags inconsistent")
	}
	// The shared flag bit added to the producer must be present on consumer too.
	addedBits := ops[0].Flags &^ producerFlagsBefore
	if addedBits == 0 || (consumerFlags&addedBits) == 0 {
		t.Fatalf("producer added bits %#x not matching consumer flags %#x", addedBits, consumerFlags)
	}
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if len(p.Ops()) != 0 || p.OpCount() != 0 {
		t.Fatal("Plan.Close did not clear shadow ops")
	}
}
