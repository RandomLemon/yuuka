//go:build hip && linux

package qwen4exp

import "testing"

// TestQwen4MTPDepthController pins the adaptive draft policy: it starts at
// depth 4, backs off to depth 3 when the recent accepted/drafted ratio falls
// below the gate, probes depth 4 again after the hold, and only probes depth 2
// at long contexts with persistently low depth-3 acceptance, keeping the
// measured faster depth.
func TestQwen4MTPDepthController(t *testing.T) {
	const cycle = int64(40_000_000) // 40 ms
	accept4 := func(d *qwen4MTPDepth, accepted int) {
		d.observeCycle(4, accepted, 4, cycle, false)
	}
	d := newQwen4MTPDepth(4, 128)
	if d.depth != 4 {
		t.Fatalf("start depth %d, want 4", d.depth)
	}
	if got := d.choose(10); got != 4 {
		t.Fatalf("choose(10) = %d, want 4", got)
	}
	if got := d.choose(2); got != 2 {
		t.Fatalf("choose(2) = %d, want 2", got)
	}

	// Fully accepted chains keep the deeper depth.
	for range qwen4MTPDepthSamples + 1 {
		accept4(&d, 4)
	}
	if d.depth != 4 {
		t.Fatalf("dropped after accepted chains: %d", d.depth)
	}

	// One three-of-four cycle stays above the gate.
	accept4(&d, 3)
	if d.depth != 4 {
		t.Fatalf("dropped after one three-of-four cycle: %d", d.depth)
	}

	// Two weak cycles pull the recent ratio below the gate.
	accept4(&d, 0)
	accept4(&d, 0)
	if d.depth != qwen4MTPDepthFloor || d.probeWait != qwen4MTPDepthProbeWait {
		t.Fatalf("weak cycles: depth=%d wait=%d, want %d/%d",
			d.depth, d.probeWait, qwen4MTPDepthFloor, qwen4MTPDepthProbeWait)
	}

	// The hold elapses and the deeper chain is probed again.
	for range qwen4MTPDepthProbeWait {
		d.observeCycle(3, 3, 3, cycle, false)
	}
	if d.depth != 4 {
		t.Fatalf("depth %d after the probe hold, want 4", d.depth)
	}

	// A caller maximum below four keeps the deepest allowed depth.
	m := newQwen4MTPDepth(3, 128)
	if m.depth != 3 {
		t.Fatalf("max-3 depth %d, want 3", m.depth)
	}
	for range qwen4MTPDepthSamples + 2 {
		m.observeCycle(3, 0, 1, cycle, false)
	}
	if m.depth != 3 {
		t.Fatalf("max-3 depth moved to %d at a short context", m.depth)
	}
	if l := newQwen4MTPDepth(2, 128); l.depth != 2 {
		t.Fatalf("max-2 depth %d, want 2", l.depth)
	}

	// The production route starts at the deeper chain at every recorded
	// context; a sequence that rejects the extra draft backs off through the
	// acceptance gate and probes again after the hold.
	if s := newQwen4MTPDepth(4, 512); s.depth != 4 {
		t.Fatalf("512-context depth %d, want 4", s.depth)
	}
	if l := newQwen4MTPDepth(4, 2048); l.depth != 4 {
		t.Fatalf("2048-context depth %d, want 4", l.depth)
	}
	if h := newQwen4MTPDepth(4, 8192); h.depth != 4 {
		t.Fatalf("8192-context depth %d, want 4", h.depth)
	}

	// A chain clipped by the remaining budget supplies no sample.
	c := newQwen4MTPDepth(4, 128)
	for range qwen4MTPDepthSamples + 2 {
		c.observeCycle(4, 0, 4, cycle, true)
	}
	if c.depth != 4 || c.rates[4].cycles != 0 {
		t.Fatalf("truncated cycles moved the controller: depth=%d cycles=%d",
			c.depth, c.rates[4].cycles)
	}

	// At a short context a low depth-3 acceptance stays at depth 3.
	short := newQwen4MTPDepth(4, 128)
	for range qwen4MTPDepthSamples + 2 {
		short.observeCycle(4, 0, 4, cycle, false)
	}
	for range qwen4MTPDepthSamples * 3 {
		short.observeCycle(3, 0, 1, cycle, false)
	}
	if short.depth != 3 {
		t.Fatalf("short-context low acceptance depth=%d, want 3", short.depth)
	}

	// At a long context low depth-3 acceptance probes depth 2. When depth 2
	// measures slower than depth 3 (shorter cycle but fewer emitted tokens),
	// the controller returns to depth 3.
	long := newQwen4MTPDepth(4, 2048)
	for range qwen4MTPDepthSamples {
		long.observeCycle(4, 0, 4, 80_000_000, false)
	}
	if long.depth != 3 {
		t.Fatalf("long context gate depth=%d, want 3", long.depth)
	}
	for range qwen4MTPDepthSamples * 2 {
		long.observeCycle(3, 1, 2, 60_000_000, false)
	}
	if long.depth != 2 {
		t.Fatalf("long context low acceptance depth=%d, want 2 probe", long.depth)
	}
	// At depth 2 the measured rate is 1 token / 60 ms; depth 3 measured
	// 2 tokens / 60 ms, so the probe returns to depth 3 after its cycles.
	for range qwen4MTPDepth2ProbeCycles {
		long.observeCycle(2, 1, 1, 50_000_000, false)
	}
	if long.depth != 3 {
		t.Fatalf("slower depth 2 did not return to depth 3: depth=%d", long.depth)
	}

	// When depth 2 measures faster (here a much shorter cycle relative to its
	// emitted tokens), the controller keeps it after the probe.
	long2 := newQwen4MTPDepth(4, 2048)
	for range qwen4MTPDepthSamples {
		long2.observeCycle(4, 0, 4, 80_000_000, false)
	}
	for range qwen4MTPDepthSamples * 2 {
		long2.observeCycle(3, 1, 2, 60_000_000, false)
	}
	if long2.depth != 2 {
		t.Fatalf("long2 probe depth=%d, want 2", long2.depth)
	}
	for range qwen4MTPDepth2ProbeCycles {
		long2.observeCycle(2, 2, 2, 20_000_000, false)
	}
	if long2.depth != 2 {
		t.Fatalf("faster depth 2 was not kept: depth=%d", long2.depth)
	}
}
