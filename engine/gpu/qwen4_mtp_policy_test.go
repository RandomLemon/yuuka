//go:build hip && linux

package gpu

import "testing"

// TestQwen4MTPDepthController pins the adaptive draft policy: it keeps depth 4
// while the recent accepted/drafted ratio is above the gate, tolerates one
// three-of-four cycle, backs off to depth 3 when the ratio falls, and probes
// depth 4 again after the hold.
func TestQwen4MTPDepthController(t *testing.T) {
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
	for range qwen4MTPDepthSamples {
		d.observe(4, 4, false)
	}
	if d.depth != 4 {
		t.Fatalf("dropped after accepted chains: %d", d.depth)
	}

	// One three-of-four cycle stays above the gate.
	d.observe(3, 4, false)
	if d.depth != 4 {
		t.Fatalf("dropped after one three-of-four cycle: %d", d.depth)
	}

	// Two weak cycles pull the recent ratio below the gate.
	d.observe(0, 4, false)
	d.observe(0, 4, false)
	if d.depth != qwen4MTPDepthFloor || d.probeWait != qwen4MTPDepthProbeWait {
		t.Fatalf("weak cycles: depth=%d wait=%d, want %d/%d",
			d.depth, d.probeWait, qwen4MTPDepthFloor, qwen4MTPDepthProbeWait)
	}

	// The hold elapses and the deeper chain is probed again.
	for range qwen4MTPDepthProbeWait {
		d.observe(3, 3, false)
	}
	if d.depth != 4 {
		t.Fatalf("depth %d after the probe hold, want 4", d.depth)
	}

	// A caller maximum below four keeps the deepest allowed depth.
	m := newQwen4MTPDepth(3, 128)
	if m.depth != 3 {
		t.Fatalf("max-3 depth %d, want 3", m.depth)
	}
	m.observe(0, 4, false)
	if m.depth != 3 {
		t.Fatalf("max-3 depth moved to %d", m.depth)
	}
	if l := newQwen4MTPDepth(2, 128); l.depth != 2 {
		t.Fatalf("max-2 depth %d, want 2", l.depth)
	}

	// The context prior starts short prompts deep and long prompts at the floor.
	if s := newQwen4MTPDepth(4, 512); s.depth != 4 {
		t.Fatalf("512-context depth %d, want 4", s.depth)
	}
	if l := newQwen4MTPDepth(4, 2048); l.depth != qwen4MTPDepthFloor {
		t.Fatalf("2048-context depth %d, want %d", l.depth, qwen4MTPDepthFloor)
	}

	// A chain clipped by the remaining budget supplies no sample.
	c := newQwen4MTPDepth(4, 128)
	for range qwen4MTPDepthSamples + 2 {
		c.observe(0, 0, true)
	}
	if c.depth != 4 || c.filled != 0 {
		t.Fatalf("truncated cycles moved the controller: depth=%d filled=%d", c.depth, c.filled)
	}
}
