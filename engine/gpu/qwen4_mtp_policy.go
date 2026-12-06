//go:build hip && linux

package gpu

// qwen4MTPDepth chooses between the measured working depths. The sweep in
// docs/benchmarks/qwen4_35b_a3b.md puts depth 4 ahead at 128 and 512 tokens and
// depth 3 ahead at 2048. The verify pays for every proposed row, so the
// controller watches the recent accepted/drafted ratio and keeps depth 4 only
// while it stays above a gate; otherwise it backs off to the measured floor
// (depth 3) and probes the deeper chain again after a bounded interval. Below a
// caller maximum of four it keeps the deepest allowed depth.
type qwen4MTPDepth struct {
	depth     int
	max       int
	probeWait int
	window    [qwen4MTPDepthWindow]float64
	next      int
	filled    int
}

const (
	// qwen4MTPDepthFloor is the shallowest depth the controller keeps. Measured
	// depth 3 is ahead of depth 2 at every recorded context, so the controller
	// only decides whether the fourth draft pays.
	qwen4MTPDepthFloor = 3
	// qwen4MTPDepthGate is the recent accepted/drafted ratio below which the
	// deeper chain loses more verify time than it returns. The measured cells
	// average 0.95 at 128, 0.87 at 512, and 0.67 at 2048.
	qwen4MTPDepthGate = 0.75
	// qwen4MTPDepthWindow is the number of cycles kept in the ratio.
	qwen4MTPDepthWindow = 8
	// qwen4MTPDepthSamples is the number of cycles required before the gate can
	// drop the deeper chain.
	qwen4MTPDepthSamples = 4
	// qwen4MTPDepthShortContext is the prompt length below which the measured
	// depth 4 is the better start. The sweep puts depth 4 ahead at 128 and 512
	// and depth 3 ahead at 2048; the controller still adapts from this prior.
	qwen4MTPDepthShortContext = 1024
	// qwen4MTPDepthProbeWait is the number of depth-3 cycles before the deeper
	// chain is probed again. It keeps a context that rejects the extra row from
	// oscillating on every cycle.
	qwen4MTPDepthProbeWait = 64
)

func newQwen4MTPDepth(max, context int) qwen4MTPDepth {
	if max < 1 {
		max = 1
	}
	d := qwen4MTPDepth{max: max}
	d.depth = min(qwen4MTPDepthFloor, max)
	if max >= 4 && context < qwen4MTPDepthShortContext {
		// Start at the deeper chain so its acceptance is measured immediately.
		d.depth = 4
	} else {
		d.probeWait = qwen4MTPDepthProbeWait
	}
	return d
}

// choose returns the draft count for one cycle, bounded by the remaining token
// budget.
func (d *qwen4MTPDepth) choose(budget int) int {
	if budget <= 0 {
		return 0
	}
	return min(min(d.depth, d.max), budget)
}

// observe updates the depth after a cycle. accepted is the number of drafts the
// target kept before the first rejection, drafted is the proposed count, and
// truncated reports that the cycle was clipped by the remaining budget rather
// than by the chosen depth. Only depth-4 cycles price the fourth draft.
func (d *qwen4MTPDepth) observe(accepted, drafted int, truncated bool) {
	if drafted <= 0 || truncated || d.max < 4 {
		return
	}
	if drafted == 4 {
		d.window[d.next] = float64(accepted) / float64(drafted)
		d.next = (d.next + 1) % len(d.window)
		if d.filled < len(d.window) {
			d.filled++
		}
		if d.filled < qwen4MTPDepthSamples {
			return
		}
		total := 0.0
		for i := 0; i < d.filled; i++ {
			total += d.window[i]
		}
		if total/float64(d.filled) < qwen4MTPDepthGate {
			d.depth = qwen4MTPDepthFloor
			d.probeWait = qwen4MTPDepthProbeWait
			d.filled, d.next = 0, 0
		}
		return
	}
	if d.depth == qwen4MTPDepthFloor {
		d.probeWait--
		if d.probeWait <= 0 {
			d.depth = 4
			d.filled, d.next = 0, 0
		}
	}
}
