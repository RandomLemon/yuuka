//go:build hip && linux

package qwen4exp

// qwen4MTPDepth chooses the draft depth from the measured acceptance history
// and per-cycle wall time. The recorded sweep puts depth 4 ahead at 128, 512,
// 2048, and 8192 prompt tokens on the production route, so the controller
// starts at depth 4 (bounded by the caller's maximum) and uses the recent
// accepted/drafted ratio to back off to depth 3 when a sequence rejects the
// extra draft. At long contexts where the verify-row attention cost grows and
// the depth-3 acceptance ratio stays low, it probes depth 2 for a small number
// of cycles and keeps the faster measured depth. This accounts for the
// context-dependent verify cost and the sequence's acceptance history instead
// of relying on a fixed short/long context prior.
type qwen4MTPDepthRate struct {
	cycles int
	rate   float64 // emitted tokens per nanosecond, exponential moving average
	ratio  float64 // accepted/drafted, exponential moving average
}

type qwen4MTPDepth struct {
	depth     int
	max       int
	context   int
	probeWait int
	// probe2Wait counts depth-3 cycles before a depth-2 probe; probe2Left is
	// the number of depth-2 cycles left before comparing measured rates.
	probe2Wait int
	probe2Left int
	window     [qwen4MTPDepthWindow]float64
	next       int
	filled     int
	rates      [5]qwen4MTPDepthRate
}

const (
	// qwen4MTPDepthFloor is the shallowest depth the acceptance gate keeps.
	// Measured depth 3 is ahead of depth 2 at every recorded short-context
	// cell, so the controller only decides whether the fourth draft pays.
	qwen4MTPDepthFloor = 3
	// qwen4MTPDepthGate is the recent accepted/drafted ratio below which the
	// deeper chain loses more verify time than it returns.
	qwen4MTPDepthGate = 0.75
	// qwen4MTPDepthWindow is the number of cycles kept in the ratio.
	qwen4MTPDepthWindow = 8
	// qwen4MTPDepthSamples is the number of cycles required before the gate can
	// drop the deeper chain.
	qwen4MTPDepthSamples = 4
	// qwen4MTPDepthProbeWait is the number of depth-3 cycles before the deeper
	// chain is probed again.
	qwen4MTPDepthProbeWait = 64
	// qwen4MTPDepthLowGate is the depth-3 acceptance ratio below which a long
	// context probes depth 2: at long contexts the extra verify row costs more
	// than a shallow chain with a weak extra draft returns.
	qwen4MTPDepthLowGate = 0.60
	// qwen4MTPDepthLongContext is the context length at which a low-acceptance
	// depth-3 sequence probes depth 2. Below it the recorded depth-3 cell beats
	// depth 2 and the probe is not paid.
	qwen4MTPDepthLongContext = 1024
	// qwen4MTPDepth2ProbeCycles is the number of cycles spent at depth 2 before
	// comparing its measured cycle rate with depth 3.
	qwen4MTPDepth2ProbeCycles = 4
	// qwen4MTPDepth2RateMargin is the fraction by which depth 2 must beat depth
	// 3's measured rate to stay at depth 2, and by which depth 3 must beat
	// depth 2 to return.
	qwen4MTPDepth2RateMargin = 0.05
)

func newQwen4MTPDepth(max, context int) qwen4MTPDepth {
	if max < 1 {
		max = 1
	}
	if context < 0 {
		context = 0
	}
	d := qwen4MTPDepth{max: max, context: context, probe2Wait: qwen4MTPDepthSamples}
	d.depth = min(qwen4MTPDepthFloor, max)
	if max >= 4 {
		// The deeper chain is the measured start at every recorded context; the
		// acceptance gate backs it off when a sequence starts rejecting drafts.
		d.depth = 4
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

// observeCycle updates the controller after one full verification cycle.
// drafted is the number of proposed drafts, accepted the number of drafts the
// target kept before the first rejection, emitted the number of tokens the
// cycle produced, nanos the measured wall time of the cycle, and truncated
// reports that the cycle was clipped by the remaining token budget rather than
// by the chosen depth. Truncated cycles and cycles whose draft count differs
// from the chosen depth do not change the policy.
func (d *qwen4MTPDepth) observeCycle(drafted, accepted, emitted int, nanos int64, truncated bool) {
	if drafted <= 0 || drafted > d.max || nanos <= 0 || truncated {
		return
	}
	r := &d.rates[drafted]
	cycleRate := float64(emitted) * 1e9 / float64(nanos)
	cycleRatio := float64(accepted) / float64(drafted)
	if r.cycles == 0 {
		r.rate = cycleRate
		r.ratio = cycleRatio
	} else {
		r.rate = 0.75*r.rate + 0.25*cycleRate
		r.ratio = 0.75*r.ratio + 0.25*cycleRatio
	}
	r.cycles++
	if d.depth != drafted {
		return
	}
	switch drafted {
	case 4:
		if d.max < 4 {
			return
		}
		d.window[d.next] = cycleRatio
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
			d.depth = min(qwen4MTPDepthFloor, d.max)
			d.probeWait = qwen4MTPDepthProbeWait
			d.probe2Wait = qwen4MTPDepthSamples
			d.filled, d.next = 0, 0
		}
	case 3:
		if d.probeWait > 0 {
			d.probeWait--
			if d.probeWait <= 0 && d.max >= 4 {
				d.depth = 4
				d.filled, d.next = 0, 0
				return
			}
		}
		if d.max >= 3 && d.context >= qwen4MTPDepthLongContext {
			if r.cycles >= qwen4MTPDepthSamples && r.ratio < qwen4MTPDepthLowGate {
				d.probe2Wait--
				if d.probe2Wait <= 0 {
					d.depth = 2
					d.probe2Left = qwen4MTPDepth2ProbeCycles
					d.probe2Wait = qwen4MTPDepthSamples
					return
				}
			} else {
				d.probe2Wait = qwen4MTPDepthSamples
			}
		}
	case 2:
		if d.probe2Left > 0 {
			d.probe2Left--
		}
		if d.probe2Left <= 0 {
			r3 := &d.rates[3]
			if d.max >= 3 && r3.cycles > 0 &&
				r3.rate > r.rate*(1+qwen4MTPDepth2RateMargin) {
				d.depth = 3
				d.probeWait = qwen4MTPDepthProbeWait
				d.probe2Wait = qwen4MTPDepthProbeWait
			} else {
				// Depth 2 measured faster at this context and acceptance
				// history: keep it and re-check after a hold so a sequence
				// that later recovers can return to a deeper chain.
				d.probe2Left = qwen4MTPDepthProbeWait
			}
		}
	}
}
