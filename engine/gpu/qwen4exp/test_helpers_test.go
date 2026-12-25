//go:build hip && linux

package qwen4exp

import (
	"math"

	"github.com/yuuka-ai/yuuka/engine"
)

func maxDiff(a, b []float32) float64 {
	worst := 0.0
	for i := range a {
		diff := math.Abs(float64(a[i] - b[i]))
		if diff > worst {
			worst = diff
		}
	}
	return worst
}

func top1(values []float32) int {
	best := 0
	for i, v := range values {
		if v > values[best] {
			best = i
		}
	}
	return best
}

// argmax is the shared engine helper under the name the GPU tests use.
func argmax(values []float32) int32 { return engine.Argmax(values) }
