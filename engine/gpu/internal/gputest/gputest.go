//go:build hip && linux

// Package gputest holds the test helpers the engine/gpu architecture packages
// share: the device probe, the fatal assertion for a call that can fail after
// the probe, the shared comparison helpers, and the fixed benchmark stream.
// Architecture-specific fixtures stay in the architecture packages.
package gputest

import (
	"math"
	"sync"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine"
)

// BenchmarkText is the fixed benchmark stream the prefill comparison driver
// tokenizes, so an attribution covers the same prefixes the release score uses.
// It is repeated rather than loaded from the driver's token file so a profile
// stays self-contained; the prefixes are identical because BPE encoding is
// deterministic for a leading token prefix.
const BenchmarkText = "The quick brown fox jumps over the lazy dog. "

// OK fails the test on any error. GPU tests use it for every call that can fail
// after the device probe, so a model-open, weight-upload, allocation, or ABI
// failure fails the test instead of skipping it.
func OK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

var (
	probeOnce sync.Once
	probeErr  error
)

// RequireHIP skips the calling test only when no HIP device is present. It is
// the only place a GPU test may skip on an error: every failure after this
// probe - model open, weight upload, allocation, plan build, ABI mismatch -
// must fail the test. The probe runs once per process.
func RequireHIP(t *testing.T) {
	t.Helper()
	probeOnce.Do(func() {
		dev, err := hip.Open(0)
		if err != nil {
			probeErr = err
			return
		}
		_ = dev.Close()
	})
	if probeErr != nil {
		t.Skipf("HIP device unavailable: %v", probeErr)
	}
}

// MaxDiff returns the largest absolute difference between two float slices of
// the same length; a length mismatch panics rather than comparing a prefix.
func MaxDiff(a, b []float32) float64 {
	worst := 0.0
	for i := range a {
		diff := math.Abs(float64(a[i] - b[i]))
		if diff > worst {
			worst = diff
		}
	}
	return worst
}

// Top1 returns the index of the largest value; an empty slice panics rather
// than reporting a position that does not exist.
func Top1(values []float32) int {
	best := 0
	for i, v := range values {
		if v > values[best] {
			best = i
		}
	}
	return best
}

// Argmax is the shared engine helper under the name the GPU tests use.
func Argmax(values []float32) int32 { return engine.Argmax(values) }
