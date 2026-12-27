//go:build hip && linux

package qwen35

import (
	"sync"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// moePrefillBenchmarkText is the fixed benchmark stream the prefill comparison
// driver tokenizes, so the attribution covers the same prefixes the release
// score uses.
const moePrefillBenchmarkText = "The quick brown fox jumps over the lazy dog. "

// qwen35OK fails the test on any error. GPU tests use it for every call that
// can fail after the device probe, so a model-open, weight-upload, allocation,
// or ABI failure fails the test instead of skipping it.
func qwen35OK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

var (
	hipProbeOnce sync.Once
	hipProbeErr  error
)

// qwen35RequireHIP skips the calling test only when no HIP device is present.
// It is the only place a qwen35 GPU test may skip on an error: every failure
// after this probe - model open, weight upload, allocation, plan build, ABI
// mismatch - must fail the test. The probe runs once per process.
func qwen35RequireHIP(t *testing.T) {
	t.Helper()
	hipProbeOnce.Do(func() {
		dev, err := hip.Open(0)
		if err != nil {
			hipProbeErr = err
			return
		}
		_ = dev.Close()
	})
	if hipProbeErr != nil {
		t.Skipf("HIP device unavailable: %v", hipProbeErr)
	}
}
