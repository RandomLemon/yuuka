//go:build hip && linux

package qwen35

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// moePrefillBenchmarkText is the fixed benchmark stream the prefill comparison
// driver tokenizes, so the attribution covers the same prefixes the release
// score uses.
const moePrefillBenchmarkText = "The quick brown fox jumps over the lazy dog. "

func qwen35OK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func qwen35RequireHIP(t *testing.T) {
	t.Helper()
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	_ = dev.Close()
}
