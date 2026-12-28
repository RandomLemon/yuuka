//go:build hip && linux

package qwen35

import (
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
)

// TestOpenAdmitsBeforeAllocating pins that a pool whose resident footprint does
// not fit is refused by the admission check, with its budget, before any device
// memory is allocated. Without admission the same request would fail later
// inside an allocation, after the weights were already uploaded.
func TestOpenAdmitsBeforeAllocating(t *testing.T) {
	qwen35RequireHIP(t)
	_, model, _, _ := tinyPrefillFixture(t, 64)

	// 2^20 blocks of 4096 positions is far beyond any device this project
	// targets, so the KV pools alone exceed the device total.
	_, err := Open(model, core.Options{Blocks: 1 << 20, BlockSize: 4096, PrefillChunk: 16}, Qwen35Options{})
	if err == nil || !strings.Contains(err.Error(), "qwen35 UMA admission denied") {
		t.Fatalf("oversized pool: err = %v, want an admission denial", err)
	}
	for _, field := range []string{"weights=", "pools=", "total=", "available=", "reserve=", "device_total="} {
		if !strings.Contains(err.Error(), field) {
			t.Fatalf("admission error %q does not report %s", err, field)
		}
	}
}

// TestOpenAdmitsTheFixturePool is the control for the denial above: the pool
// the tests use is admitted and the model opens.
func TestOpenAdmitsTheFixturePool(t *testing.T) {
	qwen35RequireHIP(t)
	_, model, _, _ := tinyPrefillFixture(t, 64)
	m, err := Open(model, core.Options{Blocks: 16, BlockSize: 8, PrefillChunk: 16}, Qwen35Options{})
	qwen35OK(t, err)
	qwen35OK(t, m.Close())
}
