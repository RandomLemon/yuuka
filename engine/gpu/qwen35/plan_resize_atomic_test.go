//go:build hip && linux

package qwen35

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestQwen35ResizeFailureAtomicPreservesOldPrefill(t *testing.T) {
	qwen35RequireHIP(t)
	_, model, _, ids := tinyPrefillFixture(t, 96)
	gm, err := Open(model, core.Options{
		Blocks: 16, BlockSize: 16, PrefillChunk: 16, KVType: tensor.F32, KVTypeSet: true,
	}, Qwen35Options{})
	qwen35OK(t, err)
	defer func() { qwen35OK(t, gm.Close()) }()
	table := memory.NewTable(gm.Allocator())
	defer table.Release()
	qwen35OK(t, table.Cover(64))
	s, err := gm.NewSession(table, 0, nil, core.SessionOptions{})
	qwen35OK(t, err)
	defer func() { qwen35OK(t, s.Close()) }()

	base, err := s.Prefill(ids[:24], true)
	qwen35OK(t, err)
	baseCopy := slices.Clone(base)
	rows0, gen0 := gm.prefillRows, gm.prefillGen
	bufs0 := append([]*hip.Buffer(nil), gm.prefillAll...)

	calls := 0
	gm.prefillAllocHook = func(bytes uint64) (*hip.Buffer, error) {
		calls++
		if calls == 3 {
			return nil, errors.New("injected qwen35 prefill alloc failure")
		}
		return gm.device.Alloc(bytes)
	}
	err = gm.SetPrefillChunk(32)
	gm.prefillAllocHook = nil
	if err == nil || !strings.Contains(err.Error(), "injected qwen35 prefill alloc failure") {
		t.Fatalf("qwen35 SetPrefillChunk failure error = %v", err)
	}
	if gm.prefillRows != rows0 || gm.prefillGen != gen0 || !slices.Equal(gm.prefillAll, bufs0) {
		t.Fatalf("qwen35 failed resize modified live buffers: rows=%d gen=%d bufsMatch=%v", gm.prefillRows, gm.prefillGen, slices.Equal(gm.prefillAll, bufs0))
	}
	// Old plans and buffers remain intact and reusable after reset.
	qwen35OK(t, s.Reset())
	got, err := s.Prefill(ids[:24], true)
	qwen35OK(t, err)
	if !slices.Equal(baseCopy, got) {
		t.Fatal("qwen35 Prefill after failed resize differs from baseline")
	}
}
