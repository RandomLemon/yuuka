//go:build hip && linux

package gpu

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestQwen4ResizeFailureAtomicPreservesPlansUsageAndBuffers(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4Fixture(t)
	r, err := NewQwen4RuntimeWithOptions(reader, model, 128,
		Options{PrefillChunk: 64, KVType: tensor.F16, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	s := r.session
	m := r.model

	prompt := qwen4Tokens(100)
	baseline, err := r.Forward(prompt)
	qwen4OK(t, err)
	usage0 := r.MemoryUsage()
	rows0 := m.PrefillChunk()
	gen0 := m.prefillGen
	snapPlans := make(map[prefillPlanKey]*hip.Plan, len(s.prefillPlans))
	for k, p := range s.prefillPlans {
		snapPlans[k] = p
	}

	// Inject allocation failure on the 3rd workspace buffer allocation of resize.
	var allocCalls int
	m.prefillAllocHook = func(bytes uint64) (*hip.Buffer, error) {
		allocCalls++
		if allocCalls == 3 {
			return nil, errors.New("injected prefill allocation failure")
		}
		return m.device.Alloc(bytes)
	}
	err = m.SetPrefillChunk(96)
	m.prefillAllocHook = nil
	if err == nil || !strings.Contains(err.Error(), "injected prefill allocation failure") {
		t.Fatalf("SetPrefillChunk with injected failure error = %v", err)
	}
	if m.PrefillChunk() != rows0 || m.prefillGen != gen0 || r.MemoryUsage() != usage0 {
		t.Fatalf("failed resize mutated model state: rows=%d/%d gen=%d/%d usageEqual=%v",
			m.PrefillChunk(), rows0, m.prefillGen, gen0, r.MemoryUsage() == usage0)
	}
	if len(s.prefillPlans) != len(snapPlans) {
		t.Fatalf("failed resize invalidated cached plans: len=%d want %d", len(s.prefillPlans), len(snapPlans))
	}
	for k, p := range snapPlans {
		if s.prefillPlans[k] != p {
			t.Fatalf("cached plan pointer changed for key %+v after failed resize", k)
		}
	}

	// Old plans and buffers still execute and produce bitwise-identical logits.
	qwen4OK(t, s.Reset())
	after, err := r.Forward(prompt)
	qwen4OK(t, err)
	if !slices.Equal(baseline, after) {
		t.Fatal("Prefill after failed resize differs from baseline (old buffers/plans damaged)")
	}

	// Clean retry succeeds, advances generation once, and rebuilds plans.
	qwen4OK(t, m.SetPrefillChunk(96))
	if m.PrefillChunk() != 96 || m.prefillGen != gen0+1 {
		t.Fatalf("successful resize state: rows=%d gen=%d want 96 gen=%d", m.PrefillChunk(), m.prefillGen, gen0+1)
	}
	qwen4OK(t, s.Reset())
	_, err = r.Forward(prompt)
	qwen4OK(t, err)
}

func TestQwen35ResizeFailureAtomicPreservesOldPrefill(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model, _, ids := tinyPrefillFixture(t, 96)
	gm, err := Open(reader, model, Options{
		Blocks: 16, BlockSize: 16, PrefillChunk: 16, KVType: tensor.F32, KVTypeSet: true,
	}, Qwen35Options{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gm.Close()) }()
	table := memory.NewTable(gm.Allocator())
	defer table.Release()
	qwen4OK(t, table.Cover(64))
	s, err := gm.NewSession(table, 0, nil, SessionOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, s.Close()) }()

	base, err := s.Prefill(ids[:24], true)
	qwen4OK(t, err)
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
	qwen4OK(t, s.Reset())
	got, err := s.Prefill(ids[:24], true)
	qwen4OK(t, err)
	if !slices.Equal(baseCopy, got) {
		t.Fatal("qwen35 Prefill after failed resize differs from baseline")
	}
}

func TestPrefillPlanKeyCoversModeSlotRowsAndDiagIsolation(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4Fixture(t)
	r, err := NewQwen4RuntimeWithOptions(reader, model, 128,
		Options{PrefillChunk: 32, KVType: tensor.F16, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	s := r.session
	m := r.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()

	k0 := prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: 16}
	k1 := prefillPlanKey{Mode: prefillLastLogit, Slot: 1, Rows: 16}
	p0, err := s.prefillPlan(16, prefillLastLogit, 0)
	qwen4OK(t, err)
	p1, err := s.prefillPlan(16, prefillLastLogit, 1)
	qwen4OK(t, err)
	if p0 == p1 || s.prefillPlans[k0] != p0 || s.prefillPlans[k1] != p1 {
		t.Fatalf("slot-specific plans not keyed distinctly: p0=%p p1=%p", p0, p1)
	}
	// All-logits mode with slot 1 must not collide with slot 0 in cache.
	la0, err := s.prefillPlan(8, prefillAllLogits, 0)
	qwen4OK(t, err)
	la1, err := s.prefillPlan(8, prefillAllLogits, 1)
	qwen4OK(t, err)
	if la0 == la1 {
		t.Fatal("all-logits plan with slot 1 reused slot-0 plan from cache")
	}
	prodCount := len(s.prefillPlans)
	// Diagnostic build must land in diagPlans and never overwrite production keys.
	m.moeDiag = &qwen4MoEDiag{dumpLayer: 0, dumpActive: true}
	pd, err := s.prefillPlan(16, prefillLastLogit, 0)
	qwen4OK(t, err)
	m.moeDiag = nil
	if pd == p0 || len(s.diagPlans) == 0 || len(s.prefillPlans) != prodCount || s.prefillPlans[k0] != p0 {
		t.Fatalf("diag plan polluted production cache: pd==p0=%v diagLen=%d prodLen=%d/%d",
			pd == p0, len(s.diagPlans), len(s.prefillPlans), prodCount)
	}
}

func TestRouteSettersRejectSharedMultiSessionServing(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4Fixture(t)
	gm, err := OpenQwen4(reader, model, Options{
		BlockSize: 16, Blocks: 16, PrefillChunk: 16, KVType: tensor.F32, KVTypeSet: true,
	}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gm.Close()) }()

	t1 := memory.NewTable(gm.Allocator())
	defer t1.Release()
	qwen4OK(t, t1.Cover(32))
	t2 := memory.NewTable(gm.Allocator())
	defer t2.Release()
	qwen4OK(t, t2.Cover(32))
	s1, err := gm.NewSession(t1, 0, nil, SessionOptions{})
	qwen4OK(t, err)
	s2, err := gm.NewSession(t2, 0, nil, SessionOptions{})
	qwen4OK(t, err)
	if gm.active != 2 {
		t.Fatalf("expected 2 active sessions, got %d", gm.active)
	}

	if err := gm.SetPackedHCDown(false); err == nil || !strings.Contains(err.Error(), "active") {
		t.Fatalf("SetPackedHCDown with 2 active sessions err = %v", err)
	}
	beforeMoE := gm.opts.MoEVerifySelected
	if err := gm.SetMoEVerifySelected(!beforeMoE); err == nil {
		t.Fatal("SetMoEVerifySelected with 2 active sessions succeeded")
	}
	beforeMTP := gm.opts.MTPAdaptiveDepth
	if err := gm.SetMTPAdaptiveDepth(!beforeMTP); err == nil {
		t.Fatal("SetMTPAdaptiveDepth with 2 active sessions succeeded")
	}
	if gm.opts.MoEVerifySelected != beforeMoE || gm.opts.MTPAdaptiveDepth != beforeMTP {
		t.Fatal("rejected route setters mutated model options")
	}
	qwen4OK(t, s2.Close())
	if err := gm.SetMTPAdaptiveDepth(!beforeMTP); err != nil {
		t.Fatalf("SetMTPAdaptiveDepth after closing second session: %v", err)
	}
	qwen4OK(t, gm.SetMTPAdaptiveDepth(beforeMTP))
	qwen4OK(t, s1.Close())
}
