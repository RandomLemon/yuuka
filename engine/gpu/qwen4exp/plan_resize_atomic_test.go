//go:build hip && linux

package qwen4exp

import (
	"errors"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"slices"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestQwen4ResizeFailureAtomicPreservesPlansUsageAndBuffers(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	r, err := NewQwen4RuntimeWithOptions(model, 128,
		core.Options{PrefillChunk: 64, KVType: tensor.F16, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	s := r.Session
	m := r.Model

	prompt := qwen4Tokens(100)
	baseline, err := r.Forward(prompt)
	qwen4OK(t, err)
	usage0 := r.MemoryUsage()
	rows0 := m.PrefillChunk()
	gen0 := m.prefillGen
	snapPlans := make(map[prefillPlanKey]*hip.Plan, s.plans.Production().Len())
	s.plans.Production().Range(func(k prefillPlanKey, p *hip.Plan) {
		snapPlans[k] = p
	})

	// Inject allocation failure on the 3rd workspace buffer allocation of resize.
	var allocCalls int
	m.prefillAllocHook = func(bytes uint64) (*hip.Buffer, error) {
		allocCalls++
		if allocCalls == 3 {
			return nil, errors.New("injected prefill allocation failure")
		}
		return m.Device.Alloc(bytes)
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
	if s.plans.Production().Len() != len(snapPlans) {
		t.Fatalf("failed resize invalidated cached plans: len=%d want %d",
			s.plans.Production().Len(), len(snapPlans))
	}
	for k, p := range snapPlans {
		if s.plans.Production().Get(k) != p {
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

func TestPrefillPlanKeyCoversModeSlotRowsAndDiagIsolation(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	r, err := NewQwen4RuntimeWithOptions(model, 128,
		core.Options{PrefillChunk: 32, KVType: tensor.F16, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	s := r.Session
	m := r.Model
	m.StepMu.Lock()
	defer m.StepMu.Unlock()

	k0 := prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: 16}
	k1 := prefillPlanKey{Mode: prefillLastLogit, Slot: 1, Rows: 16}
	p0, err := s.prefillPlan(16, prefillLastLogit, 0)
	qwen4OK(t, err)
	p1, err := s.prefillPlan(16, prefillLastLogit, 1)
	qwen4OK(t, err)
	if p0 == p1 || s.plans.Production().Get(k0) != p0 || s.plans.Production().Get(k1) != p1 {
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
	prodCount := s.plans.Production().Len()
	// Diagnostic build must land in the isolated cache and never overwrite
	// production keys.
	m.moeDiag = &qwen4MoEDiag{dumpLayer: 0, dumpActive: true}
	pd, err := s.prefillPlan(16, prefillLastLogit, 0)
	qwen4OK(t, err)
	m.moeDiag = nil
	if pd == p0 || s.plans.Diagnostic().Len() == 0 ||
		s.plans.Production().Len() != prodCount || s.plans.Production().Get(k0) != p0 {
		t.Fatalf("diag plan polluted production cache: pd==p0=%v diagLen=%d prodLen=%d/%d",
			pd == p0, s.plans.Diagnostic().Len(), s.plans.Production().Len(), prodCount)
	}
}

func TestRouteSettersRejectSharedMultiSessionServing(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	gm, err := OpenQwen4(model, core.Options{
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
	s1, err := gm.NewSession(t1, 0, nil, core.SessionOptions{})
	qwen4OK(t, err)
	s2, err := gm.NewSession(t2, 0, nil, core.SessionOptions{})
	qwen4OK(t, err)
	if gm.Active != 2 {
		t.Fatalf("expected 2 active sessions, got %d", gm.Active)
	}

	if err := gm.SetPackedHCDown(false); err == nil || !strings.Contains(err.Error(), "active") {
		t.Fatalf("SetPackedHCDown with 2 active sessions err = %v", err)
	}
	beforeMoE := gm.opts.Tuning.MoE.VerifySelected
	if err := gm.SetMoEVerifySelected(!beforeMoE); err == nil {
		t.Fatal("SetMoEVerifySelected with 2 active sessions succeeded")
	}
	beforeMTP := gm.opts.MTPAdaptiveDepth
	if err := gm.SetMTPAdaptiveDepth(!beforeMTP); err == nil {
		t.Fatal("SetMTPAdaptiveDepth with 2 active sessions succeeded")
	}
	if gm.opts.Tuning.MoE.VerifySelected != beforeMoE || gm.opts.MTPAdaptiveDepth != beforeMTP {
		t.Fatal("rejected route setters mutated model options")
	}
	qwen4OK(t, s2.Close())
	if err := gm.SetMTPAdaptiveDepth(!beforeMTP); err != nil {
		t.Fatalf("SetMTPAdaptiveDepth after closing second session: %v", err)
	}
	qwen4OK(t, gm.SetMTPAdaptiveDepth(beforeMTP))
	qwen4OK(t, s1.Close())
}
