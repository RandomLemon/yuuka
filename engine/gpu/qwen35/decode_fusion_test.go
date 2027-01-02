//go:build hip && linux

package qwen35

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"

	"github.com/yuuka-ai/yuuka/tests/tolerances"
)

// TestGPUDecodeFusionsMatchUnfused builds the decode plan twice: with the two
// matvec fusions (the residual epilogue on the projection that ends a sub-layer and the
// gate/up pair that forms both dots and their SwiGLU product in one launch), and
// with core.Options{NoResidualFusion, NoPairFusion} which keeps the separate ADD and
// SILU_MUL. Both forms perform the same arithmetic in the same order, so the
// logits must agree to rounding; the projection pair reassociates nothing,
// because each dot is still a single wave reduction over the same K order.
func TestGPUDecodeFusionsMatchUnfused(t *testing.T) {
	_, _, model, prompt := goldenPrompt(t)
	qwen35RequireHIP(t)
	fused, err := newRuntime(model, 64, core.Options{}, Qwen35Options{})
	qwen35OK(t, err)
	defer fused.Close()
	plain, err := newRuntime(model, 64, core.Options{NoPairFusion: true}, Qwen35Options{NoResidualFusion: true})
	if err != nil {
		t.Fatal(err)
	}
	defer plain.Close()

	// The two plans must actually differ: the fused one has no ADD or SILU_MUL
	// and adds GEMV_RESIDUAL and GEMV_PAIR instead.
	count := func(ops []opinfo.OpInfo) map[uint32]int {
		counts := make(map[uint32]int)
		for _, op := range ops {
			counts[op.Code]++
		}
		return counts
	}
	fusedCounts, plainCounts := count(fused.Session.plan.Ops()), count(plain.Session.plan.Ops())
	t.Logf("fused plan: %d residual, %d pair, %d add, %d silu_mul, %d operations",
		fusedCounts[opinfo.OpGemvResidual], fusedCounts[opinfo.OpGemvPair], fusedCounts[opinfo.OpAdd],
		fusedCounts[opinfo.OpSiluMul], len(fused.Session.plan.Ops()))
	t.Logf("unfused plan: %d residual, %d pair, %d add, %d silu_mul, %d operations",
		plainCounts[opinfo.OpGemvResidual], plainCounts[opinfo.OpGemvPair], plainCounts[opinfo.OpAdd],
		plainCounts[opinfo.OpSiluMul], len(plain.Session.plan.Ops()))
	if fusedCounts[opinfo.OpGemvResidual] == 0 || fusedCounts[opinfo.OpGemvPair] == 0 {
		t.Fatalf("the default plan runs %d residual and %d pair operations, want both",
			fusedCounts[opinfo.OpGemvResidual], fusedCounts[opinfo.OpGemvPair])
	}
	if plainCounts[opinfo.OpGemvResidual] != 0 || plainCounts[opinfo.OpGemvPair] != 0 {
		t.Fatalf("the unfused plan still runs %d residual and %d pair operations",
			plainCounts[opinfo.OpGemvResidual], plainCounts[opinfo.OpGemvPair])
	}
	if payload := plainCounts[opinfo.OpAdd] + plainCounts[opinfo.OpSiluMul]; payload == 0 {
		t.Fatal("the unfused plan runs no ADD or SILU_MUL to compare against")
	}

	fusedLogits, err := fused.Forward(prompt)
	if err != nil {
		t.Fatal(err)
	}
	plainLogits, err := plain.Forward(prompt)
	if err != nil {
		t.Fatal(err)
	}
	const steps = 8
	tokens := make([]int32, 0, steps)
	worst := 0.0
	for range steps {
		fusedToken, plainToken := gputest.Argmax(fusedLogits), gputest.Argmax(plainLogits)
		if fusedToken != plainToken {
			t.Fatalf("step %d: fused picks %d, unfused picks %d", len(tokens), fusedToken,
				plainToken)
		}
		tokens = append(tokens, fusedToken)
		if fusedLogits, err = fused.Step(fusedToken); err != nil {
			t.Fatal(err)
		}
		if plainLogits, err = plain.Step(plainToken); err != nil {
			t.Fatal(err)
		}
		if diff, _ := logitDiff(fusedLogits, plainLogits); diff > worst {
			worst = diff
		}
	}
	// The fusions move work, not arithmetic, so the bound is the float
	// reassociation of the SwiGLU product (out = silu(g)*u in one instruction
	// stream against a separate pass over the same values).
	const tolerance = tolerances.Qwen35TinyLogitMaxAbs
	if worst > tolerance {
		t.Fatalf("the fused and unfused plans differ by %.8g over eight greedy steps,"+
			" tolerance %.0e", worst, tolerance)
	}
	t.Logf("tokens %v, max abs logit diff over %d steps %.8g (tolerance %.0e)", tokens,
		steps, worst, tolerance)
}
