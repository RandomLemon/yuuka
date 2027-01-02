//go:build hip && linux

package qwen4exp

import (
	"context"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	qwen4ref "github.com/yuuka-ai/yuuka/model/qwen4exp/ref"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// TestQwen4FusedMTPHeadMatchesCPU checks the device MTP draft step against the
// CPU oracle on the same inputs. The target hidden state is taken from the CPU
// target so the comparison isolates the draft block and its head.
func TestQwen4FusedMTPHeadMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	cpuState, err := qwen4ref.NewStateWithFormat(model.Config, 64, memory.KVF32)
	qwen4OK(t, err)
	tokens := []int32{5, 9, 3, 7, 11}
	hNextn := make([][]float32, len(tokens))
	trace := qwen4ref.Trace{Layer: func(pos, layer int, residual []float32) {
		if layer == len(model.Layers)-1 {
			hNextn[pos] = append([]float32(nil), residual...)
		}
	}}
	_, err = qwen4ref.ForwardTrace(model, tokens[:len(tokens)-1], cpuState, trace)
	qwen4OK(t, err)

	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()

	zeros := make([]float32, model.Config.HCCount*model.Config.HiddenSize)
	for k := 0; k < len(tokens)-1; k++ {
		prev := zeros
		if k > 0 {
			prev = hNextn[k-1]
		}
		if _, _, err := qwen4ref.MTPForward(model, cpuState, tokens[k], prev, false); err != nil {
			t.Fatalf("cpu MTP replay %d: %v", k, err)
		}
		if _, _, err := rt.Session.MTPStep(tokens[k], k, prev, false); err != nil {
			t.Fatalf("gpu MTP replay %d: %v", k, err)
		}
	}
	cpuLogits, cpuNextn, err := qwen4ref.MTPForward(model, cpuState, tokens[len(tokens)-1], hNextn[len(tokens)-2], true)
	qwen4OK(t, err)
	gpuLogits, gpuNextn, err := rt.Session.MTPStep(tokens[len(tokens)-1], len(tokens)-1, hNextn[len(tokens)-2], true)
	qwen4OK(t, err)
	var magnitude float32
	for _, value := range cpuNextn {
		magnitude = max(magnitude, float32(math.Abs(float64(value))))
	}
	if magnitude == 0 {
		t.Fatal("CPU MTP hidden state is degenerate")
	}
	qwen4Compare(t, gpuNextn, cpuNextn, 1e-2)
	qwen4Compare(t, gpuLogits, cpuLogits, 1e-2)
}

// TestQwen4MTPTargetNextn checks that the target decode plan captures the same
// trunk residual the CPU oracle uses as the MTP input.
func TestQwen4MTPTargetNextn(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	tokens := []int32{5, 9, 3, 7}
	_, layers, err := rt.Session.ForwardTrace(tokens)
	qwen4OK(t, err)
	h, err := rt.Session.HNextn()
	qwen4OK(t, err)
	qwen4Bitwise(t, h, layers[len(layers)-1])
}

// TestQwen4MTPDraftMatchesCPU builds the prompt draft KV on the device and
// compares the proposed draft tokens to the CPU oracle.
func TestQwen4MTPDraftMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11}
	const maxDraft = 3

	// CPU oracle: prefill all but the last prompt token, replay the draft KV,
	// then draft autoregressively.
	cpuState, err := qwen4ref.NewStateWithFormat(model.Config, 64, memory.KVF32)
	qwen4OK(t, err)
	hNextn := make([][]float32, len(tokens))
	trace := qwen4ref.Trace{Layer: func(pos, layer int, residual []float32) {
		if layer == len(model.Layers)-1 {
			hNextn[pos] = append([]float32(nil), residual...)
		}
	}}
	_, err = qwen4ref.ForwardTrace(model, tokens[:len(tokens)-1], cpuState, trace)
	qwen4OK(t, err)
	zeros := make([]float32, model.Config.HCCount*model.Config.HiddenSize)
	for k := 0; k < len(tokens)-1; k++ {
		prev := zeros
		if k > 0 {
			prev = hNextn[k-1]
		}
		if _, _, err := qwen4ref.MTPForward(model, cpuState, tokens[k], prev, false); err != nil {
			t.Fatalf("cpu MTP replay %d: %v", k, err)
		}
	}
	want := make([]int32, 0, maxDraft)
	token := tokens[len(tokens)-1]
	h := append([]float32(nil), hNextn[len(tokens)-2]...)
	for range maxDraft {
		logits, nextn, err := qwen4ref.MTPForward(model, cpuState, token, h, true)
		qwen4OK(t, err)
		tok := int32(qwen4Argmax(logits))
		want = append(want, tok)
		token = tok
		h = append(h[:0], nextn...)
	}

	// GPU path.
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	if _, err := rt.Session.PrefillMTP(tokens, maxDraft); err != nil {
		t.Fatal(err)
	}
	got, err := rt.Session.MTPDraft(maxDraft)
	qwen4OK(t, err)
	if len(got) != len(want) {
		t.Fatalf("draft lengths %d and %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("draft %d: got %d, want %d", i, got[i], want[i])
		}
	}
}

func TestQwen4MTPPrefillChunksMatchCPU(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	const maxDraft = 3
	cases := []struct {
		name   string
		tokens []int32
		chunk  int
	}{
		{"tail-one-even", []int32{5, 9, 3, 7, 11, 13}, 2},
		{"tail-one-odd", []int32{5, 9, 3, 7, 11}, 2},
		{"two-row-chunks", []int32{5, 9, 3, 7, 11, 13, 17}, 2},
		{"three-row-chunks", []int32{5, 9, 3, 7, 11, 13, 17}, 3},
		{"four-row-chunks", []int32{5, 9, 3, 7, 11, 13, 17, 19, 23}, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cpuState, err := qwen4ref.NewStateWithFormat(model.Config, 64, memory.KVF32)
			qwen4OK(t, err)
			hNextn := make([][]float32, len(tc.tokens))
			trace := qwen4ref.Trace{Layer: func(pos, layer int, residual []float32) {
				if layer == len(model.Layers)-1 {
					hNextn[pos] = append([]float32(nil), residual...)
				}
			}}
			_, err = qwen4ref.ForwardTrace(model, tc.tokens[:len(tc.tokens)-1], cpuState, trace)
			qwen4OK(t, err)
			zeros := make([]float32, model.Config.HCCount*model.Config.HiddenSize)
			for k := 0; k < len(tc.tokens)-1; k++ {
				prev := zeros
				if k > 0 {
					prev = hNextn[k-1]
				}
				if _, _, err := qwen4ref.MTPForward(model, cpuState, tc.tokens[k], prev, false); err != nil {
					t.Fatalf("cpu MTP replay %d: %v", k, err)
				}
			}
			want := make([]int32, 0, maxDraft)
			token := tc.tokens[len(tc.tokens)-1]
			h := append([]float32(nil), hNextn[len(tc.tokens)-2]...)
			for range maxDraft {
				logits, nextn, err := qwen4ref.MTPForward(model, cpuState, token, h, true)
				qwen4OK(t, err)
				tok := int32(qwen4Argmax(logits))
				want = append(want, tok)
				token = tok
				h = append(h[:0], nextn...)
			}

			rt, err := NewQwen4RuntimeWithOptions(model, 64,
				core.Options{PrefillChunk: tc.chunk, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
			qwen4OK(t, err)
			defer func() { qwen4OK(t, rt.Close()) }()
			if _, err := rt.Session.PrefillMTP(tc.tokens, maxDraft); err != nil {
				t.Fatal(err)
			}
			got, err := rt.Session.MTPDraft(maxDraft)
			qwen4OK(t, err)
			if len(got) != len(want) {
				t.Fatalf("draft lengths %d and %d", len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("draft %d: got %d, want %d", i, got[i], want[i])
				}
			}
		})
	}
}

// TestQwen4MTPPrefillLogitsMatchPlain checks that the MTP prompt prefill
// produces the same last-token logits as plain prefill on the same prompt,
// including chunked prompts whose final chunk takes the split last-layer path.
func TestQwen4MTPPrefillLogitsMatchPlain(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11, 13, 17}
	for _, chunk := range []int{2, 3, 7} {
		rt, err := NewQwen4RuntimeWithOptions(model, 64,
			core.Options{PrefillChunk: chunk, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
		qwen4OK(t, err)
		qwen4OK(t, rt.Session.Reset())
		plain, err := rt.Session.Prefill(tokens, true)
		qwen4OK(t, err)
		want := append([]float32(nil), plain...)
		qwen4OK(t, rt.Session.Reset())
		got, err := rt.Session.PrefillMTP(tokens, 3)
		qwen4OK(t, err)
		qwen4Compare(t, got, want, 1e-5)
		qwen4OK(t, rt.Close())
	}
}

// TestQwen4MTPDraftChainMatchesSync checks that the device token chain proposes
// the same tokens as the synchronous host-token draft path on the tiny fixture.
func TestQwen4MTPDraftChainMatchesSync(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11}
	for _, maxDraft := range []int{1, 2, 3} {
		chain, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
		qwen4OK(t, err)
		if _, err := chain.Session.PrefillMTP(tokens, maxDraft); err != nil {
			t.Fatal(err)
		}
		qwen4OK(t, chain.Model.Device.UploadFloats(chain.Session.mtpPendingDev, chain.Session.mtpPending))
		chain.Session.model.StepMu.Lock()
		got, _, err := chain.Session.mtpDraftChainLocked(maxDraft)
		chain.Session.model.StepMu.Unlock()
		qwen4OK(t, err)
		qwen4OK(t, chain.Close())

		sync, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
		qwen4OK(t, err)
		if _, err := sync.Session.PrefillMTP(tokens, maxDraft); err != nil {
			t.Fatal(err)
		}
		want, err := sync.Session.MTPDraft(maxDraft)
		qwen4OK(t, err)
		qwen4OK(t, sync.Close())
		if len(got) != len(want) {
			t.Fatalf("maxDraft %d: draft lengths %d and %d", maxDraft, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("maxDraft %d draft %d: chain %d, sync %d", maxDraft, i, got[i], want[i])
			}
		}
	}
}

// TestQwen4MTPDraftGraphFallback checks that a graph parameter upload failure
// retires the draft graph and continues through the plain draft plans with the
// same greedy continuation.
func TestQwen4MTPDraftGraphFallback(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11, 13, 17}
	direct, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, direct.Close()) }()
	want, _, _, err := direct.Session.MTPDecode(tokens, 8, 3)
	qwen4OK(t, err)
	graph, err := NewQwen4RuntimeWithOptions(model, 64,
		core.Options{PrefillChunk: 3, KVType: tensor.F32, KVTypeSet: true, EnableGraph: true, GraphMinSteps: 1},
		Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, graph.Close()) }()
	got, _, _, err := graph.Session.MTPDecode(tokens, 8, 3)
	qwen4OK(t, err)
	if !reflect.DeepEqual(got, want) || graph.Session.mtpGraph == nil {
		t.Fatalf("first graph decode tokens %v (graph active %v), want %v", got, graph.Session.mtpGraph != nil, want)
	}
	qwen4OK(t, graph.Session.Dyn.Close())
	got, _, _, err = graph.Session.MTPDecode(tokens, 8, 3)
	qwen4OK(t, err)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("fallback tokens %v, want %v", got, want)
	}
	if graph.Session.mtpGraph != nil {
		t.Fatal("draft graph was not retired after parameter upload failure")
	}
}

// TestQwen4MTPIncrementalCycleMatchesDecode checks the serving-facing
// incremental prefill and one-cycle decode APIs against the full MTP loop on
// the tiny fixture, including chunked prompt input.
func TestQwen4MTPIncrementalCycleMatchesDecode(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11, 13, 17}
	const n, maxDraft = 9, 3
	direct, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, direct.Close()) }()
	want, draftedWant, acceptedWant, err := direct.Session.MTPDecode(tokens, n, maxDraft)
	qwen4OK(t, err)

	cycle, err := NewQwen4RuntimeWithOptions(model, 64,
		core.Options{PrefillChunk: 3, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, cycle.Close()) }()
	var logits []float32
	for start := 0; start < len(tokens); {
		size := min(2, len(tokens)-start)
		final := start+size == len(tokens)
		out, err := cycle.Session.PrefillMTPStep(tokens[start:start+size], final)
		qwen4OK(t, err)
		if final {
			logits = out
		}
		start += size
	}
	anchor := int32(qwen4Argmax(logits))
	got := make([]int32, 0, n)
	drafted, accepted := 0, 0
	for len(got) < n {
		limit := min(maxDraft, n-len(got))
		emit, d, a, nextAnchor, err := cycle.Session.MTPDecodeCycle(context.Background(), anchor, limit)
		qwen4OK(t, err)
		if len(emit) == 0 {
			t.Fatal("MTP cycle emitted no tokens")
		}
		drafted += d
		accepted += a
		for _, tok := range emit {
			if len(got) == n {
				break
			}
			got = append(got, tok)
		}
		anchor = nextAnchor
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("incremental cycle tokens %v, want %v", got, want)
	}
	if drafted != draftedWant || accepted != acceptedWant {
		t.Fatalf("incremental cycle drafted/accepted %d/%d, want %d/%d",
			drafted, accepted, draftedWant, acceptedWant)
	}
}

// TestQwen4MTPCycleAnchorValidation pins the session expected-anchor contract:
// a fresh MTP prompt records the greedy anchor, MTPDecodeCycle rejects a
// mismatched anchor with an explicit error without changing state, each
// committed cycle advances the expected anchor, reset clears it, and a
// restored MTP prefix snapshot skips validation for its first cycle because the
// snapshot format carries no anchor.
func TestQwen4MTPCycleAnchorValidation(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11, 13, 17}
	vocab := int32(model.Config.VocabSize)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	logits, err := rt.Session.PrefillMTPStep(tokens, true)
	qwen4OK(t, err)
	anchor := qwen4Argmax(logits)
	if !rt.Session.mtpHasExpectedAnchor || rt.Session.mtpExpectedAnchor != anchor {
		t.Fatalf("expected anchor = %d/%v, want %d/true",
			rt.Session.mtpExpectedAnchor, rt.Session.mtpHasExpectedAnchor, anchor)
	}
	snapshot, err := rt.Session.SnapshotMTP()
	qwen4OK(t, err)
	wrong := (anchor + 1) % vocab
	_, _, _, _, err = rt.Session.MTPDecodeCycle(context.Background(), wrong, 2)
	if err == nil || !strings.Contains(err.Error(), "anchor") {
		t.Fatalf("wrong anchor error = %v, want explicit anchor mismatch", err)
	}
	if rt.Session.mtpExpectedAnchor != anchor || !rt.Session.mtpHasExpectedAnchor {
		t.Fatal("rejected anchor mutated the session expected anchor")
	}
	emit, _, _, nextAnchor, err := rt.Session.MTPDecodeCycle(context.Background(), anchor, 2)
	qwen4OK(t, err)
	if len(emit) == 0 || rt.Session.mtpExpectedAnchor != nextAnchor || !rt.Session.mtpHasExpectedAnchor {
		t.Fatalf("cycle emit=%v expected=%d/%v next=%d",
			emit, rt.Session.mtpExpectedAnchor, rt.Session.mtpHasExpectedAnchor, nextAnchor)
	}
	if mismatch := (nextAnchor + 1) % vocab; mismatch != nextAnchor {
		if _, _, _, _, err := rt.Session.MTPDecodeCycle(context.Background(), mismatch, 2); err == nil ||
			!strings.Contains(err.Error(), "anchor") {
			t.Fatalf("stale anchor error = %v, want explicit anchor mismatch", err)
		}
	}

	// A restored MTP prefix snapshot has no stored anchor, so the first cycle
	// skips validation and records the next anchor from its own commit.
	qwen4OK(t, rt.Session.Reset())
	if rt.Session.mtpHasExpectedAnchor {
		t.Fatal("Reset did not clear the expected anchor")
	}
	qwen4OK(t, rt.Session.RestoreAt(snapshot, len(tokens)))
	if rt.Session.mtpHasExpectedAnchor || !rt.Session.mtpReady {
		t.Fatalf("restore expected anchor=%v ready=%v, want false/true",
			rt.Session.mtpHasExpectedAnchor, rt.Session.mtpReady)
	}
	_, _, _, restoredNext, err := rt.Session.MTPDecodeCycle(context.Background(), anchor, 1)
	qwen4OK(t, err)
	if !rt.Session.mtpHasExpectedAnchor || rt.Session.mtpExpectedAnchor != restoredNext {
		t.Fatalf("restored cycle expected=%d/%v, want %d/true",
			rt.Session.mtpExpectedAnchor, rt.Session.mtpHasExpectedAnchor, restoredNext)
	}
}

// TestQwen4MTPIncrementalCycleAdaptiveDepth checks the session-owned adaptive
// depth controller on the serving cycle path: the caller limit is a ceiling,
// the controller chooses and observes the depth internally, reset and restore
// clear it, and the emitted tokens match the plain MTP continuation.
func TestQwen4MTPIncrementalCycleAdaptiveDepth(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11, 13, 17}
	const n = 7
	direct, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, direct.Close()) }()
	want, _, _, err := direct.Session.MTPDecode(tokens, n, 4)
	qwen4OK(t, err)

	rt, err := NewQwen4RuntimeWithOptions(model, 64,
		core.Options{PrefillChunk: 3, KVType: tensor.F32, KVTypeSet: true},
		Qwen4ExpOptions{MTPAdaptiveDepth: true})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	logits, err := rt.Session.PrefillMTPStep(tokens[:6], false)
	qwen4OK(t, err)
	if logits != nil {
		t.Fatal("non-final MTP prefill returned logits")
	}
	logits, err = rt.Session.PrefillMTPStep(tokens[6:], true)
	qwen4OK(t, err)
	anchor := qwen4Argmax(logits)
	got := make([]int32, 0, n)
	firstDrafted := 0
	for len(got) < n {
		limit := min(4, n-len(got))
		emit, drafted, _, nextAnchor, err := rt.Session.MTPDecodeCycle(context.Background(), anchor, limit)
		qwen4OK(t, err)
		if len(emit) == 0 || drafted > limit {
			t.Fatalf("adaptive cycle emit=%d drafted=%d limit=%d", len(emit), drafted, limit)
		}
		if firstDrafted == 0 {
			firstDrafted = drafted
			if !rt.Session.mtpDepthReady || rt.Session.mtpDepth.max != 4 ||
				rt.Session.mtpDepth.depth != 4 || rt.Session.mtpDepth.rates[4].cycles != 1 {
				t.Fatalf("controller after first cycle: ready=%v max=%d depth=%d cycles=%d",
					rt.Session.mtpDepthReady, rt.Session.mtpDepth.max,
					rt.Session.mtpDepth.depth, rt.Session.mtpDepth.rates[4].cycles)
			}
			if drafted != 4 {
				t.Fatalf("first adaptive cycle drafted %d, want 4", drafted)
			}
		}
		for _, tok := range emit {
			if len(got) < n {
				got = append(got, tok)
			}
		}
		anchor = nextAnchor
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("adaptive cycle tokens %v, want %v", got, want)
	}

	// A smaller ceiling bounds the controller maximum and never exceeds it.
	small, err := NewQwen4RuntimeWithOptions(model, 64,
		core.Options{PrefillChunk: 3, KVType: tensor.F32, KVTypeSet: true},
		Qwen4ExpOptions{MTPAdaptiveDepth: true})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, small.Close()) }()
	smallLogits, err := small.Session.PrefillMTPStep(tokens, true)
	qwen4OK(t, err)
	smallAnchor := qwen4Argmax(smallLogits)
	snapshot, err := small.Session.SnapshotMTP()
	qwen4OK(t, err)
	for range 2 {
		emit, drafted, _, next, err := small.Session.MTPDecodeCycle(context.Background(), smallAnchor, 2)
		qwen4OK(t, err)
		if len(emit) == 0 || drafted > 2 {
			t.Fatalf("ceiling cycle emit=%d drafted=%d, want <= 2", len(emit), drafted)
		}
		if small.Session.mtpDepth.max != 2 || small.Session.mtpDepth.depth != 2 {
			t.Fatalf("ceiling controller max=%d depth=%d, want 2/2",
				small.Session.mtpDepth.max, small.Session.mtpDepth.depth)
		}
		smallAnchor = next
	}

	// Reset and restore both clear the controller for the next prompt.
	qwen4OK(t, rt.Session.Reset())
	if rt.Session.mtpDepthReady {
		t.Fatal("Reset kept the adaptive depth controller")
	}
	qwen4OK(t, small.Session.Reset())
	if small.Session.mtpDepthReady {
		t.Fatal("Reset kept the adaptive depth controller")
	}
	qwen4OK(t, small.Session.RestoreAt(snapshot, len(tokens)))
	if small.Session.mtpDepthReady {
		t.Fatal("Restore kept the adaptive depth controller")
	}
}

// TestQwen4MTPDraftGraphMatchesDirect checks that the captured draft-step
// graph advances through the device token and position slots and emits the
// same greedy continuation as the plain draft plans on the tiny fixture.
func TestQwen4MTPDraftGraphMatchesDirect(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11, 13, 17}
	direct, err := NewQwen4RuntimeWithOptions(model, 64,
		core.Options{PrefillChunk: 3, KVType: tensor.F32, KVTypeSet: true}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, direct.Close()) }()
	graph, err := NewQwen4RuntimeWithOptions(model, 64,
		core.Options{PrefillChunk: 3, KVType: tensor.F32, KVTypeSet: true, EnableGraph: true, GraphMinSteps: 1},
		Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, graph.Close()) }()
	for _, maxDraft := range []int{1, 2, 3, 4} {
		want, _, _, err := direct.Session.MTPDecode(tokens, 8, maxDraft)
		qwen4OK(t, err)
		got, _, _, err := graph.Session.MTPDecode(tokens, 8, maxDraft)
		qwen4OK(t, err)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("maxDraft %d: graph tokens %v, want %v", maxDraft, got, want)
		}
		if graph.Session.mtpGraph == nil {
			t.Fatalf("maxDraft %d: draft graph did not capture", maxDraft)
		}
	}
}

// TestQwen4MTPEngineMatchesGreedy runs the qwen4exp MTP path through the
// engine Generate surface: the runtime's MTP block supplies drafts, the engine
// streams the emitted tokens, and DisableMTP falls back to the generic
// prompt-lookup verifier.
func TestQwen4MTPEngineMatchesGreedy(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4FusedMTPFixture(t)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	if !rt.HasMTP() {
		t.Fatal("fused MTP fixture reports no draft block")
	}
	runner, err := engine.NewWithRuntime(rt, tok, nil)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, runner.Close()) }()
	prompt := []int32{5, 9, 3, 7, 11}
	baseline, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
		MaxTokens: 6,
		IgnoreEOS: true,
	})
	qwen4OK(t, err)
	mtp, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
		MaxTokens:   6,
		IgnoreEOS:   true,
		Speculative: &engine.SpeculativeOptions{MaxDraft: 3},
	})
	qwen4OK(t, err)
	if !reflect.DeepEqual(mtp.Tokens, baseline.Tokens) {
		t.Fatalf("MTP tokens %v, want %v", mtp.Tokens, baseline.Tokens)
	}
	if mtp.OutputTokens != 6 || mtp.FinishReason != "length" {
		t.Fatalf("MTP output=%d finish=%q, want 6/length", mtp.OutputTokens, mtp.FinishReason)
	}
	if mtp.DraftTokens == 0 || mtp.PrefillTime <= 0 {
		t.Fatalf("MTP reported draft=%d prefill=%v", mtp.DraftTokens, mtp.PrefillTime)
	}
	fallback, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
		MaxTokens: 6,
		IgnoreEOS: true,
		Speculative: &engine.SpeculativeOptions{
			MaxDraft:   2,
			MinMatch:   2,
			DisableMTP: true,
		},
	})
	qwen4OK(t, err)
	if !reflect.DeepEqual(fallback.Tokens, baseline.Tokens) {
		t.Fatalf("lookup fallback tokens %v, want %v", fallback.Tokens, baseline.Tokens)
	}
	stopAt := -1
	for i, token := range baseline.Tokens {
		seen := false
		for _, earlier := range baseline.Tokens[:i] {
			if earlier == token {
				seen = true
				break
			}
		}
		if !seen {
			stopAt = i
			break
		}
	}
	if stopAt < 0 {
		t.Fatal("baseline continuation has no distinct token to stop on")
	}
	stopped, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
		MaxTokens:   6,
		IgnoreEOS:   true,
		StopTokens:  []int32{baseline.Tokens[stopAt]},
		Speculative: &engine.SpeculativeOptions{MaxDraft: 3},
	})
	qwen4OK(t, err)
	if !reflect.DeepEqual(stopped.Tokens, baseline.Tokens[:stopAt]) || stopped.FinishReason != "stop" {
		t.Fatalf("MTP stop tokens=%v finish=%q, want %v/stop",
			stopped.Tokens, stopped.FinishReason, baseline.Tokens[:stopAt])
	}
}

// TestQwen4MTPDecodeMatchesGreedy runs the full MTP loop for several draft
// depths. Every depth must emit the same tokens as plain greedy: the verifier
// decides acceptance, so a draft error can only cost speed.
func TestQwen4MTPDecodeMatchesGreedy(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	tokens := []int32{5, 9, 3, 7, 11}
	const n = 6

	ref, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, ref.Close()) }()
	logits, err := ref.Session.Prefill(tokens, true)
	qwen4OK(t, err)
	want := make([]int32, 0, n)
	for range n {
		tok := int32(qwen4Argmax(logits))
		want = append(want, tok)
		logits, err = ref.Session.Decode(tok)
		qwen4OK(t, err)
	}

	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	for _, maxDraft := range []int{1, 2, 3, 6} {
		got, drafted, accepted, err := rt.Session.MTPDecode(tokens, n, maxDraft)
		qwen4OK(t, err)
		if len(got) != n {
			t.Fatalf("maxDraft %d: MTP emitted %d tokens, want %d", maxDraft, len(got), n)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("maxDraft %d token %d: MTP emitted %d, greedy %d",
					maxDraft, i, got[i], want[i])
			}
		}
		t.Logf("maxDraft %d: drafted=%d accepted=%d", maxDraft, drafted, accepted)
	}
}
