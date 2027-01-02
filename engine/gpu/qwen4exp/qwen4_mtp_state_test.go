//go:build hip && linux

package qwen4exp

import (
	"context"
	"github.com/yuuka-ai/yuuka/backend/hip"
	qwen4ref "github.com/yuuka-ai/yuuka/model/qwen4exp/ref"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4MTPCycleStateMatchesCPU verifies that after a verification cycle
// the device draft state equals a fresh MTP prompt replay over the emitted
// continuation: the next draft tokens must match the CPU oracle for
// prompt+emitted. This pins the pending hidden row and draft position update
// that the greedy verifier alone cannot observe.
func TestQwen4MTPCycleStateMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	prompt := []int32{5, 9, 3, 7, 11}
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	var emitted []int32
	_, _, _, _, err = rt.Session.MTPDecodeEmit(context.Background(), prompt, 1, 3,
		func(tok int32) (bool, error) {
			emitted = append(emitted, tok)
			return false, nil
		})
	qwen4OK(t, err)
	if len(emitted) != 1 {
		t.Fatalf("emitted %d tokens, want 1", len(emitted))
	}

	all := append(append([]int32(nil), prompt...), emitted...)
	cpuState, err := qwen4ref.NewStateWithFormat(model.Config, 64, memory.KVF32)
	qwen4OK(t, err)
	hNextn := make([][]float32, len(all))
	trace := qwen4ref.Trace{Layer: func(pos, layer int, residual []float32) {
		if layer == len(model.Layers)-1 && pos >= 0 && pos < len(hNextn) {
			hNextn[pos] = append([]float32(nil), residual...)
		}
	}}
	_, err = qwen4ref.ForwardTrace(model, all[:len(all)-1], cpuState, trace)
	qwen4OK(t, err)
	zeros := make([]float32, model.Config.HCCount*model.Config.HiddenSize)
	for k := 0; k < len(all)-1; k++ {
		prev := zeros
		if k > 0 {
			prev = hNextn[k-1]
		}
		if _, _, err := qwen4ref.MTPForward(model, cpuState, all[k], prev, false); err != nil {
			t.Fatalf("cpu MTP replay %d: %v", k, err)
		}
	}
	token := all[len(all)-1]
	h := append([]float32(nil), hNextn[len(all)-2]...)
	want := make([]int32, 0, 2)
	for range 2 {
		logits, nextn, err := qwen4ref.MTPForward(model, cpuState, token, h, true)
		qwen4OK(t, err)
		tok := int32(qwen4Argmax(logits))
		want = append(want, tok)
		token = tok
		h = append(h[:0], nextn...)
	}
	got, err := rt.Session.MTPDraft(2)
	qwen4OK(t, err)
	if len(got) != len(want) {
		t.Fatalf("draft len %d vs %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("draft %d: gpu %d, cpu %d (emitted %v)", i, got[i], want[i], emitted)
		}
	}
}

// TestQwen4MTPByteAccountingMatchesSession pins the single-source MTP session
// byte accounting: the model admission budget (MTPSessionBytes) must equal the
// checkpoint, draft-tail, and scratch buffers a real session allocates.
func TestQwen4MTPByteAccountingMatchesSession(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	want := rt.Model.MTPSessionBytes()
	if want == 0 {
		t.Fatal("fixture reports zero MTP session bytes")
	}
	tokens := []int32{5, 9, 3, 7, 11}
	logits, err := rt.Session.PrefillMTPStep(tokens, true)
	qwen4OK(t, err)
	anchor := qwen4Argmax(logits)
	if _, _, _, _, err := rt.Session.MTPDecodeCycle(context.Background(), anchor, 2); err != nil {
		t.Fatal(err)
	}
	s := rt.Session
	bufs := []*hip.Buffer{
		s.mtpCkpt, s.mtpDraftTail,
		s.mtpSrc, s.mtpPrevDev, s.mtpPendingDev, s.mtpTargetDev,
		s.mtpArgmax, s.mtpTokenIn, s.mtpDraftTokens, s.verifyArgmax,
	}
	var got uint64
	for i, buf := range bufs {
		if buf == nil {
			t.Fatalf("MTP buffer %d was not allocated", i)
		}
		got += buf.Bytes()
	}
	if got != want {
		t.Fatalf("session MTP buffers = %d bytes, MTPSessionBytes = %d bytes", got, want)
	}
}

// TestQwen4MTPPrefixSnapshotReadiness pins the prompt-boundary MTP snapshot:
// a session without a completed MTP prompt has no MTP snapshot, a plain YQ4S
// snapshot is not MTP-ready, and SnapshotMTP wraps the target state with the
// draft fields that resume an MTP request.
func TestQwen4MTPPrefixSnapshotReadiness(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	rt, err := NewQwen4RuntimeWithKVType(model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	if _, err := rt.Session.SnapshotMTP(); err == nil {
		t.Fatal("SnapshotMTP succeeded before an MTP prompt")
	}
	prompt := []int32{5, 9, 3, 7, 11}
	if _, err := rt.Session.PrefillMTPStep(prompt, true); err != nil {
		t.Fatal(err)
	}
	plain, err := rt.Session.Snapshot()
	qwen4OK(t, err)
	if MTPPrefixSnapshotReady(plain) {
		t.Fatal("plain YQ4S snapshot reported as MTP-ready")
	}
	mtp, err := rt.Session.SnapshotMTP()
	qwen4OK(t, err)
	if !MTPPrefixSnapshotReady(mtp) {
		t.Fatal("MTP prompt snapshot is not MTP-ready")
	}
	bad := append([]byte(nil), mtp...)
	bad[0] ^= 0xff
	if MTPPrefixSnapshotReady(bad) {
		t.Fatal("corrupted MTP snapshot reported as MTP-ready")
	}
	if err := rt.Session.RestoreAt([]byte("YQ4M"), 1); err == nil {
		t.Fatal("truncated MTP snapshot restored")
	}
}
