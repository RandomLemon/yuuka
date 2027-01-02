//go:build hip && linux

package core

import (
	"errors"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

type fakeRuntimeModel struct {
	closes int
	err    error
}

func (m *fakeRuntimeModel) Close() error {
	m.closes++
	return m.err
}

type fakeRuntimeSession struct {
	capacity    int
	calls       []string
	resetErr    error
	closeErr    error
	closes      int
	lastTokens  []int32
	lastToken   int32
	lastProfile int32
}

func (s *fakeRuntimeSession) Reset() error {
	s.calls = append(s.calls, "reset")
	return s.resetErr
}

func (s *fakeRuntimeSession) Prefill(tokens []int32, final bool) ([]float32, error) {
	s.calls = append(s.calls, "prefill")
	s.lastTokens = append([]int32(nil), tokens...)
	return []float32{float32(len(tokens))}, nil
}

func (s *fakeRuntimeSession) Decode(token int32) ([]float32, error) {
	s.calls = append(s.calls, "decode")
	s.lastToken = token
	return []float32{float32(token)}, nil
}

func (s *fakeRuntimeSession) PrefillLogits(tokens []int32) ([][]float32, error) {
	s.calls = append(s.calls, "prefill_logits")
	return [][]float32{{float32(len(tokens))}}, nil
}

func (s *fakeRuntimeSession) ForwardTrace(tokens []int32) ([]float32, [][]float32, error) {
	s.calls = append(s.calls, "forward_trace")
	return []float32{1}, [][]float32{{2}}, nil
}

func (s *fakeRuntimeSession) ProfileStep(token int32) ([]hip.OpTime, error) {
	s.calls = append(s.calls, "profile_step")
	s.lastProfile = token
	return []hip.OpTime{{Code: 1}}, nil
}

func (s *fakeRuntimeSession) Capacity() int { return s.capacity }

func (s *fakeRuntimeSession) Close() error {
	s.calls = append(s.calls, "close")
	s.closes++
	return s.closeErr
}

// TestRuntimeBaseDelegationAndCloseContract pins the shared runtime contract:
// open calls delegate in order, Close joins session/table/model teardown once,
// and a closed runtime rejects operations before touching the session.
func TestRuntimeBaseDelegationAndCloseContract(t *testing.T) {
	sessionErr := errors.New("session close")
	modelErr := errors.New("model close")
	session := &fakeRuntimeSession{capacity: 96, closeErr: sessionErr}
	model := &fakeRuntimeModel{err: modelErr}
	base := RuntimeBase[*fakeRuntimeModel, *fakeRuntimeSession]{
		Model: model, Session: session, ClosedMessage: "gpu: test runtime is closed",
	}

	if base.IsClosed() {
		t.Fatal("fresh runtime reports closed")
	}
	if err := base.CheckOpen(); err != nil {
		t.Fatalf("fresh CheckOpen = %v, want nil", err)
	}
	if err := base.Reset(); err != nil {
		t.Fatal(err)
	}
	if got, err := base.Forward([]int32{4, 5, 6}); err != nil || len(got) != 1 || got[0] != 3 {
		t.Fatalf("Forward = %v, %v", got, err)
	}
	if got, err := base.Step(9); err != nil || len(got) != 1 || got[0] != 9 {
		t.Fatalf("Step = %v, %v", got, err)
	}
	if got, err := base.PrefillLogits([]int32{1, 2}); err != nil || len(got) != 1 || got[0][0] != 2 {
		t.Fatalf("PrefillLogits = %v, %v", got, err)
	}
	if logits, layers, err := base.ForwardTrace([]int32{1}); err != nil || len(logits) != 1 || len(layers) != 1 {
		t.Fatalf("ForwardTrace = %v, %v, %v", logits, layers, err)
	}
	if times, err := base.ProfileStep(7); err != nil || len(times) != 1 {
		t.Fatalf("ProfileStep = %v, %v", times, err)
	}
	if got := base.Capacity(); got != 96 {
		t.Fatalf("Capacity = %d, want 96", got)
	}
	wantCalls := []string{"reset", "prefill", "decode", "prefill_logits", "forward_trace", "profile_step"}
	if len(session.calls) != len(wantCalls) {
		t.Fatalf("session calls = %v, want %v", session.calls, wantCalls)
	}
	for i := range wantCalls {
		if session.calls[i] != wantCalls[i] {
			t.Fatalf("session calls = %v, want %v", session.calls, wantCalls)
		}
	}
	if session.lastToken != 9 || session.lastProfile != 7 {
		t.Fatalf("delegated arguments were not preserved: token=%d profile=%d", session.lastToken, session.lastProfile)
	}

	err := base.Close()
	if !errors.Is(err, sessionErr) || !errors.Is(err, modelErr) {
		t.Fatalf("Close = %v, want joined session and model errors", err)
	}
	if !base.IsClosed() {
		t.Fatal("Close did not mark the runtime closed")
	}
	if session.closes != 1 || model.closes != 1 {
		t.Fatalf("Close counts session=%d model=%d, want 1/1", session.closes, model.closes)
	}
	if err := base.Close(); err != nil {
		t.Fatalf("second Close = %v, want nil", err)
	}
	if session.closes != 1 || model.closes != 1 {
		t.Fatalf("idempotent Close repeated teardown: session=%d model=%d", session.closes, model.closes)
	}

	if err := base.Reset(); err == nil || !strings.Contains(err.Error(), "gpu: test runtime is closed") {
		t.Fatalf("Reset after Close = %v, want the closed message", err)
	}
	if _, err := base.Forward([]int32{1}); err == nil || !strings.Contains(err.Error(), "gpu: test runtime is closed") {
		t.Fatalf("Forward after Close = %v, want the closed message", err)
	}
	if _, err := base.Step(1); err == nil || !strings.Contains(err.Error(), "gpu: test runtime is closed") {
		t.Fatalf("Step after Close = %v, want the closed message", err)
	}
	if _, err := base.PrefillLogits([]int32{1}); err == nil || !strings.Contains(err.Error(), "gpu: test runtime is closed") {
		t.Fatalf("PrefillLogits after Close = %v, want the closed message", err)
	}
	if _, _, err := base.ForwardTrace([]int32{1}); err == nil || !strings.Contains(err.Error(), "gpu: test runtime is closed") {
		t.Fatalf("ForwardTrace after Close = %v, want the closed message", err)
	}
	if _, err := base.ProfileStep(1); err == nil || !strings.Contains(err.Error(), "gpu: test runtime is closed") {
		t.Fatalf("ProfileStep after Close = %v, want the closed message", err)
	}
	if len(session.calls) != len(wantCalls)+1 {
		t.Fatalf("closed runtime touched the session: %v", session.calls)
	}
}

// TestRuntimeBaseNilContract pins nil-receiver safety for the generic base.
func TestRuntimeBaseNilContract(t *testing.T) {
	var base *RuntimeBase[*fakeRuntimeModel, *fakeRuntimeSession]
	if !base.IsClosed() {
		t.Fatal("nil RuntimeBase reports open")
	}
	if err := base.CheckOpen(); err == nil {
		t.Fatal("nil RuntimeBase CheckOpen returned nil")
	}
	if err := base.Close(); err != nil {
		t.Fatalf("nil RuntimeBase Close = %v, want nil", err)
	}
}

// TestSessionBaseContract pins the shared session state helpers and the failure
// synchronization hook.
func TestSessionBaseContract(t *testing.T) {
	syncErr := errors.New("sync failed")
	syncCalls := 0
	gate := NewSessionGate("gpu: test session is closed",
		"gpu: test session needs reset", "gpu: test session failed")
	policy := NewGraphPolicy(true, 1, 0, false)
	base := NewSessionBase(128, gate, policy, func() error {
		syncCalls++
		return syncErr
	})
	base.Pos = 17
	base.Steps = 3

	if got := base.PositionLocked(); got != 17 {
		t.Fatalf("PositionLocked = %d, want 17", got)
	}
	if base.GraphActiveLocked() {
		t.Fatal("fresh graph policy reports active")
	}
	active, tried, reason, lastErr := base.GraphDiagnosticsLocked()
	if active || tried || reason != "" || lastErr != nil {
		t.Fatalf("fresh graph diagnostics = %v %v %q %v", active, tried, reason, lastErr)
	}
	base.Graph.Disable("graph disabled for test")
	active, tried, reason, lastErr = base.GraphDiagnosticsLocked()
	if active || !tried || reason != "graph disabled for test" || lastErr != nil {
		t.Fatalf("disabled graph diagnostics = %v %v %q %v", active, tried, reason, lastErr)
	}
	if err := base.SyncFailure(); !errors.Is(err, syncErr) {
		t.Fatalf("SyncFailure = %v, want the injected error", err)
	}
	if syncCalls != 1 {
		t.Fatalf("SyncFailure calls = %d, want 1", syncCalls)
	}

	var zero SessionBase
	if err := zero.SyncFailure(); err != nil {
		t.Fatalf("zero SessionBase SyncFailure = %v, want nil", err)
	}
}

// TestModelBaseContract pins the shared weight lookup, allocation tracking, and
// close contract used by both architectures.
func TestModelBaseContract(t *testing.T) {
	dev := openWorkspaceDevice(t)
	base := ModelBase{
		Device:  dev,
		Alloc:   nil,
		Weights: map[string]Weight{"blk.0.test.weight": {DType: tensor.Q8_0}},
	}
	if _, err := base.Weight("missing.weight"); err == nil || !strings.Contains(err.Error(), "missing device weight") {
		t.Fatalf("Weight missing = %v, want missing-weight error", err)
	}
	w, err := base.Weight("blk.0.test.weight")
	if err != nil || w.DType != tensor.Q8_0 || w.Buf != nil {
		t.Fatalf("Weight present = %+v, %v", w, err)
	}
	if _, err := base.AllocDevice(0); err == nil {
		t.Fatal("AllocDevice(0) returned no error")
	}
	if _, err := base.AllocTransient(0); err == nil {
		t.Fatal("AllocTransient(0) returned no error")
	}
	buf, err := base.AllocDevice(64)
	if err != nil {
		t.Fatal(err)
	}
	if len(base.All) != 1 || base.All[0] != buf {
		t.Fatalf("AllocDevice did not track the allocation: %d entries", len(base.All))
	}
	transient, err := base.AllocTransient(64)
	if err != nil {
		t.Fatal(err)
	}
	if len(base.All) != 1 {
		t.Fatalf("AllocTransient changed the model lifetime list: %d entries", len(base.All))
	}
	if err := transient.Close(); err != nil {
		t.Fatal(err)
	}
	if err := base.CloseBuffers(); err != nil {
		t.Fatal(err)
	}
	if len(base.All) != 0 {
		t.Fatalf("CloseBuffers left %d tracked entries", len(base.All))
	}
	assertClosed(t, dev, buf, "model base allocation")
}
