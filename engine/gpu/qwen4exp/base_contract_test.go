//go:build hip && linux

package qwen4exp

import (
	"errors"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
)

// TestSharedBaseContract verifies qwen4exp's embedded session and runtime use
// the shared base contract: position, capacity, graph diagnostics, failure
// synchronization, and closed-runtime rejection.
func TestSharedBaseContract(t *testing.T) {
	syncErr := errors.New("qwen4exp sync failed")
	syncCalls := 0
	m := &Qwen4Model{ModelBase: core.ModelBase{Weights: map[string]weight{"w": {}}}}
	gate := core.NewSessionGate("gpu: qwen4exp session is closed",
		"gpu: qwen4exp session needs reset or restore after execution failure",
		"gpu: qwen4exp session failed")
	graph := core.NewGraphPolicy(true, 1, 0, false)
	s := &Qwen4Session{
		SessionBase: core.NewSessionBase(64, gate, graph, func() error {
			syncCalls++
			return syncErr
		}),
		model: m,
	}
	s.Pos = 5
	if s.Capacity() != 64 || s.Position() != 5 {
		t.Fatalf("session capacity/position = %d/%d, want 64/5", s.Capacity(), s.Position())
	}
	if s.GraphActive() {
		t.Fatal("fresh qwen4exp session reports an active graph")
	}
	if active, tried, reason, lastErr := s.GraphDiagnostics(); active || tried || reason != "" || lastErr != nil {
		t.Fatalf("fresh qwen4exp graph diagnostics = %v %v %q %v", active, tried, reason, lastErr)
	}
	s.Graph.Disable("qwen4exp disabled")
	active, tried, reason, lastErr := s.GraphDiagnostics()
	if active || !tried || reason != "qwen4exp disabled" || lastErr != nil {
		t.Fatalf("disabled qwen4exp graph diagnostics = %v %v %q %v", active, tried, reason, lastErr)
	}
	if err := s.SyncFailure(); !errors.Is(err, syncErr) || syncCalls != 1 {
		t.Fatalf("qwen4exp SyncFailure = %v after %d calls, want injected error once", err, syncCalls)
	}
	if _, err := m.Weight("w"); err != nil {
		t.Fatalf("qwen4exp embedded model weight lookup = %v", err)
	}

	rt := &Qwen4Runtime{RuntimeBase: core.RuntimeBase[*Qwen4Model, *Qwen4Session]{
		Model: m, Session: s, Closed: true, ClosedMessage: "gpu: qwen4 runtime is closed",
	}}
	if err := rt.Reset(); err == nil {
		t.Fatal("closed qwen4exp runtime Reset returned nil")
	}
	if _, err := rt.Forward([]int32{1}); err == nil {
		t.Fatal("closed qwen4exp runtime Forward returned nil error")
	}
	if err := rt.Close(); err != nil {
		t.Fatalf("closed qwen4exp runtime Close = %v, want nil", err)
	}
}

func TestSharedModelBaseContract(t *testing.T) {
	m := &Qwen4Model{}
	if _, err := m.Weight("missing"); err == nil {
		t.Fatal("qwen4exp model base missing weight returned nil error")
	}
	if _, err := m.AllocDevice(0); err == nil {
		t.Fatal("qwen4exp model base zero-byte allocation returned nil error")
	}
}
