//go:build hip && linux

package qwen35

import (
	"errors"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
)

// TestSharedBaseContract verifies qwen35's embedded session and runtime use
// the shared base contract: position, capacity, graph diagnostics, failure
// synchronization, and closed-runtime rejection.
func TestSharedBaseContract(t *testing.T) {
	syncErr := errors.New("qwen35 sync failed")
	syncCalls := 0
	m := &Model{ModelBase: core.ModelBase{Weights: map[string]weight{"w": {}}}}
	m.StepMu.Lock()
	m.StepMu.Unlock()
	gate := core.NewSessionGate("gpu: session is closed",
		"gpu: session needs Reset after failure", "gpu: session failed")
	graph := core.NewGraphPolicy(true, 1, 0, false)
	s := &Session{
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
		t.Fatal("fresh qwen35 session reports an active graph")
	}
	if active, tried, reason, lastErr := s.GraphDiagnostics(); active || tried || reason != "" || lastErr != nil {
		t.Fatalf("fresh qwen35 graph diagnostics = %v %v %q %v", active, tried, reason, lastErr)
	}
	s.Graph.Disable("qwen35 disabled")
	active, tried, reason, lastErr := s.GraphDiagnostics()
	if active || !tried || reason != "qwen35 disabled" || lastErr != nil {
		t.Fatalf("disabled qwen35 graph diagnostics = %v %v %q %v", active, tried, reason, lastErr)
	}
	if err := s.SyncFailure(); !errors.Is(err, syncErr) || syncCalls != 1 {
		t.Fatalf("qwen35 SyncFailure = %v after %d calls, want injected error once", err, syncCalls)
	}
	if _, err := m.Weight("w"); err != nil {
		t.Fatalf("qwen35 embedded model weight lookup = %v", err)
	}

	rt := &Runtime{RuntimeBase: core.RuntimeBase[*Model, *Session]{
		Model: m, Session: s, Closed: true, ClosedMessage: "gpu: runtime is closed",
	}}
	if err := rt.Reset(); err == nil {
		t.Fatal("closed qwen35 runtime Reset returned nil")
	}
	if _, err := rt.Forward([]int32{1}); err == nil {
		t.Fatal("closed qwen35 runtime Forward returned nil error")
	}
	if err := rt.Close(); err != nil {
		t.Fatalf("closed qwen35 runtime Close = %v, want nil", err)
	}
}

func TestSharedModelBaseContract(t *testing.T) {
	m := &Model{}
	if _, err := m.Weight("missing"); err == nil {
		t.Fatal("qwen35 model base missing weight returned nil error")
	}
	if _, err := m.AllocDevice(0); err == nil {
		t.Fatal("qwen35 model base zero-byte allocation returned nil error")
	}
}
