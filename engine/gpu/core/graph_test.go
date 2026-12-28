//go:build hip && linux

package core

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// TestGraphPolicyRetryBudget pins the qwen4exp configuration: one transient
// capture failure keeps capture possible, the second retires it with the
// attempt count, an unsupported capture retires immediately, a success installs
// the graph and clears the diagnostics, and a failed replay retires capture.
func TestGraphPolicyRetryBudget(t *testing.T) {
	p := NewGraphPolicy(true, 2, 1, true)
	if !p.ShouldCapture(1) {
		t.Fatal("capture was not offered at the configured step")
	}
	if p.ShouldCapture(0) {
		t.Fatal("capture was offered before the configured step")
	}

	transient := errors.New("temporary capture failure")
	p.NoteCapture(nil, transient)
	d := p.Diagnostics()
	if d.Retired || d.Retries != 1 || !errors.Is(d.LastErr, transient) {
		t.Fatalf("after first transient failure: %+v", d)
	}

	p.NoteCapture(nil, transient)
	d = p.Diagnostics()
	if !d.Retired || d.DisabledReason == "" || !errors.Is(d.LastErr, transient) {
		t.Fatalf("after retry exhaustion: %+v", d)
	}
	if !strings.Contains(d.DisabledReason, "2 attempts") {
		t.Fatalf("reason %q does not report the attempt count", d.DisabledReason)
	}
	if p.ShouldCapture(10) {
		t.Fatal("retired policy still offers capture")
	}

	unsupported := NewGraphPolicy(true, 1, 1, true)
	uns := fmt.Errorf("%w: position-dependent op", hip.ErrUnsupported)
	unsupported.NoteCapture(nil, uns)
	d = unsupported.Diagnostics()
	if !d.Retired || !strings.Contains(d.DisabledReason, "unsupported") ||
		!errors.Is(d.LastErr, hip.ErrUnsupported) {
		t.Fatalf("unsupported capture state: %+v", d)
	}
	if d.Retries != 0 {
		t.Fatalf("unsupported capture consumed the retry budget: %+v", d)
	}

	g := new(hip.Graph)
	p.NoteCapture(g, nil)
	d = p.Diagnostics()
	if !d.Active || !d.Retired || d.LastErr != nil || d.DisabledReason != "" {
		t.Fatalf("after success: %+v", d)
	}
	if p.Graph() != g || p.Retire() != g || p.Active() || p.Retire() != nil {
		t.Fatal("handle ownership does not follow install and retire")
	}

	// A replay failure records the error, retires capture, and leaves no handle.
	p.NoteCapture(g, nil)
	replayErr := errors.New("replay launch failed")
	p.NoteReplayFailure(replayErr)
	d = p.Diagnostics()
	if d.Active || !d.Retired || !errors.Is(d.LastErr, replayErr) || d.DisabledReason == "" {
		t.Fatalf("replay failure transition: %+v", d)
	}

	// A session reset starts a fresh budget when no graph is live.
	p.Reset()
	d = p.Diagnostics()
	if d.Retired || d.Retries != 0 || d.LastErr != nil || d.DisabledReason != "" {
		t.Fatalf("after re-arm: %+v", d)
	}
}

// TestGraphPolicySingleAttempt pins the qwen35 configuration: the first
// capture failure retires capture for the rest of the session, a reset does
// not re-arm it, and the session still gains the diagnostics the policy
// reports.
func TestGraphPolicySingleAttempt(t *testing.T) {
	p := NewGraphPolicy(true, 0, 0, false)
	if p.MinSteps() != 1 {
		t.Fatalf("MinSteps = %d, want the clamped 1", p.MinSteps())
	}
	transient := errors.New("capture failed")
	p.NoteCapture(nil, transient)
	d := p.Diagnostics()
	if !d.Retired || d.Retries != 0 || !errors.Is(d.LastErr, transient) ||
		!strings.Contains(d.DisabledReason, "1 attempts") {
		t.Fatalf("after the only capture attempt: %+v", d)
	}
	p.Reset()
	if !p.Diagnostics().Retired {
		t.Fatal("a policy that does not re-arm was re-armed by Reset")
	}

	// A deliberate drop retires capture with a reason and no error.
	drop := NewGraphPolicy(true, 1, 0, false)
	drop.NoteCapture(new(hip.Graph), nil)
	drop.Retire()
	drop.Disable("graph dropped: the block table no longer covers the next position")
	d = drop.Diagnostics()
	if d.Active || !d.Retired || d.LastErr != nil || !strings.Contains(d.DisabledReason, "block table") {
		t.Fatalf("after a deliberate drop: %+v", d)
	}

	// A reset with a live graph keeps the state: the graph is still installed.
	live := NewGraphPolicy(true, 1, 1, true)
	g := new(hip.Graph)
	live.NoteCapture(g, nil)
	live.Reset()
	if !live.Active() || live.Graph() != g {
		t.Fatal("Reset dropped a live graph")
	}
}

// TestGraphPolicyDisabledAndNilCapture pins that a disabled policy never offers
// capture and that a capture that returns no graph and no error is still
// recorded as a failure.
func TestGraphPolicyDisabledAndNilCapture(t *testing.T) {
	off := NewGraphPolicy(false, 1, 1, true)
	if off.ShouldCapture(100) || off.Enabled() {
		t.Fatal("a disabled policy offered capture")
	}

	p := NewGraphPolicy(true, 1, 1, true)
	p.NoteCapture(nil, nil)
	d := p.Diagnostics()
	if d.Active || d.LastErr == nil || !strings.Contains(d.LastErr.Error(), "nil graph") {
		t.Fatalf("nil capture without error: %+v", d)
	}
}
