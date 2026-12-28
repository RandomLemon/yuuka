//go:build hip && linux

package core

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// GraphDiagnostics reports the state of one session's decode graph.
type GraphDiagnostics struct {
	// Active reports whether a captured graph is installed.
	Active bool
	// Retired reports whether capture will no longer be attempted.
	Retired bool
	// DisabledReason explains why capture stopped. It is empty while capture is
	// still possible or while a healthy graph is installed.
	DisabledReason string
	// LastErr is the last capture or replay error, nil when none was recorded.
	LastErr error
	// Retries is the number of transient capture failures recorded so far.
	Retries int
}

// GraphPolicy owns the capture and replay state machine of one session's decode
// graph. It answers whether a step may capture, applies the transitions a
// capture or replay outcome implies, and reports diagnostics; the session keeps
// the plan, the stream, the dynamic buffer, and the replay itself.
//
// The state machine is:
//
//   - capture succeeded: install the graph, retire further capture, and clear
//     the recorded error and reason;
//   - capture failed with hip.ErrUnsupported: retire capture immediately and
//     record the reason, because the capability is missing rather than
//     transient;
//   - capture failed otherwise: keep capture possible and count the attempt
//     until the retry budget is exhausted, then retire it with the attempt
//     count in the reason;
//   - replay failed: retire capture, record the error and reason, and let the
//     session fall back to the direct plan.
//
// A failed capture never installs a partial graph. The session owns the graph
// handle lifetime: it takes the handle with Retire before closing it, and the
// policy never closes a handle.
//
// A GraphPolicy is not safe for concurrent use; the owning session serializes
// every access with its model lock.
type GraphPolicy struct {
	enabled      bool
	minSteps     int
	maxRetries   int
	rearmOnReset bool

	graph   *hip.Graph
	retired bool
	retries int
	lastErr error
	reason  string
}

// NewGraphPolicy returns a policy for a session that captured nothing yet.
// enabled reports whether the session may capture at all, minSteps is the
// number of completed decode steps from which capture may be attempted (values
// below one are raised to one), maxRetries bounds the transient capture
// failures that keep capture possible (zero means a single attempt), and
// rearmOnReset selects whether a session reset starts a fresh capture budget
// when no graph is live.
func NewGraphPolicy(enabled bool, minSteps, maxRetries int, rearmOnReset bool) GraphPolicy {
	if minSteps < 1 {
		minSteps = 1
	}
	if maxRetries < 0 {
		maxRetries = 0
	}
	return GraphPolicy{
		enabled:      enabled,
		minSteps:     minSteps,
		maxRetries:   maxRetries,
		rearmOnReset: rearmOnReset,
	}
}

// Enabled reports whether the session may capture a graph at all.
func (p *GraphPolicy) Enabled() bool { return p.enabled }

// MinSteps returns the completed-step count from which capture may be
// attempted.
func (p *GraphPolicy) MinSteps() int { return p.minSteps }

// ShouldCapture reports whether the step that follows decodeSteps completed
// steps may attempt a capture.
func (p *GraphPolicy) ShouldCapture(decodeSteps int) bool {
	return p.enabled && !p.retired && p.graph == nil && decodeSteps+1 >= p.minSteps
}

// Graph returns the installed graph, or nil when none is live.
func (p *GraphPolicy) Graph() *hip.Graph { return p.graph }

// Active reports whether a captured graph is installed.
func (p *GraphPolicy) Active() bool { return p.graph != nil }

// NoteCapture applies the capture outcome to the policy. A successful capture
// installs g; every failure records its error and reason without installing
// anything.
func (p *GraphPolicy) NoteCapture(g *hip.Graph, err error) {
	if err == nil && g != nil {
		p.graph = g
		p.retired = true
		p.lastErr = nil
		p.reason = ""
		return
	}
	if err == nil {
		err = errors.New("graph capture returned nil graph without error")
	}
	p.lastErr = err
	if errors.Is(err, hip.ErrUnsupported) {
		p.retired = true
		p.reason = fmt.Sprintf("graph capture unsupported: %v", err)
		return
	}
	if p.retries >= p.maxRetries {
		p.retired = true
		p.reason = fmt.Sprintf("graph capture failed after %d attempts: %v", p.retries+1, err)
		return
	}
	p.retries++
	p.retired = false
}

// Retire returns the installed graph and clears it, so the caller owns closing
// it. It returns nil when no graph is live.
func (p *GraphPolicy) Retire() *hip.Graph {
	g := p.graph
	p.graph = nil
	return g
}

// NoteReplayFailure retires capture after a failed replay and records err and
// the reason. The caller must have taken the handle with Retire and closed it
// before calling this, so no dangling handle stays in the policy.
func (p *GraphPolicy) NoteReplayFailure(err error) {
	p.graph = nil
	p.retired = true
	p.lastErr = err
	p.reason = fmt.Sprintf("graph replay failed; retired graph and fell back to direct plan: %v", err)
}

// Disable retires capture for the rest of the session with an explicit reason
// and no error. It is for a deliberate drop, for example because the block
// table no longer covers the next position.
func (p *GraphPolicy) Disable(reason string) {
	p.graph = nil
	p.retired = true
	p.reason = reason
}

// Reset applies the re-arm rule after a session reset: when the policy is
// configured to re-arm and no graph is live, capture becomes possible again
// with a fresh retry budget and no recorded error or reason.
func (p *GraphPolicy) Reset() {
	if !p.rearmOnReset || p.graph != nil {
		return
	}
	p.retired = false
	p.retries = 0
	p.reason = ""
	p.lastErr = nil
}

// Diagnostics reports the current policy state.
func (p *GraphPolicy) Diagnostics() GraphDiagnostics {
	return GraphDiagnostics{
		Active:         p.graph != nil,
		Retired:        p.retired,
		DisabledReason: p.reason,
		LastErr:        p.lastErr,
		Retries:        p.retries,
	}
}
