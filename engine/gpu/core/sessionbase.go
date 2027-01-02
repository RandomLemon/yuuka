//go:build hip && linux

package core

import "github.com/yuuka-ai/yuuka/backend/hip"

// SessionBase owns the session state shared by the GPU architectures: the
// position/capacity pair, decode step counter, graph policy, sticky-failure
// gate, page-table array buffer, dynamic parameter buffer, logits, and the
// failure synchronization hook.
type SessionBase struct {
	// Pos is the next absolute token position.
	Pos int
	// Cap is the reserved token capacity.
	Cap int
	// Steps is the number of completed decode steps used by Graph.
	Steps int
	// Graph owns decode-graph capture and replay policy state.
	Graph GraphPolicy
	// Gate owns the closed state and sticky failure.
	Gate SessionGate
	// TableBuf is the session's device page-table buffer.
	TableBuf *hip.Buffer
	// Dyn is the decode graph's dynamic parameter buffer.
	Dyn *hip.Buffer
	// Logits is the session-owned host logits result buffer.
	Logits []float32
	// Sync synchronizes the model streams when a failure is recorded.
	Sync func() error
}

// NewSessionBase creates the shared session state.
func NewSessionBase(capacity int, gate SessionGate, graph GraphPolicy, syncFailure func() error) SessionBase {
	return SessionBase{
		Cap:   capacity,
		Gate:  gate,
		Graph: graph,
		Sync:  syncFailure,
	}
}

// PositionLocked returns the current position under the caller's lock.
func (b *SessionBase) PositionLocked() int { return b.Pos }

// GraphActiveLocked reports whether a captured graph is installed under the
// caller's lock.
func (b *SessionBase) GraphActiveLocked() bool { return b.Graph.Active() }

// GraphDiagnosticsLocked returns the graph diagnostics under the caller's lock.
func (b *SessionBase) GraphDiagnosticsLocked() (active, tried bool, disabledReason string, lastErr error) {
	d := b.Graph.Diagnostics()
	return d.Active, d.Retired, d.DisabledReason, d.LastErr
}

// SyncFailure synchronizes the model stream after a recorded failure.
func (b *SessionBase) SyncFailure() error {
	if b.Sync == nil {
		return nil
	}
	return b.Sync()
}
