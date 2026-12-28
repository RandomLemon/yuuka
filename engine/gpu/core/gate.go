//go:build hip && linux

package core

import (
	"errors"
	"fmt"
)

// Default messages a zero-value SessionGate reports. A session always builds
// its gate with NewSessionGate; the defaults only keep a gate that a test
// constructed as a struct literal usable.
const (
	defaultClosedMessage   = "gpu: session is closed"
	defaultStickyMessage   = "gpu: session needs reset or restore after failure"
	defaultFallbackMessage = "gpu: session failed"
)

// SessionGate is the open and sticky-failure gate of one GPU session.
//
// It owns the two pieces of session state every public operation must check
// before it touches device state:
//
//   - closed: set once by the session's release path, after which every
//     operation must fail instead of using released buffers;
//   - the sticky failure: recorded by a failed submission, completion, or
//     transfer, and reported by every later operation until an explicit
//     recovery (Reset or Restore) clears it, so a caller never observes a
//     half-advanced device state.
//
// Recording a failure synchronizes the session's device work through an
// injected function, so in-flight work of the failed submission has finished
// before a caller may Close, Reset, or reuse KV and state buffers. The
// synchronization function is injected per call, so a test can observe which
// synchronization a failure path performs without depending on device timing.
//
// A SessionGate is not safe for concurrent use: the owning session serializes
// every access with its model lock, exactly as it did for the fields this type
// replaces.
type SessionGate struct {
	closed      bool
	recorded    error
	closedMsg   string
	stickyMsg   string
	fallbackMsg string
}

// NewSessionGate returns a gate that reports closedMsg for a closed session,
// "<stickyMsg>: <recorded failure>" for a sticky failure, and records
// fallbackMsg when a failure path produced no error at all.
func NewSessionGate(closedMsg, stickyMsg, fallbackMsg string) SessionGate {
	return SessionGate{closedMsg: closedMsg, stickyMsg: stickyMsg, fallbackMsg: fallbackMsg}
}

func (g *SessionGate) closedError() error {
	msg := g.closedMsg
	if msg == "" {
		msg = defaultClosedMessage
	}
	return errors.New(msg)
}

// Close marks the session closed. It is idempotent.
func (g *SessionGate) Close() { g.closed = true }

// Closed reports whether the session has been closed.
func (g *SessionGate) Closed() bool { return g.closed }

// CheckOpen returns the closed error when the session is closed, and nil
// otherwise.
func (g *SessionGate) CheckOpen() error {
	if g.closed {
		return g.closedError()
	}
	return nil
}

// CheckReady returns the closed error when the session is closed, the sticky
// failure when one is recorded, and nil when the session is usable.
func (g *SessionGate) CheckReady() error {
	if err := g.CheckOpen(); err != nil {
		return err
	}
	return g.Err()
}

// Fail records err as the session's sticky failure after synchronizing through
// sync, and returns the recorded failure. sync must synchronize every device
// stream the session submitted work on; it is called exactly once per recorded
// failure, and its error is joined with err so a failed synchronization is
// never lost. A failure path that produced no error at all records the
// configured fallback message instead of leaving the session usable.
func (g *SessionGate) Fail(err error, sync func() error) error {
	var syncErr error
	if sync != nil {
		syncErr = sync()
	}
	return g.Record(errors.Join(err, syncErr))
}

// Record records err as the session's sticky failure without synchronizing and
// returns it. It exists for a path that already synchronized its device work as
// part of its own cleanup; a path that has not must use Fail.
func (g *SessionGate) Record(err error) error {
	if err == nil {
		msg := g.fallbackMsg
		if msg == "" {
			msg = defaultFallbackMessage
		}
		err = errors.New(msg)
	}
	g.recorded = err
	return err
}

// Err returns the sticky failure with the recovery message, or nil when no
// failure is recorded. It is the error a public operation reports for a
// session that needs Reset or Restore.
func (g *SessionGate) Err() error {
	if g.recorded == nil {
		return nil
	}
	msg := g.stickyMsg
	if msg == "" {
		msg = defaultStickyMessage
	}
	return fmt.Errorf("%s: %w", msg, g.recorded)
}

// Raw returns the recorded failure without the recovery message, or nil when
// no failure is recorded.
func (g *SessionGate) Raw() error { return g.recorded }

// Failed reports whether a failure is recorded.
func (g *SessionGate) Failed() bool { return g.recorded != nil }

// Clear clears the recorded failure. A Reset or Restore that succeeded calls
// it; nothing else may clear a sticky failure.
func (g *SessionGate) Clear() { g.recorded = nil }
