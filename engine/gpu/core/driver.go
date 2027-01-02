//go:build hip && linux

package core

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// DecodeRequest describes one token step submitted through RunDecodeLocked.
type DecodeRequest struct {
	// Token is the input token id.
	Token int32
	// Pos is the absolute position assigned by the driver before the step.
	Pos int
	// Tail selects whether the direct plan runs its output tail.
	Tail bool
	// Profile selects the per-operation timing execution path.
	Profile bool
	// Decode reports whether this step counts as a decode step for graph
	// capture and positions.
	Decode bool
}

// DecodeHooks supplies the architecture-specific pieces of one locked decode
// step. The driver owns the ordering between CPU staging, graph capture/replay,
// direct fallback, and the position/step commit.
type DecodeHooks struct {
	// Prepare runs under the model lock before graph handling and execution.
	// It stages any per-token host data (for example PLE rows). A returned
	// error aborts the step without touching position or gate state.
	Prepare func(DecodeRequest) error
	// CanCapture reports whether the step may attempt decode-graph capture.
	CanCapture func(DecodeRequest) bool
	// Capture attempts capture; the implementation records the policy outcome.
	Capture func(DecodeRequest)
	// CanReplay reports whether the step should try the installed graph.
	CanReplay func(DecodeRequest) bool
	// Replay attempts graph replay and reports whether the token was submitted.
	// It must not advance session position; a false result with nil error lets
	// the driver run the direct plan once for the same token.
	Replay func(DecodeRequest) (bool, error)
	// Execute runs the direct plan through completion and returns any profile
	// timings. A submitted token is never retried through this hook.
	Execute func(DecodeRequest) ([]hip.OpTime, error)
	// Commit runs after the driver commits position and decode-step counters.
	// replayed reports whether graph replay submitted the token.
	Commit func(DecodeRequest, bool) error
}

// RunDecodeLocked runs one decode step with the model lock held. It gives graph
// capture one policy-gated attempt, replays an active graph, and executes the
// direct plan at most once for an unsubmitted token. Position and the decode
// step counter advance only after a successful replay or direct completion.
func RunDecodeLocked(base *SessionBase, req DecodeRequest, hooks DecodeHooks) ([]hip.OpTime, error) {
	if base == nil {
		return nil, fmt.Errorf("gpu: nil session base")
	}
	req.Pos = base.Pos
	if hooks.Prepare != nil {
		if err := hooks.Prepare(req); err != nil {
			return nil, err
		}
	}
	if hooks.CanCapture != nil && hooks.CanCapture(req) && hooks.Capture != nil {
		hooks.Capture(req)
	}
	replayed := false
	if hooks.CanReplay != nil && hooks.CanReplay(req) && hooks.Replay != nil {
		ok, err := hooks.Replay(req)
		if err != nil {
			return nil, err
		}
		replayed = ok
	}
	var times []hip.OpTime
	if !replayed && hooks.Execute != nil {
		var err error
		times, err = hooks.Execute(req)
		if err != nil {
			return nil, err
		}
	}
	base.Pos++
	if req.Decode {
		base.Steps++
	}
	if hooks.Commit != nil {
		if err := hooks.Commit(req, replayed); err != nil {
			return nil, err
		}
	}
	return times, nil
}

// PrefillChunk is one chunk presented to a PrefillHooks implementation.
type PrefillChunk[S any] struct {
	// Tokens is the validated token slice for this chunk.
	Tokens []int32
	// Slot is the alternating staging slot selected by the driver.
	Slot int
	// Last reports whether this is the final chunk of a final prefill call.
	Last bool
	// Tail reports whether the last-chunk tail output mode won its hook.
	Tail bool
	// State carries the per-chunk data returned by Prepare through Submit,
	// Wait, and Commit.
	State S
}

// PrefillHooks supplies the architecture-specific pieces of one chunked
// prefill. The driver owns chunk sizing, slot alternation, lock release around
// pre-upload CPU work, wait, and the position commit.
type PrefillHooks[S any] struct {
	// Lock and Unlock serialize model access.
	Lock   func()
	Unlock func()
	// HoldLock keeps the model lock across the whole prefill when no pre-upload
	// work needs it released (qwen35). When false, each chunk releases the lock
	// after Commit and around pre-upload work (qwen4exp).
	HoldLock bool
	// Base owns the position counter committed by the driver.
	Base *SessionBase
	// Validate runs before taking the model lock.
	Validate func() error
	// Open runs once under the model lock before the chunk loop.
	Open func() error
	// Check runs under the model lock before each chunk. It is optional.
	Check func() error
	// ChunkRows returns the maximum tokens per chunk under the model lock.
	ChunkRows func() int
	// SingleToken handles a one-token chunk under the model lock when it
	// returns handled=true. It is optional.
	SingleToken func(token int32, last bool) (handled bool, err error)
	// Tail selects the tail output mode for the final chunk under the model
	// lock. It is optional and only called for the final chunk.
	Tail func(rows, pos int) bool
	// Prepare runs under the model lock before each multi-row chunk. It returns
	// per-chunk state and an optional hook to run outside the model lock before
	// the state is revalidated and submitted.
	Prepare func(PrefillChunk[S]) (state S, outside func() error, err error)
	// Recheck runs under the model lock after the outside hook and before
	// staging. It receives the hook error so the caller can order its checks.
	// It is optional when Prepare returns no outside hook.
	Recheck func(PrefillChunk[S], error) error
	// Submit stages the chunk into its slot and launches its plan under the
	// model lock. It does not wait and must record submission failures itself.
	Submit func(PrefillChunk[S]) error
	// Wait waits for the submitted chunk under the model lock. It must record
	// completion failures itself; the driver advances position only on success.
	Wait func(PrefillChunk[S]) error
	// Commit runs under the model lock after the position commit. It is optional.
	Commit func(PrefillChunk[S]) error
	// Finish runs under the model lock after a final prefill and returns the
	// session-owned logits. It is optional when Commit already prepared them.
	Finish func() ([]float32, error)
}

// RunPrefill runs the shared chunked prefill driver. It validates and opens the
// session, alternates two staging slots, releases the model lock around each
// optional pre-upload hook, waits for each submission, commits the chunk length
// to Base.Pos, and runs the optional commit and finish hooks.
func RunPrefill[S any](tokens []int32, final bool, hooks PrefillHooks[S]) ([]float32, error) {
	if hooks.Base == nil {
		return nil, fmt.Errorf("gpu: nil session base")
	}
	if hooks.Lock == nil || hooks.Unlock == nil || hooks.ChunkRows == nil || hooks.Submit == nil || hooks.Wait == nil {
		return nil, fmt.Errorf("gpu: incomplete prefill hooks")
	}
	if hooks.Validate != nil {
		if err := hooks.Validate(); err != nil {
			return nil, err
		}
	}
	locked := false
	defer func() {
		if locked {
			hooks.Unlock()
		}
	}()
	lock := func() {
		if !locked {
			hooks.Lock()
			locked = true
		}
	}
	unlock := func() {
		if locked && !hooks.HoldLock {
			hooks.Unlock()
			locked = false
		}
	}
	lock()
	if hooks.Open != nil {
		if err := hooks.Open(); err != nil {
			return nil, err
		}
	}
	if !hooks.HoldLock {
		unlock()
	}
	slot := 0
	for len(tokens) > 0 {
		lock()
		if hooks.Check != nil {
			if err := hooks.Check(); err != nil {
				return nil, err
			}
		}
		rows := hooks.ChunkRows()
		if rows <= 0 {
			return nil, fmt.Errorf("gpu: prefill chunk rows must be positive, got %d", rows)
		}
		n := min(rows, len(tokens))
		last := final && n == len(tokens)
		if n == 1 && hooks.SingleToken != nil {
			handled, err := hooks.SingleToken(tokens[0], last)
			if err != nil {
				return nil, err
			}
			if handled {
				tokens = tokens[1:]
				unlock()
				continue
			}
		}
		chunk := PrefillChunk[S]{Tokens: tokens[:n], Slot: slot, Last: last}
		tail := false
		if last && hooks.Tail != nil {
			tail = hooks.Tail(n, hooks.Base.Pos)
		}
		chunk.Tail = tail
		var outside func() error
		if hooks.Prepare != nil {
			state, run, err := hooks.Prepare(chunk)
			if err != nil {
				return nil, err
			}
			chunk.State = state
			outside = run
		}
		if outside != nil {
			hooks.Unlock()
			locked = false
			outsideErr := outside()
			hooks.Lock()
			locked = true
			if hooks.Recheck != nil {
				if err := hooks.Recheck(chunk, outsideErr); err != nil {
					return nil, err
				}
			} else if outsideErr != nil {
				return nil, outsideErr
			}
		}
		if err := hooks.Submit(chunk); err != nil {
			return nil, err
		}
		if err := hooks.Wait(chunk); err != nil {
			return nil, err
		}
		hooks.Base.Pos += n
		if hooks.Commit != nil {
			if err := hooks.Commit(chunk); err != nil {
				return nil, err
			}
		}
		tokens = tokens[n:]
		slot = 1 - slot
		unlock()
	}
	if !final {
		return nil, nil
	}
	var logits []float32
	if hooks.Finish != nil {
		lock()
		var err error
		logits, err = hooks.Finish()
		if err != nil {
			return nil, err
		}
		unlock()
	}
	return logits, nil
}
