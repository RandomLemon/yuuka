//go:build hip && linux

package qwen4exp

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine"
)

// qwen4MTPPrefillBlockRows bounds one batched draft-KV prefill submission. The
// input concatenation is [rows*streams, 2*hidden], so keeping the block at the
// fast prefill chunk size bounds the dedicated scratch while still amortizing
// the draft block weights across hundreds of prompt positions.
const qwen4MTPPrefillBlockRows = 512

// PrefillMTP processes the prompt, builds the MTP draft KV for positions
// 0..N-2 from the target hidden states, and leaves the session ready to draft
// from the last prompt token. It runs the target with the full last-layer FFN
// so every row has a complete trunk residual, then runs the batched draft-KV
// plan over shifted target hidden rows on the device.
func (s *Qwen4Session) PrefillMTP(tokens []int32, _ int) ([]float32, error) {
	if err := s.checkLive(); err != nil {
		return nil, err
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.prefillMTPLocked(tokens)
}

// prefillMTPLocked is PrefillMTP under the model lock.
func (s *Qwen4Session) prefillMTPLocked(tokens []int32) ([]float32, error) {
	m := s.model
	if m.config.MTPCompressRatio == 0 {
		return nil, fmt.Errorf("gpu: qwen4exp model has no MTP draft block")
	}
	if len(tokens) < 2 {
		return nil, fmt.Errorf("gpu: MTP prefill needs at least two tokens")
	}
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	var logits []float32
	for start := 0; start < len(tokens); {
		n := min(m.prefillRows, len(tokens)-start)
		final := start+n == len(tokens)
		out, err := s.prefillMTPStepLocked(tokens[start:start+n], final)
		if err != nil {
			return nil, err
		}
		if final {
			logits = out
		}
		start += n
	}
	return logits, nil
}

// PrefillMTPStep processes one prompt chunk and builds the draft KV for its
// positions, leaving the session ready for MTPDecodeCycle when final is true.
// It is the incremental serving entry point: the scheduler feeds prefill
// chunks in order, and the final call returns the last-token logits while the
// draft state is ready for the first speculative cycle.
func (s *Qwen4Session) PrefillMTPStep(tokens []int32, final bool) ([]float32, error) {
	if err := s.checkLive(); err != nil {
		return nil, err
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if len(tokens) == 0 {
		return nil, fmt.Errorf("gpu: MTP prefill chunk is empty")
	}
	if s.model.config.MTPCompressRatio == 0 {
		return nil, fmt.Errorf("gpu: qwen4exp model has no MTP draft block")
	}
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	var logits []float32
	for start := 0; start < len(tokens); {
		n := min(s.model.prefillRows, len(tokens)-start)
		chunkFinal := final && start+n == len(tokens)
		out, err := s.prefillMTPStepLocked(tokens[start:start+n], chunkFinal)
		if err != nil {
			return nil, err
		}
		if chunkFinal {
			logits = out
		}
		start += n
	}
	return logits, nil
}

// prefillMTPStepLocked processes one target chunk of at most prefillRows tokens
// and builds the draft KV rows that precede the final prompt token. It requires
// the model lock. A final chunk leaves mtpReady set and the host pending rows
// populated for the first decode cycle.
func (s *Qwen4Session) prefillMTPStepLocked(tokens []int32, final bool) ([]float32, error) {
	m := s.model
	if m.config.MTPCompressRatio == 0 {
		return nil, fmt.Errorf("gpu: qwen4exp model has no MTP draft block")
	}
	if len(tokens) == 0 || len(tokens) > m.prefillRows {
		return nil, fmt.Errorf("gpu: invalid MTP prefill chunk length %d", len(tokens))
	}
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	rowFloats := int(m.width.hc)
	rowBytes := uint64(rowFloats) * 4
	if s.mtpPrefixResume {
		if err := s.resumeMTPPrefixLocked(); err != nil {
			return nil, err
		}
	}
	if !s.mtpPromptStarted {
		if s.position != 0 {
			return nil, fmt.Errorf("gpu: MTP prefill requires a fresh session at position 0, got %d", s.position)
		}
		if err := s.ensureMTPBuffersLocked(); err != nil {
			return nil, err
		}
		if err := m.device.Memset(m.stream, s.mtpPrevDev, 0, rowBytes); err != nil {
			return nil, s.gate.Fail(err, s.syncFailure)
		}
		if err := m.stream.Synchronize(); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, err
		}
		s.mtpPending = make([]float32, rowFloats)
		s.mtpTargetPending = make([]float32, rowFloats)
		s.mtpPromptStarted = true
		s.mtpReady = false
		s.mtpDecodePrepared = false
		s.mtpHasExpectedAnchor = false
		s.resetMTPDepthLocked()
		s.mtpPos = 0
	}
	start := s.position
	n := len(tokens)
	if _, err := s.runChunk(tokens, prefillLastLogitFullFFN, final, false, 0); err != nil {
		return nil, err
	}
	pf := &m.prefill
	built := 0
	if r := n - b2i(final); r > 0 {
		for off := 0; off < r; {
			block := min(qwen4MTPPrefillBlockRows, r-off)
			if err := m.device.UploadInt32(pf.tokens, tokens[off:off+block]); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, err
			}
			if n >= 2 {
				if off == 0 {
					if err := m.device.CopyBuffer(m.stream, pf.mtpSource, 0, s.mtpPrevDev,
						0, rowBytes, nil); err != nil {
						return nil, s.gate.Fail(err, s.syncFailure)
					}
					if block > 1 {
						if err := m.device.CopyBuffer(m.stream, pf.mtpSource, rowBytes,
							pf.hNextnBatch, 0, uint64(block-1)*rowBytes, nil); err != nil {
							return nil, s.gate.Fail(err, s.syncFailure)
						}
					}
				} else if err := m.device.CopyBuffer(m.stream, pf.mtpSource, 0,
					pf.hNextnBatch, uint64(off-1)*rowBytes, uint64(block)*rowBytes, nil); err != nil {
					return nil, s.gate.Fail(err, s.syncFailure)
				}
			} else if err := m.device.CopyBuffer(m.stream, pf.mtpSource, 0, s.mtpPrevDev,
				0, rowBytes, nil); err != nil {
				return nil, s.gate.Fail(err, s.syncFailure)
			}
			plan, err := s.mtpPrefillPlan(block)
			if err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, err
			}
			if err := plan.Execute(m.stream, 0, uint32(start+off), false, m.event); err != nil {
				return nil, s.gate.Fail(err, s.syncFailure)
			}
			if err := m.event.Wait(); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, err
			}
			built += block
			off += block
		}
	}
	if final {
		if n >= 2 {
			if err := m.device.DownloadFloatsAt(s.mtpPending, pf.hNextnBatch, uint64(n-2)*rowBytes); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, err
			}
			if err := m.device.DownloadFloatsAt(s.mtpTargetPending, pf.hNextnBatch, uint64(n-1)*rowBytes); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, err
			}
		} else {
			if err := m.device.DownloadFloatsAt(s.mtpPending, s.mtpPrevDev, 0); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, err
			}
			if err := m.device.DownloadFloatsAt(s.mtpTargetPending, m.act.hNextn, 0); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, err
			}
		}
		if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, err
		}
		s.mtpPos = s.position - 1
		s.mtpLastToken = tokens[len(tokens)-1]
		s.mtpExpectedAnchor = engine.Argmax(s.logits)
		s.mtpHasExpectedAnchor = true
		s.mtpPromptStarted = false
		s.mtpReady = true
		s.mtpDecodePrepared = false
		s.resetMTPDepthLocked()
		return s.logits, nil
	}
	if built != n {
		return nil, fmt.Errorf("gpu: MTP prefill built %d of %d positions", built, n)
	}
	src, srcOff := pf.hNextnBatch, uint64(n-1)*rowBytes
	if n < 2 {
		src, srcOff = m.act.hNextn, 0
	}
	if err := m.device.CopyBuffer(m.stream, s.mtpPrevDev, 0, src, srcOff, rowBytes, nil); err != nil {
		return nil, s.gate.Fail(err, s.syncFailure)
	}
	if err := m.stream.Synchronize(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, err
	}
	s.mtpPos = start + n
	return nil, nil
}

// MTPDecodeCycle runs one greedy speculative cycle from the supplied anchor
// token, emitting at most limit accepted tokens. It is the serving-friendly
// form of the MTP loop: the caller keeps the anchor returned by the previous
// cycle, and the session retains the target checkpoint, draft KV, and pending
// hidden rows on device between cycles. The caller must have completed an MTP
// prompt with PrefillMTPStep(final=true), either fresh or restored from an MTP
// prefix snapshot. A cycle that fails needs a Reset before reuse.
func (s *Qwen4Session) MTPDecodeCycle(ctx context.Context, anchor int32, limit int) ([]int32, int, int, int32, error) {
	if err := s.checkLive(); err != nil {
		return nil, 0, 0, 0, err
	}
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, 0, 0, err
	}
	if s.gate.Closed() {
		return nil, 0, 0, 0, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if err := s.gate.Err(); err != nil {
		return nil, 0, 0, 0, err
	}
	if !s.mtpReady {
		return nil, 0, 0, 0, fmt.Errorf("gpu: MTP decode cycle requires a completed MTP prompt")
	}
	if limit <= 0 || limit > maxSpecDraft {
		return nil, 0, 0, 0, fmt.Errorf("gpu: invalid MTP draft cycle length %d", limit)
	}
	if anchor < 0 || int64(anchor) >= m.config.VocabSize {
		return nil, 0, 0, 0, fmt.Errorf("gpu: invalid MTP anchor token %d", anchor)
	}
	if s.mtpHasExpectedAnchor && anchor != s.mtpExpectedAnchor {
		return nil, 0, 0, 0, fmt.Errorf("gpu: MTP cycle anchor %d does not match expected anchor %d",
			anchor, s.mtpExpectedAnchor)
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, 0, 0, 0, err
	}
	s.mtpPrefixResume = false
	if !s.mtpDecodePrepared {
		if err := m.device.UploadFloats(s.mtpPendingDev, s.mtpPending); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, 0, 0, 0, err
		}
		if err := m.device.UploadFloats(s.mtpTargetDev, s.mtpTargetPending); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, 0, 0, 0, err
		}
		s.mtpDecodePrepared = true
	}
	start := time.Now()
	limit, adaptive, depthChosen := s.chooseMTPCycleLimitLocked(limit)
	emit, drafted, accepted, nextAnchor, err := s.mtpCycleLocked(ctx, anchor, limit, nil)
	if err != nil {
		return nil, drafted, accepted, 0, err
	}
	if adaptive {
		s.observeMTPCycleLocked(drafted, accepted, len(emit), limit, depthChosen, start)
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		// Cycle completed to a consistent boundary, but honour cancellation.
		return nil, drafted, accepted, 0, ctxErr
	}
	return append([]int32(nil), emit...), drafted, accepted, nextAnchor, nil
}

// resetMTPDepthLocked clears the session adaptive-depth controller so the next
// MTP prompt starts from the measured initial depth.
func (s *Qwen4Session) resetMTPDepthLocked() {
	s.mtpDepth = qwen4MTPDepth{}
	s.mtpDepthReady = false
}

// chooseMTPCycleLimitLocked selects the draft count for one MTP cycle from a
// caller-supplied ceiling. With MTPAdaptiveDepth disabled or a one-token
// ceiling, the ceiling is used directly. Otherwise the session-owned controller
// picks the depth and the cycle reports whether adaptive observation applies.
func (s *Qwen4Session) chooseMTPCycleLimitLocked(ceiling int) (limit int, adaptive bool, depth int) {
	if !s.model.opts.MTPAdaptiveDepth || ceiling <= 1 {
		return ceiling, false, 0
	}
	if !s.mtpDepthReady || ceiling > s.mtpDepth.max {
		s.mtpDepth = newQwen4MTPDepth(ceiling, s.position)
		s.mtpDepthReady = true
	}
	return s.mtpDepth.choose(ceiling), true, s.mtpDepth.depth
}

// observeMTPCycleLocked feeds one completed verification cycle to the adaptive
// depth controller. A chain clipped by the ceiling or remaining budget does not
// say whether the chosen depth pays, so it does not move the policy.
func (s *Qwen4Session) observeMTPCycleLocked(drafted, accepted, emitted, chosen, depth int, start time.Time) {
	if drafted <= 0 {
		return
	}
	truncated := drafted == chosen && chosen < depth
	s.mtpDepth.observeCycle(drafted, accepted, emitted, int64(time.Since(start)), truncated)
}

func b2i(value bool) int {
	if value {
		return 1
	}
	return 0
}

// mtpDraftChainLocked queues limit draft steps on the model stream without a
// host synchronization between steps. Step 0 uses the host mtpLastToken and the
// pending hidden row; later steps advance the draft state from the previous
// step's device argmax and draft hidden. Every proposed token is copied into
// mtpDraftTokens, and the checkpoint after step 0 is saved on the stream before
// the later steps advance the draft state. One event wait and one token
// download finish the chain. With EnableGraph the draft step is captured once
// and replayed per token through the device token and position slots.
func (s *Qwen4Session) mtpDraftChainLocked(limit int) ([]int32, *qwen4MTPCheckpoint, error) {
	m := s.model
	if limit <= 0 || limit > maxSpecDraft {
		return nil, nil, fmt.Errorf("gpu: invalid MTP draft chain length %d", limit)
	}
	if s.gate.Closed() {
		return nil, nil, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if err := s.gate.Err(); err != nil {
		return nil, nil, err
	}
	pos := s.mtpPos
	token := s.mtpLastToken
	if token < 0 || int64(token) >= m.config.VocabSize || pos < 0 || pos >= s.capacity {
		return nil, nil, fmt.Errorf("gpu: invalid MTP token %d or position %d", token, pos)
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, nil, err
	}
	if s.mtpPlan == nil {
		plan, err := m.buildMTPPlan(&qwen4PlanBuildContext{}, s)
		if err != nil {
			return nil, nil, err
		}
		s.mtpPlan = plan
		s.mtpNextn = make([]float32, m.width.hc)
	}
	if s.graphPolicy.Enabled() {
		if err := s.ensureMTPGraphLocked(); err != nil {
			return nil, nil, err
		}
	}
	if s.mtpGraph != nil {
		drafts, base, used, err := s.mtpDraftChainGraphLocked(limit, pos, token)
		if err != nil {
			return nil, nil, err
		}
		if used {
			return drafts, base, nil
		}
	}
	if s.mtpChainPlan == nil {
		plan, err := m.buildMTPChainPlan(&qwen4PlanBuildContext{}, s)
		if err != nil {
			return nil, nil, err
		}
		s.mtpChainPlan = plan
	}
	return s.mtpDraftChainDirectLocked(limit, pos, token)
}

// ensureMTPGraphLocked builds and captures the draft-step graph on the first
// MTP draft chain when graph replay is enabled. Capture failure falls back to
// the plain draft plans without failing the request.
func (s *Qwen4Session) ensureMTPGraphLocked() error {
	if s.mtpGraphTried || !s.graphPolicy.Enabled() {
		return nil
	}
	s.mtpGraphTried = true
	if s.dyn == nil {
		return nil
	}
	plan, err := s.model.buildMTPGraphPlan(&qwen4PlanBuildContext{}, s)
	if err != nil {
		return err
	}
	graph, captureErr := plan.CaptureGraph(s.model.stream, s.dyn, true)
	if captureErr != nil {
		if closeErr := plan.Close(); closeErr != nil {
			return errors.Join(captureErr, closeErr)
		}
		return nil
	}
	s.mtpGraphPlan, s.mtpGraph = plan, graph
	return nil
}

// retireMTPGraphLocked closes the draft graph and its plan after a failed
// replay and synchronizes the stream before the direct fallback runs.
func (s *Qwen4Session) retireMTPGraphLocked() error {
	var err error
	if s.mtpGraph != nil {
		err = errors.Join(err, s.mtpGraph.Close())
		s.mtpGraph = nil
	}
	if s.mtpGraphPlan != nil {
		err = errors.Join(err, s.mtpGraphPlan.Close())
		s.mtpGraphPlan = nil
	}
	return errors.Join(err, s.model.stream.Synchronize())
}

// mtpDraftChainDirectLocked queues the draft chain through the plain per-step
// plans. It is the fallback when graph capture or replay is unavailable.
func (s *Qwen4Session) mtpDraftChainDirectLocked(limit, pos int, token int32) ([]int32, *qwen4MTPCheckpoint, error) {
	m := s.model
	fail := func(err error) ([]int32, *qwen4MTPCheckpoint, error) {
		return nil, nil, s.gate.Fail(err, s.syncFailure)
	}
	rowBytes := uint64(m.width.hc) * 4
	if err := m.device.CopyBuffer(m.stream, s.mtpSrc, 0, s.mtpPendingDev, 0, rowBytes, nil); err != nil {
		return fail(err)
	}
	if err := s.mtpPlan.Execute(m.stream, token, uint32(pos), true, nil); err != nil {
		return fail(err)
	}
	var step0Event *hip.Event
	if limit == 1 {
		step0Event = m.event
	}
	if err := m.device.CopyBuffer(m.stream, s.mtpDraftTokens, 0, s.mtpArgmax, 0, 4, step0Event); err != nil {
		return fail(err)
	}
	if limit > 1 {
		if err := m.device.CopyBuffer(m.stream, s.mtpTokenIn, 0, s.mtpArgmax, 0, 4, nil); err != nil {
			return fail(err)
		}
	}
	s.mtpPos = pos + 1
	base, err := s.saveMTPCheckpointLocked()
	if err != nil {
		return nil, nil, err
	}
	draftPos := s.mtpPos
	for k := 1; k < limit; k++ {
		if err := m.device.CopyBuffer(m.stream, s.mtpSrc, 0, m.act.hNextnOut, 0, rowBytes, nil); err != nil {
			return fail(err)
		}
		if err := s.mtpChainPlan.Execute(m.stream, 0, uint32(draftPos), true, nil); err != nil {
			return fail(err)
		}
		next := k+1 < limit
		if next {
			if err := m.device.CopyBuffer(m.stream, s.mtpTokenIn, 0, s.mtpArgmax, 0, 4, nil); err != nil {
				return fail(err)
			}
		}
		var copyEvent *hip.Event
		if !next {
			copyEvent = m.event
		}
		if err := m.device.CopyBuffer(m.stream, s.mtpDraftTokens, uint64(k)*4,
			s.mtpArgmax, 0, 4, copyEvent); err != nil {
			return fail(err)
		}
		draftPos++
	}
	if err := m.event.Wait(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, nil, err
	}
	s.mtpPos = draftPos
	return s.finishMTPDraftChainLocked(limit, base)
}

// mtpDraftChainGraphLocked replays the captured draft step for every token in
// the chain. The graph reads the token and position from s.dyn, its trailing
// advance op increments the position, and each step's argmax is copied into the
// token slot and the per-step token array on the stream. used is false only
// when the first launch failed before submission and the graph was retired for
// the direct fallback.
func (s *Qwen4Session) mtpDraftChainGraphLocked(limit, pos int, token int32) ([]int32, *qwen4MTPCheckpoint, bool, error) {
	m := s.model
	rowBytes := uint64(m.width.hc) * 4
	if err := m.device.CopyBuffer(m.stream, s.mtpSrc, 0, s.mtpPendingDev, 0, rowBytes, nil); err != nil {
		return nil, nil, false, s.gate.Fail(err, s.syncFailure)
	}
	if err := m.device.SetDynamic(m.stream, s.dyn, token, uint32(pos)); err != nil {
		if retireErr := s.retireMTPGraphLocked(); retireErr != nil {
			return nil, nil, false, s.gate.Fail(errors.Join(err, retireErr), s.syncFailure)
		}
		return nil, nil, false, nil
	}
	var base *qwen4MTPCheckpoint
	for k := 0; k < limit; k++ {
		if k > 0 {
			if err := m.device.CopyBuffer(m.stream, s.mtpSrc, 0, m.act.hNextnOut, 0, rowBytes, nil); err != nil {
				return nil, nil, false, s.gate.Fail(err, s.syncFailure)
			}
		}
		if err := s.mtpGraph.Replay(m.stream, nil); err != nil {
			if k == 0 {
				if retireErr := s.retireMTPGraphLocked(); retireErr != nil {
					return nil, nil, false, s.gate.Fail(errors.Join(err, retireErr), s.syncFailure)
				}
				return nil, nil, false, nil
			}
			return nil, nil, false, s.gate.Fail(err, s.syncFailure)
		}
		next := k+1 < limit
		if next {
			if err := m.device.CopyBuffer(m.stream, s.dyn, 0, s.mtpArgmax, 0, 4, nil); err != nil {
				return nil, nil, false, s.gate.Fail(err, s.syncFailure)
			}
		}
		var copyEvent *hip.Event
		if !next {
			copyEvent = m.event
		}
		if err := m.device.CopyBuffer(m.stream, s.mtpDraftTokens, uint64(k)*4,
			s.mtpArgmax, 0, 4, copyEvent); err != nil {
			return nil, nil, false, s.gate.Fail(err, s.syncFailure)
		}
		if k == 0 {
			s.mtpPos = pos + 1
			var err error
			base, err = s.saveMTPCheckpointLocked()
			if err != nil {
				return nil, nil, false, err
			}
		}
	}
	if err := m.event.Wait(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, nil, false, err
	}
	s.mtpPos = pos + limit
	drafts, _, err := s.finishMTPDraftChainLocked(limit, base)
	if err != nil {
		return nil, nil, false, err
	}
	return drafts, base, true, nil
}

// finishMTPDraftChainLocked downloads and validates the chained draft tokens.
func (s *Qwen4Session) finishMTPDraftChainLocked(limit int, base *qwen4MTPCheckpoint) ([]int32, *qwen4MTPCheckpoint, error) {
	drafts := make([]int32, limit)
	if err := s.model.device.DownloadInt32At(drafts, s.mtpDraftTokens, 0); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, nil, err
	}
	for _, tok := range drafts {
		if tok < 0 || int64(tok) >= s.model.config.VocabSize {
			return nil, nil, s.gate.Fail(fmt.Errorf("gpu: MTP draft argmax %d out of range", tok), s.syncFailure)
		}
	}
	return drafts, base, nil
}

// mtpDraftLocked proposes up to max tokens from the current draft state.
func (s *Qwen4Session) mtpDraftLocked(max int) ([]int32, error) {
	if max <= 0 {
		return nil, nil
	}
	token := s.mtpLastToken
	pos := s.mtpPos
	h := append([]float32(nil), s.mtpPending...)
	drafts := make([]int32, 0, max)
	for len(drafts) < max {
		logits, nextn, err := s.mtpStepLocked(token, pos, h, true)
		if err != nil {
			return nil, err
		}
		tok := engine.Argmax(logits)
		drafts = append(drafts, tok)
		copy(h, nextn)
		token = tok
		pos++
	}
	s.mtpPos = pos
	s.mtpLastToken = token
	copy(s.mtpPending, h)
	return drafts, nil
}

// MTPDraft proposes up to max tokens from the current draft state.
func (s *Qwen4Session) MTPDraft(max int) ([]int32, error) {
	if err := s.checkLive(); err != nil {
		return nil, err
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.mtpDraftLocked(max)
}

// prefillLogitsNextnLocked processes tokens and returns each row's target
// argmax plus per-op timings. The target hidden states stay in hNextnBatch for
// the draft rebuild, so only one int32 per row crosses to the host.
func (s *Qwen4Session) prefillLogitsNextnLocked(tokens []int32, profile bool) ([]int32, []hip.OpTime, error) {
	m := s.model
	if err := s.checkTokens(tokens); err != nil {
		return nil, nil, err
	}
	if s.verifyArgmax == nil {
		return nil, nil, fmt.Errorf("gpu: qwen4exp session has no verify argmax buffer")
	}
	var ops []hip.OpTime
	out := make([]int32, len(tokens))
	for i := 0; i < len(tokens); {
		n := min(m.prefillRows, maxSpecDraft, len(tokens)-i)
		if n == 1 {
			if _, err := s.runStep(tokens[i], s.plan, true, profile); err != nil {
				return nil, nil, err
			}
			if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, nil, err
			}
			out[i] = engine.Argmax(s.logits)
			// The decode plan writes the trunk residual to act.hNextn, not the
			// batch buffer; copy it so the rebuild can index hNextnBatch.
			if err := m.device.CopyBuffer(m.stream, m.prefill.hNextnBatch, 0, m.act.hNextn, 0,
				uint64(m.width.hc)*4, nil); err != nil {
				return nil, nil, s.gate.Fail(err, s.syncFailure)
			}
			i++
			continue
		}
		chunkOps, err := s.runChunk(tokens[i:i+n], prefillAllLogits, true, profile, 0)
		if err != nil {
			return nil, nil, err
		}
		if profile {
			ops = append(ops, chunkOps...)
		}
		rowTokens := make([]int32, n)
		if err := m.device.DownloadInt32At(rowTokens, s.verifyArgmax, 0); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, nil, err
		}
		copy(out[i:], rowTokens)
		i += n
	}
	return out, ops, nil
}

type qwen4MTPCheckpoint struct {
	pos           int
	pending       []float32
	targetPending []float32
	lastToken     int32
}

func (s *Qwen4Session) saveMTPCheckpointLocked() (*qwen4MTPCheckpoint, error) {
	block := int(s.model.config.BlockCount)
	buf := s.idxTail[block]
	if buf == nil || s.mtpDraftTail == nil {
		return nil, fmt.Errorf("gpu: qwen4exp has no MTP indexer state")
	}
	if err := s.model.device.CopyBuffer(s.model.stream, s.mtpDraftTail, 0, buf, 0, buf.Bytes(), nil); err != nil {
		return nil, s.gate.Fail(err, s.syncFailure)
	}
	return &qwen4MTPCheckpoint{
		pos:           s.mtpPos,
		pending:       append([]float32(nil), s.mtpPending...),
		targetPending: append([]float32(nil), s.mtpTargetPending...),
		lastToken:     s.mtpLastToken,
	}, nil
}

func (s *Qwen4Session) restoreMTPCheckpointLocked(cp *qwen4MTPCheckpoint) error {
	block := int(s.model.config.BlockCount)
	buf := s.idxTail[block]
	if buf == nil || s.mtpDraftTail == nil {
		return fmt.Errorf("gpu: qwen4exp has no MTP indexer state")
	}
	if err := s.model.device.CopyBuffer(s.model.stream, buf, 0, s.mtpDraftTail, 0, buf.Bytes(), nil); err != nil {
		return s.gate.Fail(err, s.syncFailure)
	}
	s.mtpPos = cp.pos
	copy(s.mtpPending, cp.pending)
	copy(s.mtpTargetPending, cp.targetPending)
	s.mtpLastToken = cp.lastToken
	return nil
}

// ensureMTPTargetCheckpointLocked allocates the device copy of the target's
// non-paged sequence state and builds the save and restore plans. The copied
// parts are exactly the ones the host snapshot serializes, so a speculative
// rollback keeps the same state while replacing a ~93 MiB host round trip with
// device copies on the model stream.
func (s *Qwen4Session) ensureMTPTargetCheckpointLocked() error {
	if s.mtpCkpt != nil && s.mtpSavePlan != nil && s.mtpRestorePlan != nil {
		return nil
	}
	m := s.model
	// Clean any defensive partial leftovers before rebuilding from scratch.
	if s.mtpSavePlan != nil || s.mtpRestorePlan != nil || s.mtpCkpt != nil {
		ckpt, save, restore := s.mtpCkpt, s.mtpSavePlan, s.mtpRestorePlan
		s.mtpCkpt, s.mtpSavePlan, s.mtpRestorePlan = nil, nil, nil
		if cleanErr := s.cleanupLocalMTPCheckpoint(ckpt, save, restore); cleanErr != nil {
			return cleanErr
		}
	}
	var bytes uint64
	for _, p := range s.stateParts {
		if p.buf == nil {
			continue
		}
		if bytes > math.MaxUint64-p.buf.Bytes() {
			return fmt.Errorf("gpu: qwen4exp MTP checkpoint size overflows")
		}
		bytes += p.buf.Bytes()
	}
	if bytes == 0 {
		return nil
	}
	if s.codec != nil {
		want, _ := qwen4MTPStateBytes(s.codec.Parts())
		if bytes != want {
			return fmt.Errorf("gpu: qwen4exp MTP checkpoint state bytes %d do not match snapshot codec %d",
				bytes, want)
		}
	}
	newPlan := m.device.NewPlan
	if s.mtpCkptPlanHook != nil {
		newPlan = s.mtpCkptPlanHook
	}
	// Build everything into locals and only commit to session fields once every
	// allocation and plan operation succeeded. Any failure releases all partial
	// resources immediately so a later call retries from a clean slate.
	ckptBuf, err := s.alloc(bytes)
	if err != nil {
		return err
	}
	save, err := newPlan()
	if err != nil {
		return errors.Join(err, s.cleanupLocalMTPCheckpoint(ckptBuf, nil, nil))
	}
	restore, err := newPlan()
	if err != nil {
		return errors.Join(err, s.cleanupLocalMTPCheckpoint(ckptBuf, save, nil))
	}
	var off uint64
	for _, p := range s.stateParts {
		if p.buf == nil {
			continue
		}
		n := int64(p.buf.Bytes() / 4)
		if addErr := errors.Join(
			save.AddCopyAt(ckptBuf, off, p.buf, 0, n),
			restore.AddCopyAt(p.buf, 0, ckptBuf, off, n),
		); addErr != nil {
			return fmt.Errorf("gpu: qwen4exp MTP checkpoint plan: %w",
				errors.Join(addErr, s.cleanupLocalMTPCheckpoint(ckptBuf, save, restore)))
		}
		off += p.buf.Bytes()
	}
	s.mtpCkpt, s.mtpSavePlan, s.mtpRestorePlan = ckptBuf, save, restore
	return nil
}

// cleanupLocalMTPCheckpoint closes partially built checkpoint plans and the
// checkpoint buffer on failure and removes the closed buffer from s.buffers so
// session teardown does not revisit it. Returns joined cleanup errors.
func (s *Qwen4Session) cleanupLocalMTPCheckpoint(buf *hip.Buffer, plans ...*hip.Plan) error {
	var errs []error
	for _, p := range plans {
		if p != nil {
			errs = append(errs, p.Close())
		}
	}
	if buf != nil {
		errs = append(errs, buf.Close())
		for i, b := range s.buffers {
			if b == buf {
				s.buffers = append(s.buffers[:i], s.buffers[i+1:]...)
				break
			}
		}
	}
	return errors.Join(errs...)
}

// saveMTPTargetCheckpointLocked records the target's non-paged state before a
// speculative verify. The device copies are ordered on the model stream ahead of
// the verify, so no host synchronization is needed.
func (s *Qwen4Session) saveMTPTargetCheckpointLocked() error {
	if err := s.ensureMTPTargetCheckpointLocked(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return err
	}
	if s.mtpSavePlan != nil {
		if err := s.mtpSavePlan.Execute(s.model.stream, 0, uint32(s.position), false, nil); err != nil {
			return s.gate.Fail(err, s.syncFailure)
		}
	}
	s.mtpCkptPLE = append(s.mtpCkptPLE[:0], s.plePrev...)
	s.mtpCkptPos, s.mtpCkptMTPPos = s.position, s.mtpPos
	return nil
}

// restoreMTPTargetCheckpointLocked rolls the target's non-paged state back to
// the checkpoint. The paged KV and indexer pools are append-only; restoring the
// position makes the replay overwrite the live prefix and leaves the rejected
// tail unread, exactly as the host snapshot did.
func (s *Qwen4Session) restoreMTPTargetCheckpointLocked() error {
	if s.mtpRestorePlan == nil || s.mtpCkpt == nil {
		return fmt.Errorf("gpu: qwen4exp has no MTP target checkpoint")
	}
	if err := s.mtpRestorePlan.Execute(s.model.stream, 0, uint32(s.mtpCkptPos), false, nil); err != nil {
		return s.gate.Fail(err, s.syncFailure)
	}
	copy(s.plePrev, s.mtpCkptPLE)
	s.position, s.mtpPos = s.mtpCkptPos, s.mtpCkptMTPPos
	s.gate.Clear()
	return nil
}

// MTPDecode generates n greedy tokens with MTP speculation. It returns the
// emitted tokens plus the number of proposed and accepted draft tokens.
func (s *Qwen4Session) MTPDecode(prompt []int32, n, maxDraft int) ([]int32, int, int, error) {
	if err := s.checkLive(); err != nil {
		return nil, 0, 0, err
	}
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if maxDraft <= 0 {
		maxDraft = 1
	}
	if err := s.reset(); err != nil {
		return nil, 0, 0, err
	}
	logits, err := s.prefillMTPLocked(prompt)
	if err != nil {
		return nil, 0, 0, err
	}
	return s.mtpDecodeLocked(logits, n, maxDraft)
}

// MTPDecodeTimed is MTPDecode with separate prefill and decode durations.
func (s *Qwen4Session) MTPDecodeTimed(prompt []int32, n, maxDraft int) ([]int32, int, int, time.Duration, time.Duration, error) {
	if err := s.checkLive(); err != nil {
		return nil, 0, 0, 0, 0, err
	}
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if maxDraft <= 0 {
		maxDraft = 1
	}
	if err := s.reset(); err != nil {
		return nil, 0, 0, 0, 0, err
	}
	start := time.Now()
	logits, err := s.prefillMTPLocked(prompt)
	prefill := time.Since(start)
	if err != nil {
		return nil, 0, 0, prefill, 0, err
	}
	start = time.Now()
	out, drafted, accepted, err := s.mtpDecodeLocked(logits, n, maxDraft)
	return out, drafted, accepted, prefill, time.Since(start), err
}

// MTPDecodeEmit is MTPDecode with per-token delivery and context checks. It
// resets the session, prefills the prompt with its MTP draft KV, and runs the
// same greedy speculative loop. emit receives every accepted token in order;
// returning stop=true ends the loop after that token and a non-nil error aborts
// it. The returned drafted and accepted counts cover the completed verification
// cycles. State after an early stop is valid only until the next Reset.
func (s *Qwen4Session) MTPDecodeEmit(ctx context.Context, prompt []int32, n, maxDraft int,
	emit func(int32) (bool, error)) (drafted, accepted int, prefill, decode time.Duration, err error) {
	if err = s.checkLive(); err != nil {
		return 0, 0, 0, 0, err
	}
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if ctx == nil {
		ctx = context.Background()
	}
	if maxDraft <= 0 {
		maxDraft = 1
	}
	if err := ctx.Err(); err != nil {
		return 0, 0, 0, 0, err
	}
	if err := s.reset(); err != nil {
		return 0, 0, 0, 0, err
	}
	start := time.Now()
	logits, err := s.prefillMTPLocked(prompt)
	prefill = time.Since(start)
	if err != nil {
		return 0, 0, prefill, 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, 0, prefill, 0, err
	}
	start = time.Now()
	_, drafted, accepted, err = s.mtpDecodeRunLocked(ctx, logits, n, maxDraft, emit)
	decode = time.Since(start)
	return drafted, accepted, prefill, decode, err
}

func (s *Qwen4Session) mtpDecodeLocked(logits []float32, n, maxDraft int) ([]int32, int, int, error) {
	out, drafted, accepted, err := s.mtpDecodeRunLocked(context.Background(), logits, n, maxDraft, nil)
	if err != nil {
		return nil, drafted, accepted, err
	}
	return out, drafted, accepted, nil
}

type qwen4MTPProfile struct {
	enabled                                        bool
	tSnap, tDraft, tTargetSnap, tVerify, tRestore  time.Duration
	tRebuild                                       time.Duration
	profiledVerify, profiledDraft, profiledRebuild bool
}

// mtpCycleLocked proposes limit drafts, verifies them against the target,
// rolls back and replays on a partial acceptance, and rebuilds the draft KV
// for the emitted rows. emit contains the accepted tokens plus the correction
// token; nextAnchor is the target's greedy token after the emitted band. The
// caller must have uploaded the pending device rows.
func (s *Qwen4Session) mtpCycleLocked(ctx context.Context, anchor int32, limit int,
	prof *qwen4MTPProfile) (emit []int32, drafted, accepted int, nextAnchor int32, err error) {
	m := s.model
	if prof == nil {
		prof = &qwen4MTPProfile{}
	}
	profile := prof.enabled
	if err := ctx.Err(); err != nil {
		return nil, 0, 0, 0, err
	}
	ts := time.Now()
	var drafts []int32
	var base *qwen4MTPCheckpoint
	if profile {
		firstToken, err := s.mtpStepDraftTokenLocked(s.mtpLastToken, s.mtpPos, s.mtpPendingDev, 0)
		if err != nil {
			return nil, 0, 0, 0, err
		}
		drafts = make([]int32, 1, limit)
		drafts[0] = firstToken
		token := drafts[0]
		// Checkpoint after the first step: its draft KV at the last committed
		// position is reused by the rebuild, so only the emitted rows are built.
		base, err = s.saveMTPCheckpointLocked()
		if err != nil {
			return nil, 0, 0, 0, err
		}
		draftPos := s.mtpPos
		for len(drafts) < limit {
			draftProfile := !prof.profiledDraft && len(drafts) == 1
			if draftProfile {
				prof.profiledDraft = true
			}
			tok, draftOps, err := s.mtpStepDraftTokenRunLocked(token, draftPos, m.act.hNextnOut, 0, draftProfile)
			if err != nil {
				return nil, 0, 0, 0, err
			}
			if draftProfile {
				printQwen4MTPProfile(os.Stderr, s, "draft", 1, draftOps, s.mtpPlan)
			}
			drafts = append(drafts, tok)
			token = tok
			draftPos++
		}
	} else {
		drafts, base, err = s.mtpDraftChainLocked(limit)
		if err != nil {
			return nil, 0, 0, 0, err
		}
	}
	prof.tDraft += time.Since(ts)
	// Safe cancellation point: draft KV advanced only draft positions; target
	// non-paged/KV state has not been modified by verify yet. Mark mtpReady false
	// so a partially advanced draft chain cannot be reused without fresh prompt
	// preparation, and skip verify/restore/rebuild entirely.
	if err := ctx.Err(); err != nil {
		s.mtpReady = false
		return nil, 0, 0, 0, err
	}
	ts = time.Now()
	if err := s.saveMTPTargetCheckpointLocked(); err != nil {
		return nil, 0, 0, 0, err
	}
	prof.tTargetSnap += time.Since(ts)
	ts = time.Now()
	candTokens, verifyOps, err := s.prefillLogitsNextnLocked(drafts, profile && !prof.profiledVerify)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	if len(verifyOps) != 0 {
		prof.profiledVerify = true
		printQwen4VerifyProfile(os.Stderr, s, len(drafts), verifyOps,
			s.plans.Production().Get(prefillPlanKey{Mode: prefillAllLogits, Slot: 0, Rows: len(drafts)}))
	}
	prof.tVerify += time.Since(ts)
	a, correction := 0, int32(-1)
	for i := range drafts {
		want := anchor
		if i > 0 {
			want = candTokens[i-1]
		}
		if want == drafts[i] {
			a++
			continue
		}
		correction = want
		break
	}
	if a == len(drafts) {
		emit = drafts
		nextAnchor = candTokens[len(candTokens)-1]
	} else {
		ts = time.Now()
		if err := s.restoreMTPTargetCheckpointLocked(); err != nil {
			return nil, 0, 0, 0, err
		}
		prof.tRestore += time.Since(ts)
		replay := append(append([]int32(nil), drafts[:a]...), correction)
		replayTokens, _, err := s.prefillLogitsNextnLocked(replay, false)
		if err != nil {
			return nil, 0, 0, 0, err
		}
		nextAnchor = replayTokens[len(replayTokens)-1]
		emit = replay
	}
	ts = time.Now()
	if err := s.restoreMTPCheckpointLocked(base); err != nil {
		return nil, 0, 0, 0, err
	}
	// Rebuild the draft KV for the emitted rows from the target hidden rows
	// that the verify (or replay) left on the device with the batched K/V-only
	// draft plan: the first row uses the pending hidden captured before the
	// verify and later rows use row j-1. One batched submission replaces a
	// full draft-block run and host wait per emitted token.
	rowBytes := uint64(m.width.hc) * 4
	if err := m.device.UploadInt32(m.prefill.tokens, emit); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, 0, 0, 0, err
	}
	if err := m.device.CopyBuffer(m.stream, m.prefill.mtpSource, 0, s.mtpTargetDev, 0, rowBytes, nil); err != nil {
		return nil, 0, 0, 0, s.gate.Fail(err, s.syncFailure)
	}
	for j := 1; j < len(emit); j++ {
		if err := m.device.CopyBuffer(m.stream, m.prefill.mtpSource, uint64(j)*rowBytes,
			m.prefill.hNextnBatch, uint64(j-1)*rowBytes, rowBytes, nil); err != nil {
			return nil, 0, 0, 0, s.gate.Fail(err, s.syncFailure)
		}
	}
	lastOff := uint64(len(emit)-1) * rowBytes
	// The next draft step starts at the last emitted token's position and
	// consumes that token with the target hidden of the token before it. For
	// a one-token band that predecessor hidden is the old targetPending; for
	// longer bands it is the penultimate emitted row. targetPending advances to
	// the last emitted hidden row for the next rebuild's first draft row.
	pendingSrc := m.prefill.hNextnBatch
	pendingOff := lastOff
	if len(emit) == 1 {
		pendingSrc = s.mtpTargetDev
		pendingOff = 0
	} else {
		pendingOff = uint64(len(emit)-2) * rowBytes
	}
	if err := errors.Join(
		m.device.CopyBuffer(m.stream, s.mtpPendingDev, 0, pendingSrc, pendingOff, rowBytes, nil),
		m.device.CopyBuffer(m.stream, s.mtpTargetDev, 0, m.prefill.hNextnBatch, lastOff, rowBytes, nil),
	); err != nil {
		return nil, 0, 0, 0, s.gate.Fail(err, s.syncFailure)
	}
	rebuild, err := s.mtpPrefillPlan(len(emit))
	if err != nil {
		return nil, 0, 0, 0, err
	}
	if profile && !prof.profiledRebuild {
		prof.profiledRebuild = true
		rebuildOps, err := rebuild.ExecuteProfiled(m.stream, 0, uint32(base.pos), false, m.event)
		if err != nil {
			return nil, 0, 0, 0, s.gate.Fail(err, s.syncFailure)
		}
		if err := m.event.Wait(); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, 0, 0, 0, err
		}
		printQwen4MTPProfile(os.Stderr, s, "rebuild", len(emit), rebuildOps, rebuild)
	} else if err := rebuild.Execute(m.stream, 0, uint32(base.pos), false, m.event); err != nil {
		return nil, 0, 0, 0, s.gate.Fail(err, s.syncFailure)
	} else if err := m.event.Wait(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, 0, 0, 0, err
	}
	s.mtpPos = base.pos + len(emit) - 1
	s.mtpLastToken = emit[len(emit)-1]
	s.mtpExpectedAnchor = nextAnchor
	s.mtpHasExpectedAnchor = true
	prof.tRebuild += time.Since(ts)
	return emit, len(drafts), a, nextAnchor, nil
}

func (s *Qwen4Session) mtpDecodeRunLocked(ctx context.Context, logits []float32, n, maxDraft int,
	onToken func(int32) (bool, error)) ([]int32, int, int, error) {
	m := s.model
	out := make([]int32, 0, n)
	drafted, accepted := 0, 0
	if err := s.ensureMTPBuffersLocked(); err != nil {
		return nil, 0, 0, err
	}
	// Seed the device draft-start rows from the prefill result. Each cycle keeps
	// them current on the device; only the public MTPDraft path needs the host
	// copies, which the final download refreshes.
	if !s.mtpDecodePrepared {
		if err := m.device.UploadFloats(s.mtpPendingDev, s.mtpPending); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, 0, 0, err
		}
		if err := m.device.UploadFloats(s.mtpTargetDev, s.mtpTargetPending); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, 0, 0, err
		}
		s.mtpDecodePrepared = true
	}
	prof := &qwen4MTPProfile{enabled: m.opts.Tuning.MTP.Profile}
	anchor := engine.Argmax(logits)
	for len(out) < n {
		cycleStart := time.Now()
		if err := ctx.Err(); err != nil {
			return out, drafted, accepted, err
		}
		remaining := n - len(out)
		ceiling := min(maxDraft, remaining)
		limit, adaptive, depthChosen := s.chooseMTPCycleLimitLocked(ceiling)
		emit, cycleDrafted, cycleAccepted, nextAnchor, err := s.mtpCycleLocked(ctx, anchor, limit, prof)
		if err != nil {
			return out, drafted, accepted, err
		}
		out = append(out, emit...)
		drafted += cycleDrafted
		accepted += cycleAccepted
		anchor = nextAnchor
		if adaptive {
			// A chain clipped by the remaining budget does not say whether the
			// next depth pays; only a full, depth-limited chain supplies a
			// sample. The cycle wall time includes the verify-row attention
			// cost at the current context.
			s.observeMTPCycleLocked(cycleDrafted, cycleAccepted, len(emit), limit, depthChosen, cycleStart)
		}
		// Safe cancellation point after a fully committed/rebuilt cycle: all
		// tokens in out are consistent with device state, and no further cycle
		// or user callback runs after ctx cancellation.
		if err := ctx.Err(); err != nil {
			return out, drafted, accepted, err
		}
		if onToken != nil {
			for _, tok := range emit {
				posBefore, seqBefore := s.position, s.stateSeq
				// Release stepMu around the user callback so read-only reentrant
				// calls (Position, SnapshotState) or even session Close do not
				// self-deadlock. The inner closure's defer re-locks stepMu even if
				// onToken panics, keeping the outer defer unlock balanced.
				stop, cbErr := func() (bool, error) {
					m.stepMu.Unlock()
					defer m.stepMu.Lock()
					return onToken(tok)
				}()
				if s.gate.Closed() {
					return out, drafted, accepted, errors.New("gpu: qwen4exp session closed during MTP token callback")
				}
				if err := s.gate.Err(); err != nil {
					return out, drafted, accepted, err
				}
				if s.stateSeq != seqBefore || s.position != posBefore {
					// Callback reset/restored/moved the session; abort the loop
					// with an explicit error and forbid reusing MTP draft state
					// without a fresh prompt (never record a failure for a user reset).
					s.mtpReady = false
					return out, drafted, accepted, errors.New("gpu: qwen4exp session state reset or position changed during MTP token callback")
				}
				if cbErr != nil {
					return out, drafted, accepted, cbErr
				}
				if stop {
					return out, drafted, accepted, nil
				}
			}
		}
	}
	if err := errors.Join(
		m.device.DownloadFloats(s.mtpPending, s.mtpPendingDev),
		m.device.DownloadFloats(s.mtpTargetPending, s.mtpTargetDev),
	); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, drafted, accepted, err
	}
	if prof.enabled {
		fmt.Fprintf(os.Stderr, "mtp-profile snap=%v draft=%v target_snap=%v verify=%v restore=%v rebuild=%v\n",
			prof.tSnap, prof.tDraft, prof.tTargetSnap, prof.tVerify, prof.tRestore, prof.tRebuild)
	}
	return out[:n], drafted, accepted, nil
}
