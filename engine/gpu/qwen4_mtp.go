//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// PrefillMTP processes the prompt, builds the MTP draft KV for positions
// 0..N-2 from the target hidden states, and leaves the session ready to draft
// from the last prompt token. It runs the target with the full last-layer FFN
// so every row has a complete trunk residual.
func (s *Qwen4Session) PrefillMTP(tokens []int32, maxDraft int) ([]float32, error) {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.prefillMTPLocked(tokens, maxDraft)
}

// prefillMTPLocked is PrefillMTP under the model lock.
func (s *Qwen4Session) prefillMTPLocked(tokens []int32, maxDraft int) ([]float32, error) {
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
	hc := int(m.width.hc)
	s.mtpPending = make([]float32, hc)
	s.mtpTargetPending = make([]float32, hc)
	needed := len(tokens) - 1
	built := 0
	rows := make([]float32, m.prefillRows*hc)
	for start := 0; start < len(tokens); start += m.prefillRows {
		n := min(m.prefillRows, len(tokens)-start)
		final := start+n == len(tokens)
		if _, err := s.runChunk(tokens[start:start+n], prefillLastLogitFullFFN, final, false, 0); err != nil {
			return nil, err
		}
		batch := rows[:n*hc]
		if err := m.device.DownloadFloats(batch, m.prefill.hNextnBatch); err != nil {
			s.failed = err
			return nil, err
		}
		for j := 0; j < n && built < needed; j++ {
			p := start + j
			if _, _, err := s.mtpStepLocked(tokens[p], p, s.mtpPending, false); err != nil {
				return nil, err
			}
			copy(s.mtpPending, batch[j*hc:(j+1)*hc])
			built++
		}
		if final {
			copy(s.mtpTargetPending, batch[(n-1)*hc:])
		}
	}
	if built != needed {
		return nil, fmt.Errorf("gpu: MTP prefill built %d of %d positions", built, needed)
	}
	if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
		s.failed = err
		return nil, err
	}
	s.mtpPos = needed
	s.mtpLastToken = tokens[len(tokens)-1]
	return s.logits, nil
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
		tok := argmaxFloat32(logits)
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
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.mtpDraftLocked(max)
}

func argmaxFloat32(values []float32) int32 {
	best := 0
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	return int32(best)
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
				s.failed = err
				return nil, nil, err
			}
			out[i] = argmaxFloat32(s.logits)
			// The decode plan writes the trunk residual to act.hNextn, not the
			// batch buffer; copy it so the rebuild can index hNextnBatch.
			if err := m.device.CopyBuffer(m.stream, m.prefill.hNextnBatch, 0, m.act.hNextn, 0,
				uint64(m.width.hc)*4, nil); err != nil {
				s.failed = errors.Join(err, m.stream.Synchronize())
				return nil, nil, s.failed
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
			s.failed = err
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
	tail          []byte
}

func (s *Qwen4Session) saveMTPCheckpointLocked() (*qwen4MTPCheckpoint, error) {
	block := int(s.model.config.BlockCount)
	buf := s.idxTail[block]
	if buf == nil {
		return nil, fmt.Errorf("gpu: qwen4exp has no MTP indexer state")
	}
	tail := make([]byte, buf.Bytes())
	if err := s.model.device.Download(tail, buf); err != nil {
		s.failed = err
		return nil, err
	}
	return &qwen4MTPCheckpoint{
		pos:           s.mtpPos,
		pending:       append([]float32(nil), s.mtpPending...),
		targetPending: append([]float32(nil), s.mtpTargetPending...),
		lastToken:     s.mtpLastToken,
		tail:          tail,
	}, nil
}

func (s *Qwen4Session) restoreMTPCheckpointLocked(cp *qwen4MTPCheckpoint) error {
	block := int(s.model.config.BlockCount)
	if err := s.model.device.Upload(s.idxTail[block], cp.tail); err != nil {
		s.failed = err
		return err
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
func (s *Qwen4Session) ensureMTPTargetCheckpointLocked() (err error) {
	if s.mtpCkpt != nil {
		return nil
	}
	m := s.model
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
	if s.mtpCkpt, err = s.alloc(bytes); err != nil {
		return err
	}
	save, err := m.device.NewPlan()
	if err != nil {
		return err
	}
	restore, err := m.device.NewPlan()
	if err != nil {
		return errors.Join(err, save.Close())
	}
	var off uint64
	for _, p := range s.stateParts {
		if p.buf == nil {
			continue
		}
		n := int64(p.buf.Bytes() / 4)
		if err := errors.Join(
			save.AddCopyAt(s.mtpCkpt, off, p.buf, 0, n),
			restore.AddCopyAt(p.buf, 0, s.mtpCkpt, off, n),
		); err != nil {
			return fmt.Errorf("gpu: qwen4exp MTP checkpoint plan: %w",
				errors.Join(err, save.Close(), restore.Close()))
		}
		off += p.buf.Bytes()
	}
	s.mtpSavePlan, s.mtpRestorePlan = save, restore
	return nil
}

// saveMTPTargetCheckpointLocked records the target's non-paged state before a
// speculative verify. The device copies are ordered on the model stream ahead of
// the verify, so no host synchronization is needed.
func (s *Qwen4Session) saveMTPTargetCheckpointLocked() error {
	if err := s.ensureMTPTargetCheckpointLocked(); err != nil {
		s.failed = err
		return err
	}
	if s.mtpSavePlan != nil {
		if err := s.mtpSavePlan.Execute(s.model.stream, 0, uint32(s.position), false, nil); err != nil {
			s.failed = errors.Join(err, s.model.stream.Synchronize())
			return s.failed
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
		s.failed = errors.Join(err, s.model.stream.Synchronize())
		return s.failed
	}
	copy(s.plePrev, s.mtpCkptPLE)
	s.position, s.mtpPos, s.failed = s.mtpCkptPos, s.mtpCkptMTPPos, nil
	return nil
}

// MTPDecode generates n greedy tokens with MTP speculation. It returns the
// emitted tokens plus the number of proposed and accepted draft tokens.
func (s *Qwen4Session) MTPDecode(prompt []int32, n, maxDraft int) ([]int32, int, int, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if maxDraft <= 0 {
		maxDraft = 1
	}
	if err := s.reset(); err != nil {
		return nil, 0, 0, err
	}
	logits, err := s.prefillMTPLocked(prompt, maxDraft)
	if err != nil {
		return nil, 0, 0, err
	}
	return s.mtpDecodeLocked(logits, n, maxDraft)
}

// MTPDecodeTimed is MTPDecode with separate prefill and decode durations.
func (s *Qwen4Session) MTPDecodeTimed(prompt []int32, n, maxDraft int) ([]int32, int, int, time.Duration, time.Duration, error) {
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
	logits, err := s.prefillMTPLocked(prompt, maxDraft)
	prefill := time.Since(start)
	if err != nil {
		return nil, 0, 0, prefill, 0, err
	}
	start = time.Now()
	out, drafted, accepted, err := s.mtpDecodeLocked(logits, n, maxDraft)
	return out, drafted, accepted, prefill, time.Since(start), err
}

func (s *Qwen4Session) mtpDecodeLocked(logits []float32, n, maxDraft int) ([]int32, int, int, error) {
	m := s.model
	out := make([]int32, 0, n)
	drafted, accepted := 0, 0
	var tSnap, tDraft, tTargetSnap, tVerify, tRestore, tRebuild time.Duration
	profile := os.Getenv("YUUKA_QWEN4_MTP_PROFILE") != ""
	profiledVerify := false
	if err := s.ensureMTPBuffersLocked(); err != nil {
		return nil, 0, 0, err
	}
	// Seed the device draft-start rows from the prefill result. Each cycle keeps
	// them current on the device; only the public MTPDraft path needs the host
	// copies, which the final download refreshes.
	if err := m.device.UploadFloats(s.mtpPendingDev, s.mtpPending); err != nil {
		s.failed = err
		return nil, 0, 0, err
	}
	if err := m.device.UploadFloats(s.mtpTargetDev, s.mtpTargetPending); err != nil {
		s.failed = err
		return nil, 0, 0, err
	}
	anchor := argmaxFloat32(logits)
	adaptive := m.opts.MTPAdaptiveDepth && maxDraft > 1
	depthCtl := newQwen4MTPDepth(maxDraft, s.position)
	for len(out) < n {
		remaining := n - len(out)
		limit := min(maxDraft, remaining)
		if adaptive {
			limit = depthCtl.choose(remaining)
		}
		depthChosen := depthCtl.depth
		ts := time.Now()
		firstToken, err := s.mtpStepDraftTokenLocked(s.mtpLastToken, s.mtpPos, s.mtpPendingDev, 0)
		if err != nil {
			return nil, drafted, accepted, err
		}
		drafts := make([]int32, 1, limit)
		drafts[0] = firstToken
		token := drafts[0]
		// Checkpoint after the first step: its draft KV at the last committed
		// position is reused by the rebuild, so only the emitted rows are built.
		base, err := s.saveMTPCheckpointLocked()
		if err != nil {
			return nil, drafted, accepted, err
		}
		draftPos := s.mtpPos
		for len(drafts) < limit {
			tok, err := s.mtpStepDraftTokenLocked(token, draftPos, m.act.hNextnOut, 0)
			if err != nil {
				return nil, drafted, accepted, err
			}
			drafts = append(drafts, tok)
			token = tok
			draftPos++
		}
		tDraft += time.Since(ts)
		ts = time.Now()
		if err := s.saveMTPTargetCheckpointLocked(); err != nil {
			return nil, drafted, accepted, err
		}
		tTargetSnap += time.Since(ts)
		ts = time.Now()
		candTokens, verifyOps, err := s.prefillLogitsNextnLocked(drafts, profile && !profiledVerify)
		if err != nil {
			return nil, drafted, accepted, err
		}
		if len(verifyOps) != 0 {
			profiledVerify = true
			var total uint64
			bins := make(map[string]uint64)
			for _, op := range verifyOps {
				bins[hip.OpName(op.Code)] += op.Nanos
				total += op.Nanos
			}
			type kv struct {
				name string
				ns   uint64
			}
			list := make([]kv, 0, len(bins))
			for name, ns := range bins {
				list = append(list, kv{name, ns})
			}
			sort.Slice(list, func(i, j int) bool { return list[i].ns > list[j].ns })
			fmt.Fprintf(os.Stderr, "mtp-verify-profile total=%.1fms rows=%d\n", float64(total)/1e6, len(drafts))
			for i, e := range list {
				if i == 8 {
					break
				}
				fmt.Fprintf(os.Stderr, "  %-24s %7.2fms %5.1f%%\n", e.name, float64(e.ns)/1e6, 100*float64(e.ns)/float64(total))
			}
		}
		tVerify += time.Since(ts)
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
		var emit []int32
		var nextAnchor int32
		if a == len(drafts) {
			emit = drafts
			nextAnchor = candTokens[len(candTokens)-1]
		} else {
			ts = time.Now()
			if err := s.restoreMTPTargetCheckpointLocked(); err != nil {
				return nil, drafted, accepted, err
			}
			tRestore += time.Since(ts)
			replay := append(append([]int32(nil), drafts[:a]...), correction)
			replayTokens, _, err := s.prefillLogitsNextnLocked(replay, false)
			if err != nil {
				return nil, drafted, accepted, err
			}
			nextAnchor = replayTokens[len(replayTokens)-1]
			emit = replay
		}
		ts = time.Now()
		if err := s.restoreMTPCheckpointLocked(base); err != nil {
			return nil, drafted, accepted, err
		}
		// Rebuild the draft KV for the emitted rows from the target hidden rows
		// that the verify (or replay) left on the device. The first row uses the
		// pending hidden captured before the verify; later rows use row j-1.
		rowBytes := uint64(m.width.hc) * 4
		for j, tok := range emit {
			src, srcOff := s.mtpTargetDev, uint64(0)
			if j > 0 {
				src, srcOff = m.prefill.hNextnBatch, uint64(j-1)*rowBytes
			}
			if _, _, err := s.mtpStepCopyLocked(tok, base.pos+j, src, srcOff, false, false); err != nil {
				return nil, drafted, accepted, err
			}
		}
		lastOff := uint64(len(emit)-1) * rowBytes
		if err := errors.Join(
			m.device.CopyBuffer(m.stream, s.mtpPendingDev, 0, m.prefill.hNextnBatch, lastOff, rowBytes, nil),
			m.device.CopyBuffer(m.stream, s.mtpTargetDev, 0, m.prefill.hNextnBatch, lastOff, rowBytes, nil),
		); err != nil {
			s.failed = errors.Join(err, m.stream.Synchronize())
			return nil, drafted, accepted, s.failed
		}
		s.mtpPos = base.pos + len(emit)
		s.mtpLastToken = emit[len(emit)-1]
		tRebuild += time.Since(ts)
		out = append(out, emit...)
		drafted += len(drafts)
		accepted += a
		anchor = nextAnchor
		if adaptive {
			// A chain clipped by the remaining budget does not say whether the
			// next depth pays; only a full, depth-limited chain grows.
			depthCtl.observe(a, len(drafts), len(drafts) == limit && limit < depthChosen)
		}
	}
	if err := errors.Join(
		m.device.DownloadFloats(s.mtpPending, s.mtpPendingDev),
		m.device.DownloadFloats(s.mtpTargetPending, s.mtpTargetDev),
	); err != nil {
		s.failed = err
		return nil, drafted, accepted, err
	}
	if profile {
		fmt.Fprintf(os.Stderr, "mtp-profile snap=%v draft=%v target_snap=%v verify=%v restore=%v rebuild=%v\n",
			tSnap, tDraft, tTargetSnap, tVerify, tRestore, tRebuild)
	}
	return out[:n], drafted, accepted, nil
}
