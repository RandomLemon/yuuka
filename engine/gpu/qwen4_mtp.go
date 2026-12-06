//go:build hip && linux

package gpu

import (
	"fmt"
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

// prefillLogitsNextnLocked processes tokens and returns the logits and target
// hidden state of every row. The hidden state is the trunk residual before the
// head mixer that the MTP draft head consumes.
func (s *Qwen4Session) prefillLogitsNextnLocked(tokens []int32, profile bool) ([][]float32, [][]float32, []hip.OpTime, error) {
	m := s.model
	if err := s.checkTokens(tokens); err != nil {
		return nil, nil, nil, err
	}
	var ops []hip.OpTime
	width, hc := int(m.config.VocabSize), int(m.width.hc)
	logits := make([][]float32, len(tokens))
	nextn := make([][]float32, len(tokens))
	for i := 0; i < len(tokens); {
		n := min(m.prefillRows, maxSpecDraft, len(tokens)-i)
		if n == 1 {
			if _, err := s.runStep(tokens[i], s.plan, true, profile); err != nil {
				return nil, nil, nil, err
			}
			logits[i] = append([]float32(nil), s.logits...)
			h := make([]float32, hc)
			if err := m.device.DownloadFloats(h, m.act.hNextn); err != nil {
				s.failed = err
				return nil, nil, nil, err
			}
			nextn[i] = h
			i++
			continue
		}
		chunkOps, err := s.runChunk(tokens[i:i+n], prefillAllLogits, true, profile, 0)
		if err != nil {
			return nil, nil, nil, err
		}
		if profile {
			ops = append(ops, chunkOps...)
		}
		for j := 0; j < n; j++ {
			row := make([]float32, width)
			if err := m.device.DownloadFloatsAt(row, m.specLogits, uint64(j*width)*4); err != nil {
				s.failed = err
				return nil, nil, nil, err
			}
			logits[i+j] = row
			h := make([]float32, hc)
			if err := m.device.DownloadFloatsAt(h, m.prefill.hNextnBatch, uint64(j*hc)*4); err != nil {
				s.failed = err
				return nil, nil, nil, err
			}
			nextn[i+j] = h
		}
		i += n
	}
	return logits, nextn, ops, nil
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
	out := make([]int32, 0, n)
	drafted, accepted := 0, 0
	var tSnap, tDraft, tTargetSnap, tVerify, tRestore, tRebuild time.Duration
	profile := os.Getenv("YUUKA_QWEN4_MTP_PROFILE") != ""
	profiledVerify := false
	for len(out) < n {
		limit := min(maxDraft, n-len(out))
		ts := time.Now()
		firstLogits, firstNextn, err := s.mtpStepLocked(s.mtpLastToken, s.mtpPos, s.mtpPending, true)
		if err != nil {
			return nil, drafted, accepted, err
		}
		drafts := make([]int32, 1, limit)
		drafts[0] = argmaxFloat32(firstLogits)
		token := drafts[0]
		h := append([]float32(nil), firstNextn...)
		// Checkpoint after the first step: its draft KV at the last committed
		// position is reused by the rebuild, so only the emitted rows are built.
		base, err := s.saveMTPCheckpointLocked()
		if err != nil {
			return nil, drafted, accepted, err
		}
		draftPos := s.mtpPos
		for len(drafts) < limit {
			stepLogits, stepNextn, err := s.mtpStepLocked(token, draftPos, h, true)
			if err != nil {
				return nil, drafted, accepted, err
			}
			tok := argmaxFloat32(stepLogits)
			drafts = append(drafts, tok)
			token = tok
			copy(h, stepNextn)
			draftPos++
		}
		tDraft += time.Since(ts)
		ts = time.Now()
		snap, err := s.snapshot()
		if err != nil {
			return nil, drafted, accepted, err
		}
		tTargetSnap += time.Since(ts)
		pos := s.position
		ts = time.Now()
		cand, candNext, verifyOps, err := s.prefillLogitsNextnLocked(drafts, profile && !profiledVerify)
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
		first := argmaxFloat32(logits)
		a, correction := 0, int32(-1)
		for i := range drafts {
			want := first
			if i > 0 {
				want = argmaxFloat32(cand[i-1])
			}
			if want == drafts[i] {
				a++
				continue
			}
			correction = want
			break
		}
		var emit []int32
		var nextLogits []float32
		var emitNextn [][]float32
		if a == len(drafts) {
			emit = drafts
			nextLogits = cand[len(cand)-1]
			emitNextn = candNext
		} else {
			ts = time.Now()
			if err := s.restore(snap, pos); err != nil {
				return nil, drafted, accepted, err
			}
			tRestore += time.Since(ts)
			replay := append(append([]int32(nil), drafts[:a]...), correction)
			rlog, rnext, _, err := s.prefillLogitsNextnLocked(replay, false)
			if err != nil {
				return nil, drafted, accepted, err
			}
			nextLogits = rlog[len(rlog)-1]
			emitNextn = rnext
			emit = replay
		}
		ts = time.Now()
		if err := s.restoreMTPCheckpointLocked(base); err != nil {
			return nil, drafted, accepted, err
		}
		hprev := base.targetPending
		for j, tok := range emit {
			if _, _, err := s.mtpStepLocked(tok, base.pos+j, hprev, false); err != nil {
				return nil, drafted, accepted, err
			}
			hprev = emitNextn[j]
		}
		s.mtpPos = base.pos + len(emit)
		copy(s.mtpPending, hprev)
		copy(s.mtpTargetPending, hprev)
		s.mtpLastToken = emit[len(emit)-1]
		tRebuild += time.Since(ts)
		out = append(out, emit...)
		drafted += len(drafts)
		accepted += a
		logits = nextLogits
	}
	if profile {
		fmt.Fprintf(os.Stderr, "mtp-profile snap=%v draft=%v target_snap=%v verify=%v restore=%v rebuild=%v\n",
			tSnap, tDraft, tTargetSnap, tVerify, tRestore, tRebuild)
	}
	return out[:n], drafted, accepted, nil
}
