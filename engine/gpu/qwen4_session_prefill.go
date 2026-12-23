//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

const (
	qwen4PLEParallelMinRows = 128
	qwen4PLEWorkers         = 8
)

type qwen4PLEGatherScratch struct {
	prev   []int32
	rowIDs []uint64
	err    error
}

func (s *Qwen4Session) closePrefillPlans() error {
	var err error
	for _, plans := range []map[int]*hip.Plan{s.prefillPlans, s.prefillPlansAlt, s.logitsPlans, s.tailPlans, s.tailPlansAlt, s.mtpTargetPlans, s.mtpPrefillPlans} {
		for _, plan := range plans {
			err = errors.Join(err, plan.Close())
		}
	}
	s.prefillPlans, s.prefillPlansAlt, s.logitsPlans, s.tailPlans, s.tailPlansAlt, s.mtpTargetPlans, s.mtpPrefillPlans = nil, nil, nil, nil, nil, nil, nil
	return err
}

func (s *Qwen4Session) syncPrefillPlans() error {
	if s.prefillGen == s.model.prefillGen {
		return nil
	}
	s.prefillGen = s.model.prefillGen
	return s.closePrefillPlans()
}

// prefillPlan returns the cached chunk plan of one staging slot. Slot 1 reads
// the alternate token and PLE buffers so a chunk can be staged while the other
// slot runs.
func (s *Qwen4Session) prefillPlan(n int, mode prefillOutput, slot int) (*hip.Plan, error) {
	if mode == prefillAllLogits {
		// The all-logits plan is cached per row count: the speculative verify
		// varies its row block with the chosen draft depth, and rebuilding the
		// large plan on every depth change dominated the cycle.
		if p := s.logitsPlans[n]; p != nil {
			return p, nil
		}
		p, err := s.model.buildPrefillPlan(s, n, mode, slot)
		if err != nil {
			return nil, fmt.Errorf("gpu: build qwen4exp all-logits plan for %d rows: %w", n, err)
		}
		if s.logitsPlans == nil {
			s.logitsPlans = make(map[int]*hip.Plan)
		}
		s.logitsPlans[n] = p
		return p, nil
	}
	if mode == prefillLastLogitFullFFN {
		if p := s.mtpTargetPlans[n]; p != nil {
			return p, nil
		}
		p, err := s.model.buildPrefillPlan(s, n, mode, slot)
		if err != nil {
			return nil, fmt.Errorf("gpu: build qwen4exp MTP target plan for %d rows: %w", n, err)
		}
		if s.mtpTargetPlans == nil {
			s.mtpTargetPlans = make(map[int]*hip.Plan)
		}
		s.mtpTargetPlans[n] = p
		return p, nil
	}
	if mode == prefillTailLogit {
		plans := s.tailPlans
		if slot == 1 {
			plans = s.tailPlansAlt
		}
		if p := plans[n]; p != nil {
			return p, nil
		}
		p, err := s.model.buildPrefillPlan(s, n, mode, slot)
		if err != nil {
			return nil, fmt.Errorf("gpu: build qwen4exp fast tail plan for %d rows: %w", n, err)
		}
		if plans == nil {
			plans = make(map[int]*hip.Plan)
			if slot == 1 {
				s.tailPlansAlt = plans
			} else {
				s.tailPlans = plans
			}
		}
		plans[n] = p
		return p, nil
	}
	plans := s.prefillPlans
	if slot == 1 {
		plans = s.prefillPlansAlt
	}
	if mode == prefillLastLogit && plans[n] != nil {
		return plans[n], nil
	}
	p, err := s.model.buildPrefillPlan(s, n, mode, slot)
	if err != nil {
		return nil, fmt.Errorf("gpu: build qwen4exp prefill plan for %d rows: %w", n, err)
	}
	if plans == nil {
		plans = make(map[int]*hip.Plan)
		if slot == 1 {
			s.prefillPlansAlt = plans
		} else {
			s.prefillPlans = plans
		}
	}
	plans[n] = p
	return p, nil
}

func (s *Qwen4Session) mtpPrefillPlan(rows int) (*hip.Plan, error) {
	if p := s.mtpPrefillPlans[rows]; p != nil {
		return p, nil
	}
	p, err := s.model.buildMTPPrefillPlan(s, rows)
	if err != nil {
		return nil, fmt.Errorf("gpu: build qwen4exp MTP prefill plan for %d rows: %w", rows, err)
	}
	if s.mtpPrefillPlans == nil {
		s.mtpPrefillPlans = make(map[int]*hip.Plan)
	}
	s.mtpPrefillPlans[rows] = p
	return p, nil
}

func (m *Qwen4Model) gatherPLERange(dst []byte, tokens []int32, rowSize int, prev []int32, rowIDs []uint64) error {
	for row, token := range tokens {
		if err := m.packPLERows(dst[row*rowSize:(row+1)*rowSize], token, prev, rowIDs); err != nil {
			return err
		}
		copy(prev, prev[1:])
		prev[len(prev)-1] = token
	}
	return nil
}

// gatherPLEBatch requires the model lock. The returned history remains valid
// until the next gather. Only runChunk commits it to the session. A nil prev
// starts from the session history; an explicit prev lets the next chunk be
// gathered before the running chunk commits.
func (s *Qwen4Session) gatherPLEBatch(dst []byte, tokens []int32, rowSize int, prev []int32) ([]int32, error) {
	m := s.model
	if prev == nil {
		prev = s.plePrev
	}
	if len(tokens) < qwen4PLEParallelMinRows {
		next := slices.Clone(prev)
		if err := m.gatherPLERange(dst, tokens, rowSize, next, s.pleRowIDs); err != nil {
			return nil, err
		}
		return next, nil
	}
	if m.pleReadAdvice != nil {
		if err := m.pleReadAdvice.AdviseRandomRead(); err != nil {
			return nil, err
		}
		m.pleReadAdvice = nil
	}
	if s.pleGatherScratch == nil {
		s.pleGatherScratch = make([]qwen4PLEGatherScratch, qwen4PLEWorkers)
		for i := range s.pleGatherScratch {
			s.pleGatherScratch[i].prev = make([]int32, len(s.plePrev))
			s.pleGatherScratch[i].rowIDs = make([]uint64, len(s.pleRowIDs))
		}
	}

	var wg sync.WaitGroup
	wg.Add(qwen4PLEWorkers)
	for i := range s.pleGatherScratch {
		worker := &s.pleGatherScratch[i]
		go func() {
			defer wg.Done()
			begin := i * len(tokens) / qwen4PLEWorkers
			end := (i + 1) * len(tokens) / qwen4PLEWorkers
			// HashRows handles EOS and sequence start from the raw history.
			take := min(begin, len(worker.prev))
			cut := len(worker.prev) - take
			copy(worker.prev[:cut], prev[take:])
			copy(worker.prev[cut:], tokens[begin-take:begin])
			worker.err = m.gatherPLERange(dst[begin*rowSize:end*rowSize], tokens[begin:end], rowSize,
				worker.prev, worker.rowIDs)
		}()
	}
	wg.Wait()
	for i := range s.pleGatherScratch {
		if err := s.pleGatherScratch[i].err; err != nil {
			return nil, err
		}
	}
	return s.pleGatherScratch[qwen4PLEWorkers-1].prev, nil
}

// stageChunk gathers the PLE rows of one chunk and uploads them with the
// chunk's tokens into its slot. prev is the PLE history the chunk starts from;
// a nil prev uses the session history. It returns the history after the chunk.
func (s *Qwen4Session) stageChunk(tokens []int32, slot int, prev []int32) ([]int32, error) {
	m := s.model
	if len(s.pleRowIDs) == 0 {
		return nil, m.device.UploadInt32(m.prefillTokens(slot), tokens)
	}
	rowSize := len(s.pleRowIDs) * int(m.pleRowBytes)
	size := len(tokens) * rowSize
	host := &s.pleStageHost
	if slot == 1 {
		host = &s.pleStageHostAlt
	}
	if len(*host) < size {
		*host = make([]byte, size)
	}
	dst := (*host)[:size]
	next, err := s.gatherPLEBatch(dst, tokens, rowSize, prev)
	if err != nil {
		return nil, err
	}
	if err := m.device.Upload(m.prefillPLE(slot), dst); err != nil {
		return nil, err
	}
	if err := m.device.UploadInt32(m.prefillTokens(slot), tokens); err != nil {
		return nil, err
	}
	// The parallel gather returns its scratch history, which the next gather
	// overwrites, so the slot keeps its own copy.
	s.plePrevStaged[slot] = append(s.plePrevStaged[slot][:0], next...)
	return s.plePrevStaged[slot], nil
}

// submitChunk submits a staged chunk on its slot event. It does not wait: the
// caller overlaps the next chunk's staging and then calls finishChunk.
func (s *Qwen4Session) submitChunk(n int, mode prefillOutput, final, profile bool, slot int) ([]hip.OpTime, error) {
	m := s.model
	p, err := s.prefillPlan(n, mode, slot)
	if err != nil {
		return nil, err
	}
	if profile {
		if p.HasParallel() && m.sideStream != nil {
			return p.ExecuteProfiledParallel(m.stream, m.sideStream, 0,
				uint32(s.position), final, m.prefillEvents[slot])
		}
		return p.ExecuteProfiled(m.stream, 0, uint32(s.position), final, m.prefillEvents[slot])
	}
	if p.HasParallel() && m.sideStream != nil {
		return nil, p.ExecuteParallel(m.stream, m.sideStream, 0,
			uint32(s.position), final, m.prefillEvents[slot])
	}
	return nil, p.Execute(m.stream, 0, uint32(s.position), final, m.prefillEvents[slot])
}

// finishChunk waits for a submitted chunk and commits its position and PLE
// history. A failed chunk leaves the history unchanged so the session can be
// recovered.
func (s *Qwen4Session) finishChunk(slot, n int, prev []int32) error {
	m := s.model
	if err := m.prefillEvents[slot].Wait(); err != nil {
		s.failed = errors.Join(err, m.synchronizeStreams())
		return s.failed
	}
	s.position += n
	copy(s.plePrev, prev)
	return nil
}

// runChunk stages, submits, and finishes one chunk on a slot. It requires the
// model lock and validated tokens. Recurrent and paged state can change once
// the plan is submitted, so a failed step needs recovery.
func (s *Qwen4Session) runChunk(tokens []int32, mode prefillOutput, final, profile bool, slot int) ([]hip.OpTime, error) {
	if len(tokens) == 1 {
		return s.runStep(tokens[0], s.plan, final, profile)
	}
	prev, err := s.stageChunk(tokens, slot, nil)
	if err != nil {
		return nil, err
	}
	times, err := s.submitChunk(len(tokens), mode, final, profile, slot)
	if err == nil {
		err = s.finishChunk(slot, len(tokens), prev)
	}
	if err != nil {
		s.failed = errors.Join(err, s.model.synchronizeStreams())
		return nil, s.failed
	}
	return times, nil
}

// Prefill processes prompt chunks. When final is false it advances state and
// returns no logits. A final call returns the session-owned last-token logits.
// Chunk i runs on slot i%2: after submitting it, the next chunk is gathered
// and uploaded into the other slot while the device works, and the wait for
// chunk i happens before the next submission.
func (s *Qwen4Session) Prefill(tokens []int32, final bool) ([]float32, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	s.clearMTPPromptLocked()
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	slot := 0
	staged := false
	var prev, nextPrev []int32
	for len(tokens) > 0 {
		n := min(m.prefillRows, len(tokens))
		last := final && n == len(tokens)
		if n == 1 {
			if _, err := s.runStep(tokens[0], s.plan, last, false); err != nil {
				return nil, err
			}
			tokens = tokens[1:]
			continue
		}
		if !staged {
			var err error
			if prev, err = s.stageChunk(tokens[:n], slot, nil); err != nil {
				return nil, err
			}
		}
		mode := prefillLastLogit
		if last && m.fastTailRows(int64(n), s.position) {
			mode = prefillTailLogit
		}
		if _, err := s.submitChunk(n, mode, last, false, slot); err != nil {
			s.failed = errors.Join(err, m.synchronizeStreams())
			return nil, s.failed
		}
		tokens = tokens[n:]
		staged = false
		if len(tokens) > 0 {
			next := min(m.prefillRows, len(tokens))
			var err error
			if nextPrev, err = s.stageChunk(tokens[:next], 1-slot, prev); err != nil {
				return nil, err
			}
			staged = true
		}
		if err := s.finishChunk(slot, n, prev); err != nil {
			return nil, err
		}
		if last && n > 1 {
			if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
				s.failed = err
				return nil, err
			}
		}
		slot = 1 - slot
		prev = nextPrev
	}
	if !final {
		return nil, nil
	}
	return s.logits, nil
}

// PrefillLogits processes the tokens in bounded batches and returns independent
// logit rows for each position.
func (s *Qwen4Session) PrefillLogits(tokens []int32) ([][]float32, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	s.clearMTPPromptLocked()
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	result := make([][]float32, len(tokens))
	width := int(m.config.VocabSize)
	for i := 0; i < len(tokens); {
		n := min(m.prefillRows, maxSpecDraft, len(tokens)-i)
		if _, err := s.runChunk(tokens[i:i+n], prefillAllLogits, true, false, 0); err != nil {
			return nil, err
		}
		if n == 1 {
			result[i] = slices.Clone(s.logits)
		} else {
			for j := range n {
				row := make([]float32, width)
				if err := m.device.DownloadFloatsAt(row, m.specLogits, uint64(j*width)*4); err != nil {
					s.failed = err
					return nil, err
				}
				result[i+j] = row
			}
		}
		i += n
	}
	return result, nil
}

// ProfileChunk advances one prompt chunk and returns device operation timings.
func (s *Qwen4Session) ProfileChunk(tokens []int32, final bool) ([]hip.OpTime, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	if len(tokens) > m.prefillRows {
		return nil, fmt.Errorf("gpu: qwen4exp profile requires at most %d prompt rows", m.prefillRows)
	}
	s.clearMTPPromptLocked()
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	return s.runChunk(tokens, prefillLastLogit, final, true, 0)
}
