//go:build hip && linux

package qwen4exp

import (
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"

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

// qwen4PLEWorkItem is one segment of a PLE gather dispatched to the shared
// persistent worker pool. Each segment owns disjoint dst/prev/rowIDs slices and
// writes only to its own errSlot.
type qwen4PLEWorkItem struct {
	model   *Qwen4Model
	dst     []byte
	tokens  []int32
	rowSize int
	prev    []int32
	rowIDs  []uint64
	wg      *sync.WaitGroup
	errSlot *error
}

type qwen4PLEPool struct {
	tasks     chan qwen4PLEWorkItem
	workers   sync.WaitGroup
	closeOnce sync.Once
}

var qwen4PLEPoolStartsN atomic.Int64

// qwen4PLEPoolWorkerStarts returns how many persistent pool worker goroutines
// have been started (diagnostic counter for tests).
func qwen4PLEPoolWorkerStarts() int64 { return qwen4PLEPoolStartsN.Load() }

// newQwen4PLEPool starts qwen4PLEWorkers persistent goroutines owned by one
// Qwen4Model. The model closes the pool after every in-flight gather releases
// its reference, so a model close joins all workers deterministically.
func newQwen4PLEPool() *qwen4PLEPool {
	p := &qwen4PLEPool{tasks: make(chan qwen4PLEWorkItem, qwen4PLEWorkers)}
	for range qwen4PLEWorkers {
		qwen4PLEPoolStartsN.Add(1)
		p.workers.Add(1)
		go func() {
			defer p.workers.Done()
			for item := range p.tasks {
				func() {
					defer item.wg.Done()
					defer func() {
						if r := recover(); r != nil {
							*item.errSlot = fmt.Errorf("gpu: qwen4exp PLE gather panic: %v", r)
						}
					}()
					*item.errSlot = item.model.gatherPLERange(item.dst, item.tokens, item.rowSize,
						item.prev, item.rowIDs)
				}()
			}
		}()
	}
	return p
}

func (p *qwen4PLEPool) close() {
	p.closeOnce.Do(func() {
		close(p.tasks)
		p.workers.Wait()
	})
}

// acquirePLEPool returns the model-owned worker pool, creating it lazily, and
// pins it against Close until releasePLEPool. A model close waits for all
// in-flight gathers to release before closing the task channel and joining
// workers, so a gather can never submit to a closed pool.
func (m *Qwen4Model) acquirePLEPool() (*qwen4PLEPool, error) {
	m.plePoolMu.Lock()
	defer m.plePoolMu.Unlock()
	if m.plePoolClosing {
		return nil, fmt.Errorf("gpu: qwen4exp model is closed")
	}
	if m.plePool == nil {
		m.plePool = newQwen4PLEPool()
	}
	if m.plePoolCond == nil {
		m.plePoolCond = sync.NewCond(&m.plePoolMu)
	}
	m.plePoolUsers++
	return m.plePool, nil
}

func (m *Qwen4Model) releasePLEPool() {
	m.plePoolMu.Lock()
	if m.plePoolUsers > 0 {
		m.plePoolUsers--
	}
	if m.plePoolClosing && m.plePoolUsers == 0 && m.plePoolCond != nil {
		m.plePoolCond.Broadcast()
	}
	m.plePoolMu.Unlock()
}

// closePLEPool marks the pool closing, waits for every in-flight gather to
// release its reference, and joins the model's workers. It is idempotent.
func (m *Qwen4Model) closePLEPool() {
	m.plePoolMu.Lock()
	if m.plePoolClosing && m.plePool == nil {
		m.plePoolMu.Unlock()
		return
	}
	m.plePoolClosing = true
	if m.plePoolCond == nil {
		m.plePoolCond = sync.NewCond(&m.plePoolMu)
	}
	for m.plePoolUsers > 0 {
		m.plePoolCond.Wait()
	}
	pool := m.plePool
	m.plePool = nil
	m.plePoolMu.Unlock()
	if pool != nil {
		pool.close()
	}
}

// run submits items to the pool and blocks until every item has finished
// writing its output range and error slot. Never called recursively by workers.
func (p *qwen4PLEPool) run(items []qwen4PLEWorkItem) {
	var wg sync.WaitGroup
	wg.Add(len(items))
	for i := range items {
		items[i].wg = &wg
	}
	for i := range items {
		p.tasks <- items[i]
	}
	wg.Wait()
}

func (s *Qwen4Session) closePrefillPlans() error {
	return s.plans.Close()
}

func (s *Qwen4Session) syncPrefillPlans() error {
	return s.plans.Sync(s.model.prefillGen)
}

// prefillPlan returns the cached plan for the exact (mode, slot, rows) key. Every
// mode and slot gets its own key so slot-0 and slot-1 plans (which bind different
// token/PLE buffers) or different output modes can never alias one entry.
// Diagnostic builds (model.moeDiag != nil) go to a separate diagPlans map and
// never touch the production cache.
func (s *Qwen4Session) prefillPlan(n int, mode prefillOutput, slot int) (*hip.Plan, error) {
	// Always reconcile prefillGen before consulting the cache so no caller path
	// can fetch a cached plan after a model workspace/route resize.
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	key := prefillPlanKey{Mode: mode, Slot: slot, Rows: n}
	return s.cachedOrBuildPlan(key, func(bc *qwen4PlanBuildContext) (*hip.Plan, error) {
		p, err := s.model.buildPrefillPlan(bc, s)
		if err != nil {
			return nil, fmt.Errorf("gpu: build qwen4exp prefill plan (%d rows, mode %d, slot %d): %w", n, mode, slot, err)
		}
		return p, nil
	})
}

// cachedOrBuildPlan looks up key in the production cache or, when model.moeDiag
// is set, in the isolated diagnostic cache, building and caching via build on
// miss. A diagnostic build never reads or writes the production cache.
func (s *Qwen4Session) cachedOrBuildPlan(key prefillPlanKey, build func(*qwen4PlanBuildContext) (*hip.Plan, error)) (*hip.Plan, error) {
	if diag := s.model.moeDiag; diag != nil {
		dkey := diagPlanKey{
			key: key, dumpLayer: diag.dumpLayer, dumpActive: diag.dumpActive, countsBuf: diag.countsDst,
		}
		return s.plans.Diagnostic().GetOrBuild(dkey, func() (*hip.Plan, error) {
			return build(&qwen4PlanBuildContext{Mode: key.Mode, Slot: key.Slot, Rows: key.Rows, Diag: diag})
		})
	}
	return s.plans.Production().GetOrBuild(key, func() (*hip.Plan, error) {
		return build(&qwen4PlanBuildContext{Mode: key.Mode, Slot: key.Slot, Rows: key.Rows})
	})
}

func (s *Qwen4Session) mtpPrefillPlan(rows int) (*hip.Plan, error) {
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	key := prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: rows, MTP: true}
	return s.cachedOrBuildPlan(key, func(bc *qwen4PlanBuildContext) (*hip.Plan, error) {
		p, err := s.model.buildMTPPrefillPlan(bc, s, rows)
		if err != nil {
			return nil, fmt.Errorf("gpu: build qwen4exp MTP prefill plan for %d rows: %w", rows, err)
		}
		return p, nil
	})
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
		if err := m.pleReadAdvice(); err != nil {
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

	var items [qwen4PLEWorkers]qwen4PLEWorkItem
	for i := 0; i < qwen4PLEWorkers; i++ {
		worker := &s.pleGatherScratch[i]
		begin := i * len(tokens) / qwen4PLEWorkers
		end := (i + 1) * len(tokens) / qwen4PLEWorkers
		// HashRows handles EOS and sequence start from the raw history.
		take := min(begin, len(worker.prev))
		cut := len(worker.prev) - take
		copy(worker.prev[:cut], prev[take:])
		copy(worker.prev[cut:], tokens[begin-take:begin])
		worker.err = nil
		items[i] = qwen4PLEWorkItem{
			model: m, dst: dst[begin*rowSize : end*rowSize], tokens: tokens[begin:end],
			rowSize: rowSize, prev: worker.prev, rowIDs: worker.rowIDs, errSlot: &worker.err,
		}
	}
	pool, err := m.acquirePLEPool()
	if err != nil {
		return nil, err
	}
	pool.run(items[:])
	m.releasePLEPool()
	for i := range s.pleGatherScratch {
		if err := s.pleGatherScratch[i].err; err != nil {
			return nil, err
		}
	}
	return s.pleGatherScratch[qwen4PLEWorkers-1].prev, nil
}

// qwen4PLEHostWorker is caller-provided local scratch for lock-free pure PLE
// gathers; it is never shared across concurrent gathers.
type qwen4PLEHostWorker struct {
	prev   []int32
	rowIDs []uint64
}

// gatherPLEHostPure gathers PLE rows for tokens starting from the explicit prev
// history into dst using only caller-local scratch and the persistent worker
// pool. It never reads or writes s.plePrev, s.pleGatherScratch, s.pleRowIDs, or
// m.pleReadAdvice and does not require m.stepMu. This lets Prefill hash chunks
// on CPU outside the model lock so session Close and other model work are never
// blocked behind CPU hashing. Caller is responsible for m.pleReadAdvice (under
// lock) before calling. Returns a freshly allocated next history on success.
func (s *Qwen4Session) gatherPLEHostPure(dst []byte, tokens []int32, rowSize, rowIDsLen int,
	prev []int32, workers []qwen4PLEHostWorker) ([]int32, error) {
	m := s.model
	if len(tokens) < qwen4PLEParallelMinRows {
		next := slices.Clone(prev)
		rowIDs := make([]uint64, rowIDsLen)
		if err := m.gatherPLERange(dst, tokens, rowSize, next, rowIDs); err != nil {
			return nil, err
		}
		return next, nil
	}
	if len(workers) < qwen4PLEWorkers {
		workers = make([]qwen4PLEHostWorker, qwen4PLEWorkers)
	}
	var errs [qwen4PLEWorkers]error
	var items [qwen4PLEWorkers]qwen4PLEWorkItem
	for i := 0; i < qwen4PLEWorkers; i++ {
		w := &workers[i]
		if cap(w.prev) < len(prev) {
			w.prev = make([]int32, len(prev))
		} else {
			w.prev = w.prev[:len(prev)]
		}
		if cap(w.rowIDs) < rowIDsLen {
			w.rowIDs = make([]uint64, rowIDsLen)
		} else {
			w.rowIDs = w.rowIDs[:rowIDsLen]
		}
		begin := i * len(tokens) / qwen4PLEWorkers
		end := (i + 1) * len(tokens) / qwen4PLEWorkers
		take := min(begin, len(w.prev))
		cut := len(w.prev) - take
		copy(w.prev[:cut], prev[take:])
		copy(w.prev[cut:], tokens[begin-take:begin])
		items[i] = qwen4PLEWorkItem{
			model: m, dst: dst[begin*rowSize : end*rowSize], tokens: tokens[begin:end],
			rowSize: rowSize, prev: w.prev, rowIDs: w.rowIDs, errSlot: &errs[i],
		}
	}
	pool, err := m.acquirePLEPool()
	if err != nil {
		return nil, err
	}
	pool.run(items[:])
	m.releasePLEPool()
	for i := range errs {
		if errs[i] != nil {
			return nil, errs[i]
		}
	}
	return slices.Clone(workers[qwen4PLEWorkers-1].prev), nil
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
		return s.gate.Fail(err, s.syncFailure)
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
		return nil, s.gate.Fail(err, s.syncFailure)
	}
	return times, nil
}

// Prefill processes prompt chunks. When final is false it advances state and
// returns no logits. A final call returns the session-owned last-token logits.
// PLE CPU hashing for multi-token chunks runs OUTSIDE m.stepMu on caller-local
// staging and scratch so a slow CPU gather never holds up session Close or other
// model users. Upload, chunk plan submission, event wait/commit, and position
// updates run under m.stepMu in the same order as submission; device stream
// ordering and double-buffer slots are preserved. Each chunk's event wait
// completes before m.stepMu is released for the next CPU gather, so shared model
// prefill buffers are never modified while an earlier chunk kernel is in flight.
func (s *Qwen4Session) Prefill(tokens []int32, final bool) ([]float32, error) {
	if err := s.checkLive(); err != nil {
		return nil, err
	}
	m := s.model
	m.stepMu.Lock()
	if err := s.checkTokens(tokens); err != nil {
		m.stepMu.Unlock()
		return nil, err
	}
	s.clearMTPPromptLocked()
	if err := s.syncPrefillPlans(); err != nil {
		m.stepMu.Unlock()
		return nil, err
	}
	m.stepMu.Unlock()

	slot := 0
	var dstBuf []byte
	workers := make([]qwen4PLEHostWorker, qwen4PLEWorkers)
	for len(tokens) > 0 {
		m.stepMu.Lock()
		if s.gate.Closed() {
			m.stepMu.Unlock()
			return nil, errors.New("gpu: qwen4exp session is closed")
		}
		if s.gate.Failed() {
			err := s.gate.Raw()
			m.stepMu.Unlock()
			return nil, fmt.Errorf("gpu: qwen4exp session failed during prefill: %w", err)
		}
		n := min(m.prefillRows, len(tokens))
		last := final && n == len(tokens)
		if n == 1 {
			_, err := s.runStep(tokens[0], s.plan, last, false)
			m.stepMu.Unlock()
			if err != nil {
				return nil, err
			}
			tokens = tokens[1:]
			continue
		}
		chunk := tokens[:n]
		rowIDsLen := len(s.pleRowIDs)
		rowSize := rowIDsLen * int(m.pleRowBytes)
		prevSnap := slices.Clone(s.plePrev)
		posBefore, seqBefore := s.position, s.stateSeq
		if n >= qwen4PLEParallelMinRows && m.pleReadAdvice != nil {
			if err := m.pleReadAdvice(); err != nil {
				m.stepMu.Unlock()
				return nil, err
			}
			m.pleReadAdvice = nil
		}
		m.stepMu.Unlock()

		// Pure CPU gather outside the model lock. dstBuf is reused only after
		// the synchronous Upload below returns on the next iteration.
		needBytes := n * rowSize
		if cap(dstBuf) < needBytes {
			dstBuf = make([]byte, needBytes)
		} else {
			dstBuf = dstBuf[:needBytes]
		}
		nextPrev, err := s.gatherPLEHostPure(dstBuf, chunk, rowSize, rowIDsLen, prevSnap, workers)
		if err != nil {
			return nil, err
		}

		m.stepMu.Lock()
		if s.gate.Closed() {
			m.stepMu.Unlock()
			return nil, errors.New("gpu: qwen4exp session closed during prefill PLE gather")
		}
		if s.gate.Failed() {
			err := s.gate.Raw()
			m.stepMu.Unlock()
			return nil, fmt.Errorf("gpu: qwen4exp session failed during prefill: %w", err)
		}
		if s.position != posBefore || s.stateSeq != seqBefore {
			m.stepMu.Unlock()
			return nil, errors.New("gpu: qwen4exp session state changed concurrently during prefill PLE gather")
		}
		if err := m.device.Upload(m.prefillPLE(slot), dstBuf); err != nil {
			m.stepMu.Unlock()
			return nil, err
		}
		if err := m.device.UploadInt32(m.prefillTokens(slot), chunk); err != nil {
			m.stepMu.Unlock()
			return nil, err
		}
		s.plePrevStaged[slot] = append(s.plePrevStaged[slot][:0], nextPrev...)
		mode := prefillLastLogit
		if last && m.fastTailRows(int64(n), s.position) {
			mode = prefillTailLogit
		}
		if _, err := s.submitChunk(n, mode, last, false, slot); err != nil {
			s.gate.Fail(err, s.syncFailure)
			m.stepMu.Unlock()
			return nil, s.gate.Raw()
		}
		if err := s.finishChunk(slot, n, nextPrev); err != nil {
			m.stepMu.Unlock()
			return nil, err
		}
		if last {
			if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
				s.gate.Fail(err, s.syncFailure)
				m.stepMu.Unlock()
				return nil, err
			}
		}
		m.stepMu.Unlock()

		tokens = tokens[n:]
		slot = 1 - slot
	}
	if !final {
		return nil, nil
	}
	return s.logits, nil
}

// PrefillLogits processes the tokens in bounded batches and returns independent
// logit rows for each position.
func (s *Qwen4Session) PrefillLogits(tokens []int32) ([][]float32, error) {
	if err := s.checkLive(); err != nil {
		return nil, err
	}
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
					s.gate.Fail(err, s.syncFailure)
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
	if err := s.checkLive(); err != nil {
		return nil, err
	}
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
