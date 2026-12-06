//go:build hip && linux

package gpu

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
)

type qwen4StatePart struct {
	buf   *hip.Buffer
	prev  []int32
	ratio int
	mtp   bool
}

// Qwen4Session binds an immutable device copy of a request's page table and
// owns its non-paged sequence state. The caller keeps the table's pages
// reserved until Close, with private pages wherever it will write.
type Qwen4Session struct {
	model                    *Qwen4Model
	capacity, position       int
	tableBlocks              int
	tableBuf, dyn            *hip.Buffer
	conv, recState, idxTail  []*hip.Buffer
	pleConv                  []*hip.Buffer
	plePrev                  []int32
	pleRowIDs                []uint64
	pleGatherScratch         []qwen4PLEGatherScratch
	pleStageHost             []byte
	pleStageHostAlt          []byte
	plePrevStaged            [2][]int32
	stateParts               []qwen4StatePart
	stateBytes               int
	buffers                  []*hip.Buffer
	traceBufs                []*hip.Buffer
	qsaSelTrace              []*hip.Buffer
	plan, tracePlan          *hip.Plan
	mtpPlan                  *hip.Plan
	mtpSrc                   *hip.Buffer
	mtpPendingDev            *hip.Buffer
	mtpTargetDev             *hip.Buffer
	mtpArgmax                *hip.Buffer
	verifyArgmax             *hip.Buffer
	mtpCkpt                  *hip.Buffer
	mtpSavePlan              *hip.Plan
	mtpRestorePlan           *hip.Plan
	mtpCkptPLE               []int32
	mtpCkptPos               int
	mtpCkptMTPPos            int
	mtpPos                   int
	mtpNextn                 []float32
	mtpPending               []float32
	mtpTargetPending         []float32
	mtpLastToken             int32
	prefillPlans             map[int]*hip.Plan
	prefillPlansAlt          map[int]*hip.Plan
	prefillGen               uint64
	logitsPlan               *hip.Plan
	logitsRows               int
	graph                    *hip.Graph
	graphTried, graphEnabled bool
	graphMin, decodeSteps    int
	logits                   []float32
	closed                   bool
	failed                   error
}

// NewSession binds the table and optional YQ4S snapshot at position. The
// snapshot excludes KV and completed indexer keys, which must be in the table.
func (m *Qwen4Model) NewSession(table *memory.Table, position int, state []byte, opts SessionOptions) (_ *Qwen4Session, err error) {
	if m == nil {
		return nil, fmt.Errorf("gpu: qwen4exp model is nil")
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed || table == nil || table.Allocator() != m.alloc {
		return nil, fmt.Errorf("gpu: qwen4exp needs a live model and a table from its allocator")
	}
	capacity := opts.Capacity
	if capacity == 0 {
		capacity = table.Bytes()
	}
	if capacity <= 0 || capacity > table.Bytes() || int64(capacity) > m.config.ContextLength ||
		position < 0 || position > capacity || (position != 0 && len(state) == 0) {
		return nil, fmt.Errorf("gpu: invalid qwen4exp session position %d or capacity %d", position, capacity)
	}
	n := len(qwen4Ratios(m.config))
	s := &Qwen4Session{
		model: m, capacity: capacity, tableBlocks: (capacity-1)/m.blockSize + 1,
		conv: make([]*hip.Buffer, n), recState: make([]*hip.Buffer, n),
		idxTail: make([]*hip.Buffer, n), pleConv: make([]*hip.Buffer, n),
		graphEnabled: opts.EnableGraph || m.opts.EnableGraph, graphMin: opts.GraphMinSteps,
		logits: make([]float32, m.config.VocabSize), stateBytes: 8,
	}
	if s.graphMin <= 0 {
		s.graphMin = max(1, m.opts.GraphMinSteps)
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.release())
		}
	}()
	blocks := table.Blocks()
	ids := make([]int32, s.tableBlocks)
	seen := make(map[int]bool, len(ids))
	for i := range ids {
		id := blocks[i]
		if id < 0 || id >= m.blocks || seen[id] {
			return nil, fmt.Errorf("gpu: invalid or repeated qwen4exp page %d", id)
		}
		ids[i], seen[id] = int32(id), true
	}
	if s.tableBuf, err = s.alloc(uint64(len(ids)) * 4); err != nil {
		return nil, err
	}
	if err := m.device.UploadInt32(s.tableBuf, ids); err != nil {
		return nil, err
	}
	if s.graphEnabled {
		if s.dyn, err = s.alloc(8); err != nil {
			return nil, err
		}
	}
	if err := s.initState(); err != nil {
		return nil, err
	}
	if len(state) != 0 {
		if err := s.restore(state, position); err != nil {
			return nil, err
		}
	} else if err := s.reset(); err != nil {
		return nil, err
	}
	if s.plan, err = m.buildDecodePlan(s, false); err != nil {
		return nil, err
	}
	if opts.TraceQSASelection {
		s.qsaSelTrace = make([]*hip.Buffer, len(m.config.CompressRatios))
		traceBytes := uint64(m.config.IndexerTopK) * uint64(m.prefillRows) * 4
		for i := range s.qsaSelTrace {
			s.qsaSelTrace[i], err = s.alloc(traceBytes)
			if err != nil {
				return nil, err
			}
		}
	}
	if opts.Trace {
		s.traceBufs = make([]*hip.Buffer, len(m.config.CompressRatios))
		for i := range s.traceBufs {
			s.traceBufs[i], err = s.alloc(uint64(m.width.hc) * 4)
			if err != nil {
				return nil, err
			}
		}
		if s.tracePlan, err = m.buildDecodePlan(s, true); err != nil {
			return nil, err
		}
	}
	m.active++
	return s, nil
}

func (s *Qwen4Session) alloc(bytes uint64) (*hip.Buffer, error) {
	buf, err := s.model.device.Alloc(bytes)
	if err != nil {
		return nil, err
	}
	s.buffers = append(s.buffers, buf)
	return buf, nil
}

func (s *Qwen4Session) initState() error {
	m, c := s.model, s.model.config
	add := func(dst **hip.Buffer, dims []int64, ratio int) error {
		bytes := uint64(4)
		for _, dim := range dims {
			if dim <= 0 || bytes > math.MaxUint64/uint64(dim) {
				return fmt.Errorf("gpu: invalid qwen4exp state geometry")
			}
			bytes *= uint64(dim)
		}
		if ratio != 0 && bytes > math.MaxUint64-4 {
			return fmt.Errorf("gpu: qwen4exp indexer state size overflows")
		}
		size := bytes
		if ratio != 0 {
			size += 4
		}
		if size > uint64(math.MaxInt-s.stateBytes) {
			return fmt.Errorf("gpu: qwen4exp snapshot size overflows")
		}
		buf, err := s.alloc(bytes)
		if err != nil {
			return err
		}
		*dst = buf
		s.stateParts = append(s.stateParts, qwen4StatePart{buf: buf, ratio: ratio})
		s.stateBytes += int(size)
		return nil
	}
	for i, ratio := range qwen4Ratios(c) {
		if int64(i) < c.BlockCount && len(c.PLE.Layers) == 1 && c.PLE.Layers[0] == int64(i) {
			s.plePrev = make([]int32, c.PLE.NGramSize-1)
			s.pleRowIDs = make([]uint64, c.PLE.HeadCount)
			s.pleStageHost = make([]byte, uint64(c.PLE.HeadCount)*m.pleRowBytes)
			s.stateParts = append(s.stateParts, qwen4StatePart{prev: s.plePrev})
			s.stateBytes += len(s.plePrev) * 4
			if err := add(&s.pleConv[i], []int64{c.PLE.ConvKernel - 1, c.PLE.NGramSize, m.width.hc}, 0); err != nil {
				return err
			}
		}
		if ratio != 0 {
			if err := add(&s.idxTail[i], []int64{ratio - 1, c.IndexerHeadDim}, int(ratio)); err != nil {
				return err
			}
			if int64(i) >= c.BlockCount {
				s.stateParts[len(s.stateParts)-1].mtp = true
			}
		} else {
			if err := add(&s.conv[i], []int64{c.SSMConvKernel - 1, m.width.conv}, 0); err != nil {
				return err
			}
			if err := add(&s.recState[i], []int64{c.SSMInnerSize, c.SSMStateSize}, 0); err != nil {
				return err
			}
		}
	}
	return nil
}

// Capacity returns the logical token capacity of the session.
func (s *Qwen4Session) Capacity() int { return s.capacity }

// Position returns the next token position.
func (s *Qwen4Session) Position() int {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.position
}

// GraphActive reports whether the decode plan has been captured.
func (s *Qwen4Session) GraphActive() bool {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.graph != nil
}

func (s *Qwen4Session) checkTokens(tokens []int32) error {
	if s.closed {
		return fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if s.failed != nil {
		return fmt.Errorf("gpu: qwen4exp session needs reset or restore after execution failure: %w", s.failed)
	}
	if len(tokens) == 0 || len(tokens) > s.capacity-s.position {
		return fmt.Errorf("gpu: %d tokens exceed the remaining qwen4exp context or are empty", len(tokens))
	}
	for _, token := range tokens {
		if token < 0 || int64(token) >= s.model.config.VocabSize {
			return fmt.Errorf("gpu: qwen4exp token %d is out of range", token)
		}
	}
	return nil
}

func (s *Qwen4Session) stagePLE(token int32) error {
	if len(s.pleRowIDs) == 0 {
		return nil
	}
	m := s.model
	rowSize := uint64(len(s.pleRowIDs)) * m.pleRowBytes
	data := s.pleStageHost[:rowSize]
	if err := s.packPLE(data, token, s.plePrev); err != nil {
		return err
	}
	return m.device.Upload(m.act.pleStaged, data)
}

func (s *Qwen4Session) packPLE(data []byte, token int32, prev []int32) error {
	return s.model.packPLERows(data, token, prev, s.pleRowIDs)
}

func (m *Qwen4Model) packPLERows(data []byte, token int32, prev []int32, rowIDs []uint64) error {
	m.config.PLE.HashRows(rowIDs, token, prev)
	stride := m.pleRowBytes
	for head, row := range rowIDs {
		if row >= uint64(m.pleTable.Rows) {
			return fmt.Errorf("gpu: PLE head %d row %d is out of range", head, row)
		}
		dst := uint64(head) * stride
		src := row * stride
		copy(data[dst:dst+stride], m.pleTable.Data[src:src+stride])
	}
	return nil
}

// runStep requires the model lock and a validated token. After submission an
// error may leave device state partially advanced, so retries need recovery.
func (s *Qwen4Session) runStep(token int32, plan *hip.Plan, tail, profile bool) ([]hip.OpTime, error) {
	m := s.model
	if err := s.stagePLE(token); err != nil {
		return nil, err
	}
	decode := plan == s.plan && tail && !profile
	if decode && s.graphEnabled && !s.graphTried && s.decodeSteps+1 >= s.graphMin {
		s.graphTried = true
		// Capture does not execute the plan. Direct execution is safe if
		// capture is unavailable, using the same already-staged PLE rows.
		s.graph, _ = plan.CaptureGraph(m.stream, s.dyn, true)
	}
	var times []hip.OpTime
	var err error
	replayed := false
	if decode && s.graph != nil {
		replayed, err = s.replayGraph(token)
	}
	if !replayed && err == nil {
		if profile {
			times, err = plan.ExecuteProfiled(m.stream, token, uint32(s.position), tail, m.event)
		} else {
			err = plan.Execute(m.stream, token, uint32(s.position), tail, m.event)
		}
		if err == nil {
			err = m.event.Wait()
		}
	}
	if err != nil {
		s.failed = errors.Join(err, m.stream.Synchronize())
		return nil, s.failed
	}
	s.position++
	if decode {
		s.decodeSteps++
	}
	if len(s.plePrev) != 0 {
		copy(s.plePrev, s.plePrev[1:])
		s.plePrev[len(s.plePrev)-1] = token
	}
	if tail && !profile {
		if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
			s.failed = err
			return nil, err
		}
	}
	return times, nil
}

// replayGraph submits without an event so a launch failure can be
// distinguished from a completion failure. Only an unsubmitted step can
// retry using the direct plan and the same PLE staging buffer.
func (s *Qwen4Session) replayGraph(token int32) (bool, error) {
	m := s.model
	err := m.device.SetDynamic(m.stream, s.dyn, token, uint32(s.position))
	if err == nil {
		err = s.graph.Replay(m.stream, nil)
		if err == nil {
			return true, m.stream.Synchronize()
		}
	}
	cleanupErr := errors.Join(s.graph.Close(), m.stream.Synchronize())
	s.graph = nil
	if cleanupErr != nil {
		return false, errors.Join(err, cleanupErr)
	}
	return false, nil
}

// Decode consumes one token and returns logits owned by the session.
func (s *Qwen4Session) Decode(token int32) ([]float32, error) {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.checkTokens([]int32{token}); err != nil {
		return nil, err
	}
	if _, err := s.runStep(token, s.plan, true, false); err != nil {
		return nil, err
	}
	return s.logits, nil
}

// MTPStep runs the MTP draft block at pos, consuming token paired with the
// target hidden state hNextn. It returns the draft logits (when wantLogits) and
// the new draft hidden state, both owned by the session. The step advances the
// draft position and indexer track without touching the target position.
func (s *Qwen4Session) MTPStep(token int32, pos int, hNextn []float32, wantLogits bool) ([]float32, []float32, error) {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.mtpStepLocked(token, pos, hNextn, wantLogits)
}

// ensureMTPBuffersLocked allocates the per-session draft hidden buffers: the
// plan input copy, the draft-start pending row, and the target pending row.
// They are zeroed because the first prefill step consumes a zero hidden.
func (s *Qwen4Session) ensureMTPBuffersLocked() error {
	if s.mtpSrc != nil {
		return nil
	}
	m := s.model
	bytes := uint64(m.width.hc) * 4
	for _, dst := range []**hip.Buffer{&s.mtpSrc, &s.mtpPendingDev, &s.mtpTargetDev} {
		buf, err := s.alloc(bytes)
		if err != nil {
			return err
		}
		if err := m.device.Memset(m.stream, buf, 0, bytes); err != nil {
			return errors.Join(err, m.stream.Synchronize())
		}
		*dst = buf
	}
	argmaxBytes := uint64(maxSpecDraft) * 4
	var err error
	if s.mtpArgmax, err = s.alloc(argmaxBytes); err != nil {
		return err
	}
	if s.verifyArgmax, err = s.alloc(argmaxBytes); err != nil {
		return err
	}
	return nil
}

// mtpStepLocked is MTPStep under the model lock. It uploads the host hidden
// row and runs the draft block.
func (s *Qwen4Session) mtpStepLocked(token int32, pos int, hNextn []float32, wantLogits bool) ([]float32, []float32, error) {
	m := s.model
	if s.closed {
		return nil, nil, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if s.failed != nil {
		return nil, nil, fmt.Errorf("gpu: qwen4exp session needs reset or restore: %w", s.failed)
	}
	if token < 0 || int64(token) >= m.config.VocabSize || pos < 0 || pos >= s.capacity {
		return nil, nil, fmt.Errorf("gpu: invalid MTP token %d or position %d", token, pos)
	}
	if len(hNextn) != int(m.width.hc) {
		return nil, nil, fmt.Errorf("gpu: MTP hidden state has %d values, want %d", len(hNextn), m.width.hc)
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.failed = err
		return nil, nil, err
	}
	if err := m.device.UploadFloats(s.mtpSrc, hNextn); err != nil {
		s.failed = err
		return nil, nil, err
	}
	return s.mtpStepPreparedLocked(token, pos, wantLogits, true)
}

// mtpStepCopyLocked runs the draft block with a device-resident hidden source.
// It is the decode path: the hidden row never leaves the device.
func (s *Qwen4Session) mtpStepCopyLocked(token int32, pos int, src *hip.Buffer, srcOff uint64,
	wantLogits, downloadHidden bool) ([]float32, []float32, error) {
	m := s.model
	if s.closed {
		return nil, nil, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if s.failed != nil {
		return nil, nil, fmt.Errorf("gpu: qwen4exp session needs reset or restore: %w", s.failed)
	}
	if token < 0 || int64(token) >= m.config.VocabSize || pos < 0 || pos >= s.capacity {
		return nil, nil, fmt.Errorf("gpu: invalid MTP token %d or position %d", token, pos)
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.failed = err
		return nil, nil, err
	}
	if src != s.mtpSrc || srcOff != 0 {
		bytes := uint64(m.width.hc) * 4
		if err := m.device.CopyBuffer(m.stream, s.mtpSrc, 0, src, srcOff, bytes, nil); err != nil {
			s.failed = errors.Join(err, m.stream.Synchronize())
			return nil, nil, s.failed
		}
	}
	return s.mtpStepPreparedLocked(token, pos, wantLogits, downloadHidden)
}

// mtpStepPreparedLocked runs the draft plan with s.mtpSrc already holding the
// hidden input. downloadHidden controls the host copy of the new draft hidden.
func (s *Qwen4Session) mtpStepPreparedLocked(token int32, pos int, wantLogits, downloadHidden bool) ([]float32, []float32, error) {
	m := s.model
	if s.mtpPlan == nil {
		plan, err := m.buildMTPPlan(s)
		if err != nil {
			return nil, nil, err
		}
		s.mtpPlan = plan
		s.mtpNextn = make([]float32, m.width.hc)
	}
	if err := s.mtpPlan.Execute(m.stream, token, uint32(pos), wantLogits, m.event); err != nil {
		s.failed = errors.Join(err, m.stream.Synchronize())
		return nil, nil, s.failed
	}
	if err := m.event.Wait(); err != nil {
		s.failed = err
		return nil, nil, err
	}
	s.mtpPos = pos + 1
	var nextn []float32
	if downloadHidden {
		if err := m.device.DownloadFloats(s.mtpNextn, m.act.hNextnOut); err != nil {
			s.failed = err
			return nil, nil, err
		}
		nextn = s.mtpNextn
	}
	if !wantLogits {
		return nil, nextn, nil
	}
	if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
		s.failed = err
		return nil, nil, err
	}
	return s.logits, nextn, nil
}

// mtpStepDraftTokenLocked runs one draft step and returns the device argmax of
// the head. It transfers four bytes instead of a full logit row; the draft
// hidden stays on the device.
func (s *Qwen4Session) mtpStepDraftTokenLocked(token int32, pos int, src *hip.Buffer, srcOff uint64) (int32, error) {
	m := s.model
	if s.closed {
		return 0, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if s.failed != nil {
		return 0, fmt.Errorf("gpu: qwen4exp session needs reset or restore: %w", s.failed)
	}
	if token < 0 || int64(token) >= m.config.VocabSize || pos < 0 || pos >= s.capacity {
		return 0, fmt.Errorf("gpu: invalid MTP token %d or position %d", token, pos)
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.failed = err
		return 0, err
	}
	if src != s.mtpSrc || srcOff != 0 {
		bytes := uint64(m.width.hc) * 4
		if err := m.device.CopyBuffer(m.stream, s.mtpSrc, 0, src, srcOff, bytes, nil); err != nil {
			s.failed = errors.Join(err, m.stream.Synchronize())
			return 0, s.failed
		}
	}
	if s.mtpPlan == nil {
		plan, err := m.buildMTPPlan(s)
		if err != nil {
			return 0, err
		}
		s.mtpPlan = plan
		s.mtpNextn = make([]float32, m.width.hc)
	}
	if err := s.mtpPlan.Execute(m.stream, token, uint32(pos), true, m.event); err != nil {
		s.failed = errors.Join(err, m.stream.Synchronize())
		return 0, s.failed
	}
	if err := m.event.Wait(); err != nil {
		s.failed = err
		return 0, err
	}
	s.mtpPos = pos + 1
	var raw [4]byte
	if err := m.device.Download(raw[:], s.mtpArgmax); err != nil {
		s.failed = err
		return 0, err
	}
	return int32(binary.LittleEndian.Uint32(raw[:])), nil
}

// HNextn returns the target trunk residual captured by the last decode step.
// The MTP draft head consumes it before the head mixer.
func (s *Qwen4Session) HNextn() ([]float32, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if s.closed {
		return nil, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if s.failed != nil {
		return nil, fmt.Errorf("gpu: qwen4exp session needs reset or restore: %w", s.failed)
	}
	if m.config.MTPCompressRatio == 0 {
		return nil, fmt.Errorf("gpu: qwen4exp model has no MTP draft block")
	}
	out := make([]float32, m.width.hc)
	if err := m.device.DownloadFloats(out, m.act.hNextn); err != nil {
		s.failed = err
		return nil, err
	}
	return out, nil
}

// ForwardTrace returns final logits and all four residual streams of each
// layer at the last token. NewSession must enable Trace.
func (s *Qwen4Session) ForwardTrace(tokens []int32) ([]float32, [][]float32, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if err := s.checkTokens(tokens); err != nil {
		return nil, nil, err
	}
	if s.tracePlan == nil {
		return nil, nil, fmt.Errorf("gpu: qwen4exp session has no trace plan")
	}
	for i, token := range tokens {
		last := i == len(tokens)-1
		plan := s.plan
		if last {
			plan = s.tracePlan
		}
		if _, err := s.runStep(token, plan, last, false); err != nil {
			return nil, nil, err
		}
	}
	layers := make([][]float32, len(s.traceBufs))
	for i, buf := range s.traceBufs {
		layers[i] = make([]float32, m.width.hc)
		if err := m.device.DownloadFloats(layers[i], buf); err != nil {
			s.failed = err
			return nil, nil, err
		}
	}
	return s.logits, layers, nil
}

// QSASelection returns one sparse layer's selected KV blocks for the last
// prefill chunk: rows rows of budget selections, in plan row order. NewSession
// must enable TraceQSASelection.
func (s *Qwen4Session) QSASelection(layer, rows int, budget int64) ([]float32, error) {
	if layer < 0 || layer >= len(s.qsaSelTrace) {
		return nil, fmt.Errorf("gpu: QSA trace layer %d out of range", layer)
	}
	if rows <= 0 || budget <= 0 {
		return nil, fmt.Errorf("gpu: invalid QSA trace shape rows=%d budget=%d", rows, budget)
	}
	values := make([]float32, int64(rows)*budget)
	if err := s.model.device.DownloadFloats(values, s.qsaSelTrace[layer]); err != nil {
		s.failed = err
		return nil, err
	}
	return values, nil
}

// ProfileStep consumes one token and reports per-operation device timings.
func (s *Qwen4Session) ProfileStep(token int32) ([]hip.OpTime, error) {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.checkTokens([]int32{token}); err != nil {
		return nil, err
	}
	return s.runStep(token, s.plan, true, true)
}

// Close releases the graph, plans, and session allocations.
func (s *Qwen4Session) Close() error {
	if s == nil {
		return nil
	}
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if s.closed {
		return nil
	}
	m.active--
	return s.release()
}

func (s *Qwen4Session) release() error {
	s.closed = true
	err := errors.Join(s.model.stream.Synchronize(), s.closePrefillPlans())
	if s.graph != nil {
		err = errors.Join(err, s.graph.Close())
		s.graph = nil
	}
	for _, p := range []*hip.Plan{s.tracePlan, s.plan, s.mtpPlan} {
		if p != nil {
			err = errors.Join(err, p.Close())
		}
	}
	for _, p := range []*hip.Plan{s.mtpSavePlan, s.mtpRestorePlan} {
		if p != nil {
			err = errors.Join(err, p.Close())
		}
	}
	for i := len(s.buffers) - 1; i >= 0; i-- {
		err = errors.Join(err, s.buffers[i].Close())
	}
	s.buffers = nil
	return err
}

const qwen4SnapshotMagic = "YQ4S"
const qwen4SnapshotVersion = 1

func (p qwen4StatePart) size() int {
	if p.buf == nil {
		return len(p.prev) * 4
	}
	size := int(p.buf.Bytes())
	if p.ratio > 0 {
		size += 4
	}
	return size
}

// Snapshot serializes non-paged state in the CPU-compatible YQ4S v1 format.
func (s *Qwen4Session) Snapshot() ([]byte, error) {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.snapshot()
}

func (s *Qwen4Session) snapshot() ([]byte, error) {
	if s.closed || s.failed != nil {
		return nil, fmt.Errorf("gpu: qwen4exp session has no valid snapshot state")
	}
	data := make([]byte, s.stateBytes)
	copy(data, qwen4SnapshotMagic)
	binary.LittleEndian.PutUint32(data[4:], qwen4SnapshotVersion)
	off := 8
	for _, p := range s.stateParts {
		part := data[off : off+p.size()]
		off += len(part)
		if p.buf == nil {
			for i, token := range p.prev {
				binary.LittleEndian.PutUint32(part[i*4:], uint32(token))
			}
			continue
		}
		if p.ratio > 0 {
			pos := s.position
			if p.mtp {
				pos = s.mtpPos
			}
			tail := pos % p.ratio
			binary.LittleEndian.PutUint32(part, uint32(tail))
			part = part[4 : 4+tail*int(s.model.config.IndexerHeadDim)*4]
		}
		if len(part) != 0 {
			if err := s.model.device.Download(part, p.buf); err != nil {
				return nil, err
			}
		}
	}
	return data, nil
}

// Restore applies a YQ4S snapshot for the current position.
func (s *Qwen4Session) Restore(data []byte) error {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.restore(data, s.position)
}

// RestoreAt applies a YQ4S snapshot and its position after validating its
// complete layout. The caller supplies matching paged history.
func (s *Qwen4Session) RestoreAt(data []byte, position int) error {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.restore(data, position)
}

func (s *Qwen4Session) restore(data []byte, position int) error {
	if s.closed || position < 0 || position > s.capacity || len(data) != s.stateBytes ||
		string(data[:4]) != qwen4SnapshotMagic || binary.LittleEndian.Uint32(data[4:]) != qwen4SnapshotVersion {
		return fmt.Errorf("gpu: invalid qwen4exp snapshot header, length, or position")
	}
	off := 8
	for _, p := range s.stateParts {
		if p.ratio > 0 && !p.mtp && binary.LittleEndian.Uint32(data[off:]) != uint32(position%p.ratio) {
			return fmt.Errorf("gpu: qwen4exp snapshot indexer tail does not match position %d", position)
		}
		off += p.size()
	}
	off = 8
	for _, p := range s.stateParts {
		part := data[off : off+p.size()]
		off += len(part)
		if p.buf != nil {
			if p.ratio > 0 {
				part = part[4:]
			}
			if err := s.model.device.Upload(p.buf, part); err != nil {
				s.failed = err
				return err
			}
		}
	}
	off = 8
	for _, p := range s.stateParts {
		for i := range p.prev {
			p.prev[i] = int32(binary.LittleEndian.Uint32(data[off+4*i:]))
		}
		off += p.size()
	}
	s.position, s.mtpPos, s.failed = position, position, nil
	return nil
}

// Reset clears non-paged state and rewinds to token zero. Subsequent steps
// rewrite paged rows before they become visible.
func (s *Qwen4Session) Reset() error {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.reset()
}

func (s *Qwen4Session) reset() error {
	if s.closed {
		return fmt.Errorf("gpu: qwen4exp session is closed")
	}
	m := s.model
	for _, p := range s.stateParts {
		if p.buf != nil {
			if err := m.device.Memset(m.stream, p.buf, 0, p.buf.Bytes()); err != nil {
				s.failed = errors.Join(err, m.stream.Synchronize())
				return s.failed
			}
		}
	}
	if err := m.stream.Synchronize(); err != nil {
		s.failed = err
		return err
	}
	for i := range s.plePrev {
		s.plePrev[i] = -1
	}
	s.position, s.mtpPos, s.decodeSteps, s.failed = 0, 0, 0, nil
	return nil
}
