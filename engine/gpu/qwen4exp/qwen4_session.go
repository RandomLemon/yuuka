//go:build hip && linux

package qwen4exp

import (
	"encoding/binary"
	"errors"
	"fmt"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
)

type qwen4StatePart struct {
	buf  *hip.Buffer
	prev []int32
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
	codec                    *modelqwen4exp.SnapshotCodec
	buffers                  []*hip.Buffer
	traceBufs                []*hip.Buffer
	qsaSelTrace              []*hip.Buffer
	plan, tracePlan          *hip.Plan
	mtpPlan                  *hip.Plan
	mtpChainPlan             *hip.Plan
	mtpGraphPlan             *hip.Plan
	mtpGraph                 *hip.Graph
	mtpGraphTried            bool
	mtpSrc                   *hip.Buffer
	mtpPrevDev               *hip.Buffer
	mtpPendingDev            *hip.Buffer
	mtpTargetDev             *hip.Buffer
	mtpDraftTail             *hip.Buffer
	mtpArgmax                *hip.Buffer
	mtpTokenIn               *hip.Buffer
	mtpDraftTokens           *hip.Buffer
	verifyArgmax             *hip.Buffer
	mtpCkpt                  *hip.Buffer
	mtpSavePlan              *hip.Plan
	mtpRestorePlan           *hip.Plan
	mtpCkptPLE               []int32
	mtpCkptPos               int
	mtpCkptMTPPos            int
	mtpPos                   int
	mtpPromptStarted         bool
	mtpReady                 bool
	mtpDecodePrepared        bool
	mtpPrefixResume          bool
	mtpNextn                 []float32
	mtpPending               []float32
	mtpTargetPending         []float32
	mtpLastToken             int32
	prefillPlans             map[prefillPlanKey]*hip.Plan
	diagPlans                map[diagPlanKey]*hip.Plan
	prefillGen               uint64
	graph                    *hip.Graph
	graphTried, graphEnabled bool
	graphRetries             int
	graphLastErr             error
	graphDisabledReason      string
	graphMin, decodeSteps    int
	// stateSeq increments on reset/restore/close to detect session state
	// changes made by reentrant calls during unlocked callback windows.
	stateSeq uint64
	// mtpCkptPlanHook is a test-only fault-injection hook for plan creation
	// during MTP target checkpoint initialization (nil uses device.NewPlan).
	mtpCkptPlanHook func() (*hip.Plan, error)
	logits          []float32
	closed          bool
	failed          error
}

// NewSession binds the table and optional YQ4S snapshot at position. The
// snapshot excludes KV and completed indexer keys, which must be in the table.
func (m *Qwen4Model) NewSession(table *memory.Table, position int, state []byte, opts core.SessionOptions) (_ *Qwen4Session, err error) {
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
	n := len(m.config.AllRatios())
	graphEnabled, err := core.ResolveSessionGraphMode(m.opts.EnableGraph, opts)
	if err != nil {
		return nil, err
	}
	s := &Qwen4Session{
		model: m, capacity: capacity, tableBlocks: (capacity-1)/m.blockSize + 1,
		conv: make([]*hip.Buffer, n), recState: make([]*hip.Buffer, n),
		idxTail: make([]*hip.Buffer, n), pleConv: make([]*hip.Buffer, n),
		graphEnabled: graphEnabled, graphMin: opts.GraphMinSteps,
		logits: make([]float32, m.config.VocabSize),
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
	if s.plan, err = m.buildDecodePlan(&qwen4PlanBuildContext{}, s, false); err != nil {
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
		if s.tracePlan, err = m.buildDecodePlan(&qwen4PlanBuildContext{}, s, true); err != nil {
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
	codec, err := modelqwen4exp.NewSnapshotCodec(c)
	if err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	s.codec = codec
	add := func(dst **hip.Buffer, bytes uint64) error {
		buf, err := s.alloc(bytes)
		if err != nil {
			return err
		}
		*dst = buf
		s.stateParts = append(s.stateParts, qwen4StatePart{buf: buf})
		return nil
	}
	for _, part := range codec.Parts() {
		switch part.Kind {
		case modelqwen4exp.SnapshotPLEHistory:
			if s.plePrev != nil {
				return fmt.Errorf("gpu: qwen4exp decode supports one PLE history component")
			}
			s.plePrev = make([]int32, part.Size/4)
			s.pleRowIDs = make([]uint64, c.PLE.HeadCount)
			s.pleStageHost = make([]byte, uint64(c.PLE.HeadCount)*m.pleRowBytes)
			s.stateParts = append(s.stateParts, qwen4StatePart{prev: s.plePrev})
		case modelqwen4exp.SnapshotPLEConvolution:
			if err := add(&s.pleConv[part.Layer], uint64(part.Size)); err != nil {
				return err
			}
		case modelqwen4exp.SnapshotIndexerTail:
			if err := add(&s.idxTail[part.Layer], uint64(part.Size-4)); err != nil {
				return err
			}
		case modelqwen4exp.SnapshotRecurrentConvolution:
			if err := add(&s.conv[part.Layer], uint64(part.Size)); err != nil {
				return err
			}
		case modelqwen4exp.SnapshotRecurrentState:
			if err := add(&s.recState[part.Layer], uint64(part.Size)); err != nil {
				return err
			}
		}
	}
	return nil
}

// MTPAvailable reports whether this session's model loaded an MTP draft block.
func (s *Qwen4Session) MTPAvailable() bool {
	return s.model != nil && s.model.HasMTP()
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

// syncBothStreams synchronizes the main and the side model stream. It is a
// variable so a test can observe which synchronization a failure path performs
// without depending on device timing.
var syncBothStreams = func(m *Qwen4Model) error { return m.synchronizeStreams() }

// failLocked records a sticky session failure after synchronizing both model
// streams, so in-flight device work of the failed submission - including a
// shared-expert side-stream range - has finished before callers Close, Reset,
// or reuse KV and state buffers. It returns the recorded failure. stepMu must
// be held.
//
// Every path that records a failure must go through this helper: it is the
// single owner of the sticky-failure contract.
func (s *Qwen4Session) failLocked(err error) error {
	s.failed = errors.Join(err, syncBothStreams(s.model))
	if s.failed == nil {
		s.failed = s.failLocked(errors.New("gpu: qwen4exp session failed"))
	}
	return s.failed
}

// stickyLocked reports the sticky session failure with one message, or nil when
// the session has not failed. stepMu must be held.
func (s *Qwen4Session) stickyLocked() error {
	if s.failed == nil {
		return nil
	}
	return fmt.Errorf("gpu: qwen4exp session needs reset or restore after execution failure: %w", s.failed)
}

func (s *Qwen4Session) checkTokens(tokens []int32) error {
	if s.closed {
		return fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if err := s.stickyLocked(); err != nil {
		return err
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

// clearMTPPromptLocked drops any prompt-boundary draft state when the session is
// driven through the plain target-only Prefill/Decode surface. It requires the
// model lock.
func (s *Qwen4Session) clearMTPPromptLocked() {
	s.mtpPromptStarted = false
	s.mtpReady = false
	s.mtpDecodePrepared = false
	s.mtpPrefixResume = false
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
		// Capture does not execute the plan. Direct execution is safe if
		// capture is unavailable, using the same already-staged PLE rows.
		var g *hip.Graph
		var captureErr error
		if plan.HasParallel() && m.sideStream != nil {
			g, captureErr = plan.CaptureGraphParallel(m.stream, m.sideStream, s.dyn, true)
		} else {
			g, captureErr = plan.CaptureGraph(m.stream, s.dyn, true)
		}
		s.noteGraphCaptureLocked(g, captureErr)
	}
	var times []hip.OpTime
	var err error
	replayed := false
	if decode && s.graph != nil {
		replayed, err = s.replayGraph(token)
	}
	if !replayed && err == nil {
		parallel := plan.HasParallel() && m.sideStream != nil
		if profile {
			if parallel {
				times, err = plan.ExecuteProfiledParallel(m.stream, m.sideStream, token,
					uint32(s.position), tail, m.event)
			} else {
				times, err = plan.ExecuteProfiled(m.stream, token, uint32(s.position), tail, m.event)
			}
		} else {
			if parallel {
				err = plan.ExecuteParallel(m.stream, m.sideStream, token,
					uint32(s.position), tail, m.event)
			} else {
				err = plan.Execute(m.stream, token, uint32(s.position), tail, m.event)
			}
		}
		if err == nil {
			err = m.event.Wait()
		}
	}
	if err != nil {
		s.failed = s.failLocked(err)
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
			s.failed = s.failLocked(err)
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
		s.noteGraphReplayFailureLocked(errors.Join(err, cleanupErr))
		return false, errors.Join(err, cleanupErr)
	}
	s.noteGraphReplayFailureLocked(err)
	return false, nil
}

const qwen4GraphMaxCaptureRetries = 1

// noteGraphCaptureLocked applies the decode graph capture state transition
// under m.stepMu. State machine:
//   - capture succeeded (g != nil, err == nil): install g, set graphTried so no
//     recapture happens while a live graph exists, clear error/reason;
//   - capture returned hip.ErrUnsupported: permanent capability limitation, set
//     graphTried immediately and record graphDisabledReason (no retry);
//   - other (possibly transient) error: keep graphTried false and increment
//     graphRetries until qwen4GraphMaxCaptureRetries is exceeded, then set
//     graphTried and record graphDisabledReason permanently for the session.
//
// graphTried is only set once capture will no longer be attempted; a failed
// capture never installs a partial graph. Direct plan execution remains the
// fallback in all failure cases.
func (s *Qwen4Session) noteGraphCaptureLocked(g *hip.Graph, err error) {
	if err == nil && g != nil {
		s.graph = g
		s.graphTried = true
		s.graphLastErr = nil
		s.graphDisabledReason = ""
		return
	}
	if err == nil {
		err = errors.New("graph capture returned nil graph without error")
	}
	s.graphLastErr = err
	if errors.Is(err, hip.ErrUnsupported) {
		s.graphTried = true
		s.graphDisabledReason = fmt.Sprintf("graph capture unsupported: %v", err)
		return
	}
	if s.graphRetries >= qwen4GraphMaxCaptureRetries {
		s.graphTried = true
		s.graphDisabledReason = fmt.Sprintf("graph capture failed after %d attempts: %v", s.graphRetries+1, err)
		return
	}
	s.graphRetries++
	s.graphTried = false
}

// noteGraphReplayFailureLocked retires the graph handle after a failed replay
// and records the failure for diagnostics; subsequent steps run direct plans.
func (s *Qwen4Session) noteGraphReplayFailureLocked(err error) {
	s.graph = nil
	s.graphTried = true
	s.graphLastErr = err
	s.graphDisabledReason = fmt.Sprintf("graph replay failed; retired graph and fell back to direct plan: %v", err)
}

// GraphDiagnostics reports graph activity, whether capture is retired for this
// session (graphTried), the last disable reason, and the last capture/replay
// error recorded. Safe for concurrent callers (acquires m.stepMu).
func (s *Qwen4Session) GraphDiagnostics() (active, tried bool, disabledReason string, lastErr error) {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.graph != nil, s.graphTried, s.graphDisabledReason, s.graphLastErr
}

// Decode consumes one token and returns logits owned by the session.
func (s *Qwen4Session) Decode(token int32) ([]float32, error) {
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.checkTokens([]int32{token}); err != nil {
		return nil, err
	}
	s.clearMTPPromptLocked()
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
	for _, dst := range []**hip.Buffer{&s.mtpSrc, &s.mtpPrevDev, &s.mtpPendingDev, &s.mtpTargetDev} {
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
	// The device draft chain passes each step's chosen token to the next
	// step's embedding through mtpTokenIn and keeps every proposed token in
	// mtpDraftTokens until one host download after the chain finishes.
	if s.mtpTokenIn, err = s.alloc(4); err != nil {
		return err
	}
	if err := m.device.Memset(m.stream, s.mtpTokenIn, 0, 4); err != nil {
		return errors.Join(err, m.stream.Synchronize())
	}
	if s.mtpDraftTokens, err = s.alloc(argmaxBytes); err != nil {
		return err
	}
	if s.verifyArgmax, err = s.alloc(argmaxBytes); err != nil {
		return err
	}
	// The draft indexer tail checkpoint is kept on the device so a cycle rollback
	// copies it on the model stream instead of stalling on a host round trip.
	block := int(m.config.BlockCount)
	if tail := s.idxTail[block]; tail != nil {
		if s.mtpDraftTail, err = s.alloc(tail.Bytes()); err != nil {
			return err
		}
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
	if err := s.stickyLocked(); err != nil {
		return nil, nil, err
	}
	if token < 0 || int64(token) >= m.config.VocabSize || pos < 0 || pos >= s.capacity {
		return nil, nil, fmt.Errorf("gpu: invalid MTP token %d or position %d", token, pos)
	}
	if len(hNextn) != int(m.width.hc) {
		return nil, nil, fmt.Errorf("gpu: MTP hidden state has %d values, want %d", len(hNextn), m.width.hc)
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.failed = s.failLocked(err)
		return nil, nil, err
	}
	if err := m.device.UploadFloats(s.mtpSrc, hNextn); err != nil {
		s.failed = s.failLocked(err)
		return nil, nil, err
	}
	return s.mtpStepPreparedLocked(token, pos, wantLogits, true)
}

// mtpStepPreparedLocked runs the draft plan with s.mtpSrc already holding the
// hidden input. downloadHidden controls the host copy of the new draft hidden.
func (s *Qwen4Session) mtpStepPreparedLocked(token int32, pos int, wantLogits, downloadHidden bool) ([]float32, []float32, error) {
	m := s.model
	if s.mtpPlan == nil {
		plan, err := m.buildMTPPlan(&qwen4PlanBuildContext{}, s)
		if err != nil {
			return nil, nil, err
		}
		s.mtpPlan = plan
		s.mtpNextn = make([]float32, m.width.hc)
	}
	if err := s.mtpPlan.Execute(m.stream, token, uint32(pos), wantLogits, m.event); err != nil {
		s.failed = s.failLocked(err)
		return nil, nil, s.failed
	}
	if err := m.event.Wait(); err != nil {
		s.failed = s.failLocked(err)
		return nil, nil, err
	}
	s.mtpPos = pos + 1
	var nextn []float32
	if downloadHidden {
		if err := m.device.DownloadFloats(s.mtpNextn, m.act.hNextnOut); err != nil {
			s.failed = s.failLocked(err)
			return nil, nil, err
		}
		nextn = s.mtpNextn
	}
	if !wantLogits {
		return nil, nextn, nil
	}
	if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
		s.failed = s.failLocked(err)
		return nil, nil, err
	}
	return s.logits, nextn, nil
}

// mtpStepDraftTokenLocked runs one draft step and returns the device argmax of
// the head. It transfers four bytes instead of a full logit row; the draft
// hidden stays on the device.
func (s *Qwen4Session) mtpStepDraftTokenLocked(token int32, pos int, src *hip.Buffer, srcOff uint64) (int32, error) {
	tok, _, err := s.mtpStepDraftTokenRunLocked(token, pos, src, srcOff, false)
	return tok, err
}

// mtpStepDraftTokenRunLocked is mtpStepDraftTokenLocked with optional per-op
// timing for the diagnostic profile.
func (s *Qwen4Session) mtpStepDraftTokenRunLocked(token int32, pos int, src *hip.Buffer, srcOff uint64, profile bool) (int32, []hip.OpTime, error) {
	m := s.model
	if s.closed {
		return 0, nil, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if err := s.stickyLocked(); err != nil {
		return 0, nil, err
	}
	if token < 0 || int64(token) >= m.config.VocabSize || pos < 0 || pos >= s.capacity {
		return 0, nil, fmt.Errorf("gpu: invalid MTP token %d or position %d", token, pos)
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.failed = s.failLocked(err)
		return 0, nil, err
	}
	if src != s.mtpSrc || srcOff != 0 {
		bytes := uint64(m.width.hc) * 4
		if err := m.device.CopyBuffer(m.stream, s.mtpSrc, 0, src, srcOff, bytes, nil); err != nil {
			s.failed = s.failLocked(err)
			return 0, nil, s.failed
		}
	}
	if s.mtpPlan == nil {
		plan, err := m.buildMTPPlan(&qwen4PlanBuildContext{}, s)
		if err != nil {
			return 0, nil, err
		}
		s.mtpPlan = plan
		s.mtpNextn = make([]float32, m.width.hc)
	}
	var ops []hip.OpTime
	var err error
	if profile {
		ops, err = s.mtpPlan.ExecuteProfiled(m.stream, token, uint32(pos), true, m.event)
		if err == nil {
			err = m.event.Wait()
		}
	} else {
		err = s.mtpPlan.Execute(m.stream, token, uint32(pos), true, m.event)
		if err == nil {
			err = m.event.Wait()
		}
	}
	if err != nil {
		s.failed = s.failLocked(err)
		return 0, nil, s.failed
	}
	s.mtpPos = pos + 1
	var raw [4]byte
	if err := m.device.Download(raw[:], s.mtpArgmax); err != nil {
		s.failed = s.failLocked(err)
		return 0, nil, err
	}
	return int32(binary.LittleEndian.Uint32(raw[:])), ops, nil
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
	if err := s.stickyLocked(); err != nil {
		return nil, err
	}
	if m.config.MTPCompressRatio == 0 {
		return nil, fmt.Errorf("gpu: qwen4exp model has no MTP draft block")
	}
	out := make([]float32, m.width.hc)
	if err := m.device.DownloadFloats(out, m.act.hNextn); err != nil {
		s.failed = s.failLocked(err)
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
	s.clearMTPPromptLocked()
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
			s.failed = s.failLocked(err)
			return nil, nil, err
		}
	}
	return s.logits, layers, nil
}

// QSASelection returns one sparse layer's selected KV blocks for the last
// prefill chunk: rows rows of budget selections, in plan row order. NewSession
// must enable TraceQSASelection.
func (s *Qwen4Session) QSASelection(layer, rows int, budget int64) ([]float32, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if s.closed {
		return nil, fmt.Errorf("gpu: qwen4exp session is closed")
	}
	if err := s.stickyLocked(); err != nil {
		return nil, err
	}
	if layer < 0 || layer >= len(s.qsaSelTrace) {
		return nil, fmt.Errorf("gpu: QSA trace layer %d out of range", layer)
	}
	if rows <= 0 || budget <= 0 {
		return nil, fmt.Errorf("gpu: invalid QSA trace shape rows=%d budget=%d", rows, budget)
	}
	values := make([]float32, int64(rows)*budget)
	if err := m.device.DownloadFloats(values, s.qsaSelTrace[layer]); err != nil {
		s.failed = s.failLocked(err)
		return nil, s.failed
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
	s.clearMTPPromptLocked()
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
	err := errors.Join(s.model.synchronizeStreams(), s.closePrefillPlans())
	if s.graph != nil {
		err = errors.Join(err, s.graph.Close())
		s.graph = nil
	}
	if s.mtpGraph != nil {
		err = errors.Join(err, s.mtpGraph.Close())
		s.mtpGraph = nil
	}
	for _, p := range []*hip.Plan{s.tracePlan, s.plan, s.mtpPlan, s.mtpChainPlan, s.mtpGraphPlan} {
		if p != nil {
			err = errors.Join(err, p.Close())
		}
	}
	for _, p := range []*hip.Plan{s.mtpSavePlan, s.mtpRestorePlan} {
		if p != nil {
			err = errors.Join(err, p.Close())
		}
	}
	s.mtpCkpt, s.mtpSavePlan, s.mtpRestorePlan = nil, nil, nil
	for i := len(s.buffers) - 1; i >= 0; i-- {
		err = errors.Join(err, s.buffers[i].Close())
	}
	s.buffers = nil
	s.stateSeq++
	return err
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
	data := s.codec.Buffer()
	for i, part := range s.codec.Parts() {
		p := s.stateParts[i]
		payload := data[s.codec.Offset(i) : s.codec.Offset(i)+part.Size]
		if part.Kind == modelqwen4exp.SnapshotPLEHistory {
			for j, token := range p.prev {
				binary.LittleEndian.PutUint32(payload[4*j:], uint32(token))
			}
			continue
		}
		if part.Kind == modelqwen4exp.SnapshotIndexerTail {
			pos := s.position
			if part.MTP {
				pos = s.mtpPos
			}
			tail := pos % part.Ratio
			modelqwen4exp.PutIndexerTailLength(payload, tail)
			payload = payload[4 : 4+tail*int(s.model.config.IndexerHeadDim)*4]
		}
		if len(payload) != 0 {
			if err := s.model.device.Download(payload, p.buf); err != nil {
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
	if s.closed || position < 0 || position > s.capacity {
		return fmt.Errorf("gpu: invalid qwen4exp snapshot position %d", position)
	}
	var mtpState *qwen4MTPPrefixState
	if len(data) >= 4 && string(data[:4]) == mtpPrefixMagic {
		parsed, ok := decodeQwen4MTPPrefixSnapshot(data)
		if !ok {
			return fmt.Errorf("gpu: invalid MTP prefix snapshot")
		}
		if parsed.mtpPos != position-1 || position <= 0 {
			return fmt.Errorf("gpu: MTP prefix snapshot position %d does not precede restore position %d",
				parsed.mtpPos, position)
		}
		hc := int(s.model.width.hc)
		if len(parsed.pending) != hc || len(parsed.targetPending) != hc {
			return fmt.Errorf("gpu: MTP prefix snapshot hidden rows have %d values, want %d",
				len(parsed.pending), hc)
		}
		if parsed.lastToken < 0 || int64(parsed.lastToken) >= s.model.config.VocabSize {
			return fmt.Errorf("gpu: MTP prefix snapshot token %d is out of range", parsed.lastToken)
		}
		mtpState = &parsed
		data = parsed.yq4s
	}
	if err := s.codec.Validate(data, position); err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	for i, part := range s.codec.Parts() {
		p := s.stateParts[i]
		payload := data[s.codec.Offset(i) : s.codec.Offset(i)+part.Size]
		switch part.Kind {
		case modelqwen4exp.SnapshotPLEHistory:
			for j := range p.prev {
				p.prev[j] = int32(binary.LittleEndian.Uint32(payload[4*j:]))
			}
		case modelqwen4exp.SnapshotIndexerTail:
			if err := s.model.device.Upload(p.buf, payload[4:]); err != nil {
				s.failed = s.failLocked(err)
				return err
			}
		default:
			if err := s.model.device.Upload(p.buf, payload); err != nil {
				s.failed = s.failLocked(err)
				return err
			}
		}
	}
	s.position, s.mtpPos, s.failed = position, position, nil
	s.mtpPromptStarted, s.mtpReady, s.mtpDecodePrepared, s.mtpPrefixResume = false, false, false, false
	s.stateSeq++
	if mtpState != nil {
		s.mtpPos = mtpState.mtpPos
		s.mtpLastToken = mtpState.lastToken
		s.mtpPending = append(s.mtpPending[:0], mtpState.pending...)
		s.mtpTargetPending = append(s.mtpTargetPending[:0], mtpState.targetPending...)
		s.mtpReady, s.mtpPrefixResume = true, true
	}
	return nil
}

// Reset clears non-paged state and rewinds to token zero. Subsequent steps
// rewrite paged rows before they become visible.
func (s *Qwen4Session) Reset() error {
	if s == nil || s.model == nil {
		return fmt.Errorf("gpu: session is closed")
	}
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
				s.failed = s.failLocked(err)
				return s.failed
			}
		}
	}
	if err := m.synchronizeStreams(); err != nil {
		s.failed = s.failLocked(err)
		return err
	}
	for i := range s.plePrev {
		s.plePrev[i] = -1
	}
	s.position, s.mtpPos, s.decodeSteps, s.failed = 0, 0, 0, nil
	s.mtpPromptStarted, s.mtpReady, s.mtpDecodePrepared, s.mtpPrefixResume = false, false, false, false
	s.stateSeq++
	// A session reset starts a fresh capture budget when no live graph exists.
	if s.graph == nil {
		s.graphTried = false
		s.graphRetries = 0
		s.graphDisabledReason = ""
		s.graphLastErr = nil
	}
	return nil
}
