//go:build hip && linux

package qwen35

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/memory"
)

// Session binds one block table and recurrent state to the shared model.
// Sessions must not execute concurrently; the model stream and activations are
// shared.
type Session struct {
	model    *Model
	table    *memory.Table
	capacity int
	position int
	tableBuf *hip.Buffer
	dyn      *hip.Buffer

	conv     []*hip.Buffer
	recState []*hip.Buffer

	plan      *hip.Plan
	tracePlan *hip.Plan
	traceBufs []*hip.Buffer

	prefillPlans map[int]*hip.Plan
	prefillGen   int64
	logitsPlan   *hip.Plan
	logitsRows   int

	// graphPolicy owns the decode-graph capture and replay state machine:
	// whether a step may capture, what a capture or replay outcome means, and
	// the diagnostics. The session keeps the plan, stream, and replay.
	graphPolicy core.GraphPolicy
	decodeSteps int

	logits []float32
	// gate owns the closed state and the sticky failure: once a
	// submission/completion/transfer failure is recorded, public operations
	// return it until Reset or Restore succeeds. Guarded by model.stepMu like
	// position and decodeSteps.
	gate core.SessionGate
}

// NewSession allocates per-request state and builds the decode plan.
func (m *Model) NewSession(table *memory.Table, position int, state []byte, opts core.SessionOptions) (_ *Session, err error) {
	if m == nil {
		return nil, fmt.Errorf("gpu: model is closed")
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return nil, fmt.Errorf("gpu: model is closed")
	}
	if table == nil {
		return nil, fmt.Errorf("gpu: block table is required")
	}
	if table.Allocator() != m.alloc {
		return nil, fmt.Errorf("gpu: block table must come from the model allocator")
	}
	capacity := opts.Capacity
	if capacity <= 0 {
		capacity = table.Bytes()
	}
	if capacity <= 0 || capacity > table.Bytes() {
		return nil, fmt.Errorf("gpu: capacity %d is not mapped by the block table", capacity)
	}
	if capacity > m.config.ContextLength {
		return nil, fmt.Errorf("gpu: capacity %d exceeds model context %d", capacity, m.config.ContextLength)
	}
	if position < 0 || position > capacity {
		return nil, fmt.Errorf("gpu: position %d is outside capacity %d", position, capacity)
	}
	if position != 0 && len(state) == 0 {
		return nil, fmt.Errorf("gpu: position %d requires a state snapshot", position)
	}
	nblocks := (capacity + m.blockSize - 1) / m.blockSize
	blocks := table.Blocks()
	if len(blocks) < nblocks {
		return nil, fmt.Errorf("gpu: block table maps %d blocks, need %d", len(blocks), nblocks)
	}
	ids := make([]int32, nblocks)
	seen := make(map[int]bool, nblocks)
	for i := range ids {
		id := blocks[i]
		if id < 0 || id >= m.blocks || seen[id] {
			return nil, fmt.Errorf("gpu: invalid or repeated page %d", id)
		}
		ids[i], seen[id] = int32(id), true
	}
	graphEnabled, err := core.ResolveSessionGraphMode(false, opts)
	if err != nil {
		return nil, err
	}
	s := &Session{
		gate: core.NewSessionGate("gpu: session is closed",
			"gpu: session needs Reset after failure", "gpu: session failed"),
		model:        m,
		table:        table,
		capacity:     capacity,
		position:     position,
		conv:         make([]*hip.Buffer, m.config.BlockCount),
		recState:     make([]*hip.Buffer, m.config.BlockCount),
		prefillPlans: make(map[int]*hip.Plan),
		// qwen35 keeps its current behavior by configuration: one capture
		// attempt and no re-arm after a reset.
		graphPolicy: core.NewGraphPolicy(graphEnabled, opts.GraphMinSteps, 0, false),
		logits:      make([]float32, m.config.VocabSize),
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.release())
		}
	}()
	if err := s.allocState(); err != nil {
		return nil, err
	}
	buf, err := m.allocTransient(uint64(len(ids)) * 4)
	if err != nil {
		return nil, err
	}
	s.tableBuf = buf
	if err := m.device.UploadInt32(buf, ids); err != nil {
		return nil, err
	}
	dyn, err := m.allocTransient(8)
	if err != nil {
		return nil, err
	}
	s.dyn = dyn
	if len(state) > 0 {
		if err := s.restoreLocked(state); err != nil {
			return nil, err
		}
	}
	plan, err := m.buildDecodePlan(s, false)
	if err != nil {
		return nil, err
	}
	s.plan = plan
	if opts.Trace {
		s.traceBufs = make([]*hip.Buffer, m.config.BlockCount)
		for i := range s.traceBufs {
			buf, err := m.allocTransient(uint64(m.config.HiddenSize) * 4)
			if err != nil {
				return nil, err
			}
			s.traceBufs[i] = buf
		}
		tracePlan, err := m.buildDecodePlan(s, true)
		if err != nil {
			return nil, err
		}
		s.tracePlan = tracePlan
	}
	m.active++
	return s, nil
}

func (s *Session) allocState() error {
	cfg := s.model.config
	convDim := uint64(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)
	convBytes := uint64(cfg.SSMConvKernel-1) * convDim * 4
	recBytes := uint64(cfg.SSMTimeStepRank*cfg.SSMStateSize*cfg.SSMStateSize) * 4
	for i := range cfg.BlockCount {
		if !cfg.IsRecurrent(i) {
			continue
		}
		conv, err := s.model.allocTransient(convBytes)
		if err != nil {
			return err
		}
		rec, err := s.model.allocTransient(recBytes)
		if err != nil {
			return err
		}
		if err := s.model.device.Memset(s.model.stream, conv, 0, convBytes); err != nil {
			return err
		}
		if err := s.model.device.Memset(s.model.stream, rec, 0, recBytes); err != nil {
			return err
		}
		s.conv[i] = conv
		s.recState[i] = rec
	}
	return s.model.stream.Synchronize()
}

// Capacity returns the reserved positions.
func (s *Session) Capacity() int { return s.capacity }

// Position returns the next absolute token position.
func (s *Session) Position() int {
	if s == nil || s.model == nil {
		return 0
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.position
}

// GraphActive reports whether a captured graph is currently installed.
func (s *Session) GraphActive() bool {
	if s == nil || s.model == nil {
		return false
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.graphPolicy.Active()
}

// GraphDiagnostics reports graph activity, whether capture is retired for this
// session, the last disable reason, and the last capture/replay error recorded.
// Safe for concurrent callers (acquires model.stepMu).
func (s *Session) GraphDiagnostics() (active, tried bool, disabledReason string, lastErr error) {
	if s == nil || s.model == nil {
		return false, false, "", nil
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	d := s.graphPolicy.Diagnostics()
	return d.Active, d.Retired, d.DisabledReason, d.LastErr
}

// syncFailure is the synchronization every recorded failure performs, so
// in-flight device work of the failed submission has finished before callers
// Close, Reset, or reuse KV/state buffers. core.SessionGate injects it.
func (s *Session) syncFailure() error {
	return s.model.stream.Synchronize()
}

// Prefill processes prompt tokens. final selects whether the output logits are
// required and whether the plan tail runs.
func (s *Session) Prefill(tokens []int32, final bool) ([]float32, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("gpu: empty token sequence")
	}
	for _, token := range tokens {
		if token < 0 || int(token) >= s.model.config.VocabSize {
			return nil, fmt.Errorf("gpu: token id %d is out of range", token)
		}
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckReady(); err != nil {
		return nil, err
	}
	if s.position+len(tokens) > s.capacity {
		return nil, fmt.Errorf("gpu: token sequence exceeds remaining context")
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	for start := 0; start < len(tokens); {
		n := s.model.prefillRows
		if remaining := len(tokens) - start; remaining < n {
			n = remaining
		}
		plan, err := s.prefillPlan(n)
		if err != nil {
			return nil, fmt.Errorf("build prefill plan for %d rows: %w", n, err)
		}
		if err := s.model.device.UploadInt32(s.model.prefill.tokens, tokens[start:start+n]); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, s.gate.Err()
		}
		last := final && start+n == len(tokens)
		if err := plan.Execute(s.model.stream, 0, uint32(s.position), last, s.model.event); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, s.gate.Err()
		}
		if err := s.model.event.Wait(); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, s.gate.Err()
		}
		s.position += n
		start += n
	}
	if !final {
		return nil, nil
	}
	if err := s.model.device.DownloadFloats(s.logits, s.model.act.logits); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	return s.logits, nil
}

// PrefillLogits processes tokens and returns logits for every position. It is
// used by speculative verification and accepts at most maxSpecDraft tokens.
func (s *Session) PrefillLogits(tokens []int32) ([][]float32, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("gpu: empty token sequence")
	}
	if len(tokens) > maxSpecDraft {
		return nil, fmt.Errorf("gpu: %d speculative tokens exceed %d", len(tokens), maxSpecDraft)
	}
	if len(tokens) > s.model.prefillRows {
		return nil, fmt.Errorf("gpu: %d speculative tokens exceed prefill chunk %d",
			len(tokens), s.model.prefillRows)
	}
	for _, token := range tokens {
		if token < 0 || int(token) >= s.model.config.VocabSize {
			return nil, fmt.Errorf("gpu: token id %d is out of range", token)
		}
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckReady(); err != nil {
		return nil, err
	}
	if s.position+len(tokens) > s.capacity {
		return nil, fmt.Errorf("gpu: speculative tokens exceed remaining context")
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	if s.logitsPlan == nil || s.logitsRows != len(tokens) {
		if s.logitsPlan != nil {
			if err := s.logitsPlan.Close(); err != nil {
				return nil, fmt.Errorf("close speculative prefill plan: %w", err)
			}
			s.logitsPlan = nil
		}
		plan, err := s.model.buildPrefillPlan(s, len(tokens), prefillAllLogits)
		if err != nil {
			return nil, err
		}
		s.logitsPlan = plan
		s.logitsRows = len(tokens)
	}
	if err := s.model.device.UploadInt32(s.model.prefill.tokens, tokens); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	if err := s.logitsPlan.Execute(s.model.stream, 0, uint32(s.position), true, s.model.event); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	if err := s.model.event.Wait(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	s.position += len(tokens)
	out := make([][]float32, len(tokens))
	buf := make([]float32, s.model.config.VocabSize)
	for row := range tokens {
		offset := uint64(row) * uint64(s.model.config.VocabSize) * 4
		if err := s.model.device.DownloadFloatsAt(buf, s.model.specLogits, offset); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, s.gate.Err()
		}
		out[row] = append([]float32(nil), buf...)
	}
	return out, nil
}

// SetPosition restores the absolute position after a speculative rollback.
// It fails on a closed or sticky-failed session (Restore clears failure first).
func (s *Session) SetPosition(position int) error {
	if s == nil || s.model == nil {
		return fmt.Errorf("gpu: session is closed")
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckReady(); err != nil {
		return err
	}
	if position < 0 || position > s.capacity {
		return fmt.Errorf("gpu: position %d is outside capacity %d", position, s.capacity)
	}
	s.position = position
	return nil
}

func (s *Session) syncPrefillPlans() error {
	if s.prefillGen == s.model.prefillGen {
		return nil
	}
	err := core.ClosePlans(s.prefillPlans)
	s.prefillPlans = make(map[int]*hip.Plan)
	if s.logitsPlan != nil {
		err = errors.Join(err, s.logitsPlan.Close())
		s.logitsPlan = nil
		s.logitsRows = 0
	}
	s.prefillGen = s.model.prefillGen
	return err
}

func (s *Session) prefillPlan(rows int) (*hip.Plan, error) {
	if plan, ok := s.prefillPlans[rows]; ok {
		return plan, nil
	}
	plan, err := s.model.buildPrefillPlan(s, rows, prefillLastLogit)
	if err != nil {
		return nil, err
	}
	s.prefillPlans[rows] = plan
	return plan, nil
}

// Decode feeds one token and returns next-position logits. Graph replay is
// attempted first and falls back to normal submission on launch failure when
// dropGraph can safely synchronize; completion failures mark sticky failed.
func (s *Session) Decode(token int32) ([]float32, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	if token < 0 || int(token) >= s.model.config.VocabSize {
		return nil, fmt.Errorf("gpu: token id %d is out of range", token)
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckReady(); err != nil {
		return nil, err
	}
	if s.position >= s.capacity {
		return nil, fmt.Errorf("gpu: context capacity %d exhausted", s.capacity)
	}
	defer func() { s.decodeSteps++ }()

	if s.graphPolicy.Active() {
		ok, err := s.replayGraph(token)
		if err != nil {
			return nil, err
		}
		if ok {
			return s.logits, nil
		}
	}
	if s.graphPolicy.ShouldCapture(s.decodeSteps) {
		graph, captureErr := s.plan.CaptureGraph(s.model.stream, s.dyn, true)
		s.graphPolicy.NoteCapture(graph, captureErr)
		if captureErr == nil {
			ok, replayErr := s.replayGraph(token)
			if replayErr != nil {
				return nil, replayErr
			}
			if ok {
				return s.logits, nil
			}
		}
	}
	if err := s.plan.Execute(s.model.stream, token, uint32(s.position), true, s.model.event); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	if err := s.model.event.Wait(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	s.position++
	if err := s.model.device.DownloadFloats(s.logits, s.model.act.logits); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	return s.logits, nil
}

// replayGraph separates graph launch from completion so a submitted token is
// never executed again through the direct plan. Requires model.stepMu held.
func (s *Session) replayGraph(token int32) (bool, error) {
	needed := (s.position + 1 + s.model.blockSize - 1) / s.model.blockSize
	if needed > s.table.Len() {
		if err := s.dropGraph(nil); err != nil {
			// dropGraph already synchronized, so the failure is recorded without
			// a second synchronization.
			return false, fmt.Errorf("gpu: graph drop synchronize failed: %w", s.gate.Record(err))
		}
		return false, nil
	}
	m := s.model
	err := m.device.SetDynamic(m.stream, s.dyn, token, uint32(s.position))
	if err == nil {
		err = s.graphPolicy.Graph().Replay(m.stream, nil)
	}
	if err != nil {
		if cleanup := s.dropGraph(err); cleanup != nil {
			return false, s.gate.Record(fmt.Errorf("gpu: graph cleanup failed; reset is required: %w",
				errors.Join(err, cleanup)))
		}
		return false, nil
	}
	if err = m.stream.Synchronize(); err == nil {
		err = m.device.DownloadFloats(s.logits, m.act.logits)
	}
	if err != nil {
		cleanup := s.dropGraph(err)
		return false, s.gate.Record(fmt.Errorf("gpu: graph completion failed; reset is required: %w",
			errors.Join(err, cleanup)))
	}
	s.position++
	return true, nil
}

// dropGraph retires the captured graph and closes it after synchronizing the
// model stream. reason is why capture stops: a non-nil reason is recorded as a
// replay failure, and a nil reason is a deliberate drop because the block table
// no longer covers the next position.
func (s *Session) dropGraph(reason error) error {
	err := s.model.stream.Synchronize()
	if g := s.graphPolicy.Retire(); g != nil {
		err = errors.Join(err, g.Close())
	}
	if reason != nil {
		s.graphPolicy.NoteReplayFailure(reason)
	} else {
		s.graphPolicy.Disable("graph dropped: the block table no longer covers the next position")
	}
	return err
}

// Snapshot serializes recurrent state. Full-attention KV is not copied.
func (s *Session) Snapshot() ([]byte, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckReady(); err != nil {
		return nil, err
	}
	total := 0
	for i := range s.conv {
		if s.conv[i] != nil {
			total += int(s.conv[i].Bytes())
		}
		if s.recState[i] != nil {
			total += int(s.recState[i].Bytes())
		}
	}
	data := make([]byte, total)
	offset := 0
	for i := range s.conv {
		for _, buf := range []*hip.Buffer{s.conv[i], s.recState[i]} {
			if buf == nil {
				continue
			}
			size := int(buf.Bytes())
			if err := s.model.device.Download(data[offset:offset+size], buf); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return nil, s.gate.Err()
			}
			offset += size
		}
	}
	return data, nil
}

// Restore applies a Snapshot produced at the same geometry. A successful
// Restore clears a sticky failure; position is set separately via SetPosition.
func (s *Session) Restore(data []byte) error {
	if s == nil || s.model == nil {
		return fmt.Errorf("gpu: session is closed")
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	return s.restoreLocked(data)
}

// restoreLocked requires model.stepMu held.
func (s *Session) restoreLocked(data []byte) error {
	if err := s.gate.CheckOpen(); err != nil {
		return err
	}
	expected := 0
	for i := range s.conv {
		if s.conv[i] != nil {
			expected += int(s.conv[i].Bytes())
		}
		if s.recState[i] != nil {
			expected += int(s.recState[i].Bytes())
		}
	}
	if len(data) != expected {
		return fmt.Errorf("gpu: state snapshot is %d bytes, want %d", len(data), expected)
	}
	offset := 0
	for i := range s.conv {
		for _, buf := range []*hip.Buffer{s.conv[i], s.recState[i]} {
			if buf == nil {
				continue
			}
			size := int(buf.Bytes())
			if err := s.model.device.Upload(buf, data[offset:offset+size]); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return s.gate.Err()
			}
			offset += size
		}
	}
	s.gate.Clear()
	return nil
}

// Reset clears recurrent state and rewinds position to zero, clearing any
// sticky session failure on success. It is allowed on a failed session so the
// caller can recover with Reset.
func (s *Session) Reset() error {
	if s == nil || s.model == nil {
		return fmt.Errorf("gpu: session is closed")
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckOpen(); err != nil {
		return err
	}
	m := s.model
	convDim := uint64(2*m.config.SSMGroupCount*m.config.SSMStateSize + m.config.SSMInnerSize)
	convBytes := uint64(m.config.SSMConvKernel-1) * convDim * 4
	recBytes := uint64(m.config.SSMTimeStepRank*m.config.SSMStateSize*m.config.SSMStateSize) * 4
	for i := range s.conv {
		if s.conv[i] != nil {
			if err := m.device.Memset(m.stream, s.conv[i], 0, convBytes); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return s.gate.Err()
			}
			if err := m.device.Memset(m.stream, s.recState[i], 0, recBytes); err != nil {
				s.gate.Fail(err, s.syncFailure)
				return s.gate.Err()
			}
		}
	}
	if err := m.stream.Synchronize(); err != nil {
		// The synchronization itself failed, so the failure is recorded as it is.
		return s.gate.Record(err)
	}
	s.position = 0
	s.decodeSteps = 0
	s.graphPolicy.Reset()
	s.gate.Clear()
	return nil
}

// ForwardTrace runs tokens through the trace plan and returns logits plus the
// hidden state after every layer for the last token.
func (s *Session) ForwardTrace(tokens []int32) ([]float32, [][]float32, error) {
	if s == nil || s.model == nil {
		return nil, nil, fmt.Errorf("gpu: session is closed")
	}
	if s.tracePlan == nil {
		return nil, nil, fmt.Errorf("gpu: session has no trace plan")
	}
	if len(tokens) == 0 {
		return nil, nil, fmt.Errorf("gpu: empty token sequence")
	}
	for _, token := range tokens {
		if token < 0 || int(token) >= s.model.config.VocabSize {
			return nil, nil, fmt.Errorf("gpu: token id %d is out of range", token)
		}
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckReady(); err != nil {
		return nil, nil, err
	}
	if s.position+len(tokens) > s.capacity {
		return nil, nil, fmt.Errorf("gpu: token sequence exceeds remaining context")
	}
	for i, token := range tokens {
		if err := s.tracePlan.Execute(s.model.stream, token, uint32(s.position), i == len(tokens)-1, s.model.event); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, nil, s.gate.Err()
		}
		if err := s.model.event.Wait(); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, nil, s.gate.Err()
		}
		s.position++
	}
	if err := s.model.device.DownloadFloats(s.logits, s.model.act.logits); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, nil, s.gate.Err()
	}
	traces := make([][]float32, len(s.traceBufs))
	for i, buf := range s.traceBufs {
		trace := make([]float32, s.model.config.HiddenSize)
		if err := s.model.device.DownloadFloats(trace, buf); err != nil {
			s.gate.Fail(err, s.syncFailure)
			return nil, nil, s.gate.Err()
		}
		traces[i] = trace
	}
	return s.logits, traces, nil
}

// ProfileStep executes one token with per-operation events on the normal plan.
func (s *Session) ProfileStep(token int32) ([]hip.OpTime, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	if token < 0 || int(token) >= s.model.config.VocabSize {
		return nil, fmt.Errorf("gpu: token id %d is out of range", token)
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if err := s.gate.CheckReady(); err != nil {
		return nil, err
	}
	if s.position >= s.capacity {
		return nil, fmt.Errorf("gpu: context capacity %d exhausted", s.capacity)
	}
	times, err := s.plan.ExecuteProfiled(s.model.stream, token, uint32(s.position), true, s.model.event)
	if err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	if err := s.model.event.Wait(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return nil, s.gate.Err()
	}
	s.position++
	return times, nil
}

// Close releases the session plans, recurrent state buffers, and device
// block-table array buffer after synchronizing the model stream. It does not
// release the KV block table references; KV block lifetime belongs to the
// caller/serving manager.
func (s *Session) Close() error {
	if s == nil || s.model == nil {
		return nil
	}
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if s.gate.Closed() {
		return nil
	}
	m.active--
	return s.release()
}

// release tears down session resources. Caller must hold model.stepMu.
func (s *Session) release() error {
	s.gate.Close()
	var err error
	if s.model != nil && s.model.stream != nil {
		err = errors.Join(err, s.model.stream.Synchronize())
	}
	if g := s.graphPolicy.Retire(); g != nil {
		err = errors.Join(err, g.Close())
	}
	for _, plan := range []*hip.Plan{s.plan, s.tracePlan, s.logitsPlan} {
		err = errors.Join(err, plan.Close())
	}
	s.plan, s.tracePlan, s.logitsPlan = nil, nil, nil
	err = errors.Join(err, core.ClosePlans(s.prefillPlans))
	s.prefillPlans = nil
	for i := len(s.traceBufs) - 1; i >= 0; i-- {
		if s.traceBufs[i] != nil {
			err = errors.Join(err, s.traceBufs[i].Close())
		}
	}
	s.traceBufs = nil
	for i := range s.conv {
		if s.conv[i] != nil {
			err = errors.Join(err, s.conv[i].Close())
		}
		if s.recState[i] != nil {
			err = errors.Join(err, s.recState[i].Close())
		}
	}
	if s.tableBuf != nil {
		err = errors.Join(err, s.tableBuf.Close())
	}
	if s.dyn != nil {
		err = errors.Join(err, s.dyn.Close())
	}
	return err
}
