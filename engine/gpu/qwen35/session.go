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
	core.SessionBase
	model *Model
	table *memory.Table

	conv     []*hip.Buffer
	recState []*hip.Buffer

	plan      *hip.Plan
	tracePlan *hip.Plan
	traceBufs []*hip.Buffer

	// plans caches every prefill plan the session built, keyed by output mode
	// and row count, and drops the whole set when the model generation
	// advances.
	plans core.PlanCache[prefillPlanKey]
}

// NewSession allocates per-request state and builds the decode plan.
func (m *Model) NewSession(table *memory.Table, position int, state []byte, opts core.SessionOptions) (_ *Session, err error) {
	if m == nil {
		return nil, fmt.Errorf("gpu: model is closed")
	}
	m.StepMu.Lock()
	defer m.StepMu.Unlock()
	if m.Closed {
		return nil, fmt.Errorf("gpu: model is closed")
	}
	if table == nil {
		return nil, fmt.Errorf("gpu: block table is required")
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
	graphEnabled, err := core.ResolveSessionGraphMode(false, opts)
	if err != nil {
		return nil, err
	}
	gate := core.NewSessionGate("gpu: session is closed",
		"gpu: session needs Reset after failure", "gpu: session failed")
	graphPolicy := core.NewGraphPolicy(graphEnabled, opts.GraphMinSteps, 0, false)
	s := &Session{
		SessionBase: core.NewSessionBase(capacity, gate, graphPolicy,
			func() error { return m.Stream.Synchronize() }),
		model:    m,
		table:    table,
		conv:     make([]*hip.Buffer, m.config.BlockCount),
		recState: make([]*hip.Buffer, m.config.BlockCount),
	}
	s.Pos = position
	s.Logits = make([]float32, m.config.VocabSize)
	defer func() {
		if err != nil {
			err = errors.Join(err, s.release())
		}
	}()
	// Bind the page table before any other session allocation, so a rejected
	// table costs no device memory. The helper owns the id buffer until it
	// returns without error.
	if s.TableBuf, err = core.BindPageTable(m.Device, table, m.Alloc, m.blocks,
		m.blockSize, capacity, m.AllocTransient); err != nil {
		return nil, err
	}
	if err := s.allocState(); err != nil {
		return nil, err
	}
	dyn, err := m.AllocTransient(8)
	if err != nil {
		return nil, err
	}
	s.Dyn = dyn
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
			buf, err := m.AllocTransient(uint64(m.config.HiddenSize) * 4)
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
	m.Active++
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
		conv, err := s.model.AllocTransient(convBytes)
		if err != nil {
			return err
		}
		rec, err := s.model.AllocTransient(recBytes)
		if err != nil {
			return err
		}
		if err := s.model.Device.Memset(s.model.Stream, conv, 0, convBytes); err != nil {
			return err
		}
		if err := s.model.Device.Memset(s.model.Stream, rec, 0, recBytes); err != nil {
			return err
		}
		s.conv[i] = conv
		s.recState[i] = rec
	}
	return s.model.Stream.Synchronize()
}

// Capacity returns the reserved positions.
func (s *Session) Capacity() int {
	if s == nil || s.model == nil {
		return 0
	}
	return s.SessionBase.Cap
}

// Position returns the next absolute token position.
func (s *Session) Position() int {
	if s == nil || s.model == nil {
		return 0
	}
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	return s.SessionBase.PositionLocked()
}

// GraphActive reports whether a captured graph is currently installed.
func (s *Session) GraphActive() bool {
	if s == nil || s.model == nil {
		return false
	}
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	return s.SessionBase.GraphActiveLocked()
}

// GraphDiagnostics reports graph activity, whether capture is retired for this
// session, the last disable reason, and the last capture/replay error recorded.
// Safe for concurrent callers (acquires model.StepMu).
func (s *Session) GraphDiagnostics() (active, tried bool, disabledReason string, lastErr error) {
	if s == nil || s.model == nil {
		return false, false, "", nil
	}
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	return s.SessionBase.GraphDiagnosticsLocked()
}

// Prefill processes prompt tokens through the shared chunked prefill driver.
// final selects whether the output logits are required and whether the plan
// tail runs.
func (s *Session) Prefill(tokens []int32, final bool) ([]float32, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	hooks := core.PrefillHooks[*hip.Plan]{
		Lock:     func() { s.model.StepMu.Lock() },
		Unlock:   func() { s.model.StepMu.Unlock() },
		HoldLock: true,
		Base:     &s.SessionBase,
		Validate: func() error {
			if len(tokens) == 0 {
				return fmt.Errorf("gpu: empty token sequence")
			}
			for _, token := range tokens {
				if token < 0 || int(token) >= s.model.config.VocabSize {
					return fmt.Errorf("gpu: token id %d is out of range", token)
				}
			}
			return nil
		},
		Open: func() error {
			if err := s.Gate.CheckReady(); err != nil {
				return err
			}
			if s.Pos+len(tokens) > s.Cap {
				return fmt.Errorf("gpu: token sequence exceeds remaining context")
			}
			return s.syncPrefillPlans()
		},
		ChunkRows: func() int { return s.model.prefillRows },
		Prepare: func(chunk core.PrefillChunk[*hip.Plan]) (*hip.Plan, func() error, error) {
			plan, err := s.prefillPlan(len(chunk.Tokens))
			if err != nil {
				return nil, nil, fmt.Errorf("build prefill plan for %d rows: %w", len(chunk.Tokens), err)
			}
			return plan, nil, nil
		},
		Submit: func(chunk core.PrefillChunk[*hip.Plan]) error {
			if err := s.model.Device.UploadInt32(s.model.prefill.tokens, chunk.Tokens); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return s.Gate.Err()
			}
			if err := chunk.State.Execute(s.model.Stream, 0, uint32(s.Pos), chunk.Last, s.model.Event); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return s.Gate.Err()
			}
			return nil
		},
		Wait: func(chunk core.PrefillChunk[*hip.Plan]) error {
			if err := s.model.Event.Wait(); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return s.Gate.Err()
			}
			return nil
		},
		Finish: func() ([]float32, error) {
			if err := s.model.Device.DownloadFloats(s.Logits, s.model.act.logits); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return nil, s.Gate.Err()
			}
			return s.Logits, nil
		},
	}
	return core.RunPrefill(tokens, final, hooks)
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
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	if err := s.Gate.CheckReady(); err != nil {
		return nil, err
	}
	if s.Pos+len(tokens) > s.Cap {
		return nil, fmt.Errorf("gpu: speculative tokens exceed remaining context")
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	logitsPlan, err := s.plans.GetOrBuild(prefillPlanKey{Mode: prefillAllLogits, Rows: len(tokens)},
		func() (*hip.Plan, error) {
			return s.model.buildPrefillPlan(s, len(tokens), prefillAllLogits)
		})
	if err != nil {
		return nil, err
	}
	if err := s.model.Device.UploadInt32(s.model.prefill.tokens, tokens); err != nil {
		s.Gate.Fail(err, s.SyncFailure)
		return nil, s.Gate.Err()
	}
	if err := logitsPlan.Execute(s.model.Stream, 0, uint32(s.Pos), true, s.model.Event); err != nil {
		s.Gate.Fail(err, s.SyncFailure)
		return nil, s.Gate.Err()
	}
	if err := s.model.Event.Wait(); err != nil {
		s.Gate.Fail(err, s.SyncFailure)
		return nil, s.Gate.Err()
	}
	s.Pos += len(tokens)
	out := make([][]float32, len(tokens))
	buf := make([]float32, s.model.config.VocabSize)
	for row := range tokens {
		offset := uint64(row) * uint64(s.model.config.VocabSize) * 4
		if err := s.model.Device.DownloadFloatsAt(buf, s.model.specLogits, offset); err != nil {
			s.Gate.Fail(err, s.SyncFailure)
			return nil, s.Gate.Err()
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
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	if err := s.Gate.CheckReady(); err != nil {
		return err
	}
	if position < 0 || position > s.Cap {
		return fmt.Errorf("gpu: position %d is outside capacity %d", position, s.Cap)
	}
	s.Pos = position
	return nil
}

func (s *Session) syncPrefillPlans() error {
	return s.plans.Sync(s.model.prefillGen)
}

func (s *Session) prefillPlan(rows int) (*hip.Plan, error) {
	return s.plans.GetOrBuild(prefillPlanKey{Mode: prefillLastLogit, Rows: rows},
		func() (*hip.Plan, error) {
			return s.model.buildPrefillPlan(s, rows, prefillLastLogit)
		})
}

// Decode feeds one token and returns next-position logits through the shared
// decode driver. Graph replay is attempted first and falls back to the direct
// plan on launch failure when the graph can be dropped safely; completion
// failures record a sticky session failure.
func (s *Session) Decode(token int32) ([]float32, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	if token < 0 || int(token) >= s.model.config.VocabSize {
		return nil, fmt.Errorf("gpu: token id %d is out of range", token)
	}
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	if err := s.Gate.CheckReady(); err != nil {
		return nil, err
	}
	if s.Pos >= s.Cap {
		return nil, fmt.Errorf("gpu: context capacity %d exhausted", s.Cap)
	}
	_, err := core.RunDecodeLocked(&s.SessionBase,
		core.DecodeRequest{Token: token, Tail: true, Decode: true},
		core.DecodeHooks{
			CanCapture: func(core.DecodeRequest) bool { return s.Graph.ShouldCapture(s.Steps) },
			Capture: func(core.DecodeRequest) {
				graph, captureErr := s.plan.CaptureGraph(s.model.Stream, s.Dyn, true)
				s.Graph.NoteCapture(graph, captureErr)
			},
			CanReplay: func(core.DecodeRequest) bool { return s.Graph.Active() },
			Replay: func(core.DecodeRequest) (bool, error) {
				return s.replayGraph(token)
			},
			Execute: func(req core.DecodeRequest) ([]hip.OpTime, error) {
				if err := s.plan.Execute(s.model.Stream, req.Token, uint32(req.Pos), req.Tail, s.model.Event); err != nil {
					s.Gate.Fail(err, s.SyncFailure)
					return nil, s.Gate.Err()
				}
				if err := s.model.Event.Wait(); err != nil {
					s.Gate.Fail(err, s.SyncFailure)
					return nil, s.Gate.Err()
				}
				return nil, nil
			},
			Commit: func(req core.DecodeRequest, replayed bool) error {
				if replayed {
					return nil
				}
				if err := s.model.Device.DownloadFloats(s.Logits, s.model.act.logits); err != nil {
					s.Gate.Fail(err, s.SyncFailure)
					return s.Gate.Err()
				}
				return nil
			},
		})
	if err != nil {
		return nil, err
	}
	return s.Logits, nil
}

// replayGraph separates graph launch from completion so a submitted token is
// never executed again through the direct plan. Requires model.StepMu held.
func (s *Session) replayGraph(token int32) (bool, error) {
	needed := (s.Pos + 1 + s.model.blockSize - 1) / s.model.blockSize
	if needed > s.table.Len() {
		if err := s.dropGraph(nil); err != nil {
			// dropGraph already synchronized, so the failure is recorded without
			// a second synchronization.
			return false, fmt.Errorf("gpu: graph drop synchronize failed: %w", s.Gate.Record(err))
		}
		return false, nil
	}
	m := s.model
	err := m.Device.SetDynamic(m.Stream, s.Dyn, token, uint32(s.Pos))
	if err == nil {
		err = s.Graph.Graph().Replay(m.Stream, nil)
	}
	if err != nil {
		if cleanup := s.dropGraph(err); cleanup != nil {
			return false, s.Gate.Record(fmt.Errorf("gpu: graph cleanup failed; reset is required: %w",
				errors.Join(err, cleanup)))
		}
		return false, nil
	}
	if err = m.Stream.Synchronize(); err == nil {
		err = m.Device.DownloadFloats(s.Logits, m.act.logits)
	}
	if err != nil {
		cleanup := s.dropGraph(err)
		return false, s.Gate.Record(fmt.Errorf("gpu: graph completion failed; reset is required: %w",
			errors.Join(err, cleanup)))
	}
	return true, nil
}

// dropGraph retires the captured graph and closes it after synchronizing the
// model stream. reason is why capture stops: a non-nil reason is recorded as a
// replay failure, and a nil reason is a deliberate drop because the block table
// no longer covers the next position.
func (s *Session) dropGraph(reason error) error {
	err := s.model.Stream.Synchronize()
	if g := s.Graph.Retire(); g != nil {
		err = errors.Join(err, g.Close())
	}
	if reason != nil {
		s.Graph.NoteReplayFailure(reason)
	} else {
		s.Graph.Disable("graph dropped: the block table no longer covers the next position")
	}
	return err
}

// Snapshot serializes recurrent state. Full-attention KV is not copied.
func (s *Session) Snapshot() ([]byte, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	if err := s.Gate.CheckReady(); err != nil {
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
			if err := s.model.Device.Download(data[offset:offset+size], buf); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return nil, s.Gate.Err()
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
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	return s.restoreLocked(data)
}

// restoreLocked requires model.StepMu held.
func (s *Session) restoreLocked(data []byte) error {
	if err := s.Gate.CheckOpen(); err != nil {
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
			if err := s.model.Device.Upload(buf, data[offset:offset+size]); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return s.Gate.Err()
			}
			offset += size
		}
	}
	s.Gate.Clear()
	return nil
}

// Reset clears recurrent state and rewinds position to zero, clearing any
// sticky session failure on success. It is allowed on a failed session so the
// caller can recover with Reset.
func (s *Session) Reset() error {
	if s == nil || s.model == nil {
		return fmt.Errorf("gpu: session is closed")
	}
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	if err := s.Gate.CheckOpen(); err != nil {
		return err
	}
	m := s.model
	convDim := uint64(2*m.config.SSMGroupCount*m.config.SSMStateSize + m.config.SSMInnerSize)
	convBytes := uint64(m.config.SSMConvKernel-1) * convDim * 4
	recBytes := uint64(m.config.SSMTimeStepRank*m.config.SSMStateSize*m.config.SSMStateSize) * 4
	for i := range s.conv {
		if s.conv[i] != nil {
			if err := m.Device.Memset(m.Stream, s.conv[i], 0, convBytes); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return s.Gate.Err()
			}
			if err := m.Device.Memset(m.Stream, s.recState[i], 0, recBytes); err != nil {
				s.Gate.Fail(err, s.SyncFailure)
				return s.Gate.Err()
			}
		}
	}
	if err := m.Stream.Synchronize(); err != nil {
		// The synchronization itself failed, so the failure is recorded as it is.
		return s.Gate.Record(err)
	}
	s.Pos = 0
	s.Steps = 0
	s.Graph.Reset()
	s.Gate.Clear()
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
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	if err := s.Gate.CheckReady(); err != nil {
		return nil, nil, err
	}
	if s.Pos+len(tokens) > s.Cap {
		return nil, nil, fmt.Errorf("gpu: token sequence exceeds remaining context")
	}
	for i, token := range tokens {
		if err := s.tracePlan.Execute(s.model.Stream, token, uint32(s.Pos), i == len(tokens)-1, s.model.Event); err != nil {
			s.Gate.Fail(err, s.SyncFailure)
			return nil, nil, s.Gate.Err()
		}
		if err := s.model.Event.Wait(); err != nil {
			s.Gate.Fail(err, s.SyncFailure)
			return nil, nil, s.Gate.Err()
		}
		s.Pos++
	}
	if err := s.model.Device.DownloadFloats(s.Logits, s.model.act.logits); err != nil {
		s.Gate.Fail(err, s.SyncFailure)
		return nil, nil, s.Gate.Err()
	}
	traces := make([][]float32, len(s.traceBufs))
	for i, buf := range s.traceBufs {
		trace := make([]float32, s.model.config.HiddenSize)
		if err := s.model.Device.DownloadFloats(trace, buf); err != nil {
			s.Gate.Fail(err, s.SyncFailure)
			return nil, nil, s.Gate.Err()
		}
		traces[i] = trace
	}
	return s.Logits, traces, nil
}

// ProfileStep executes one token with per-operation events on the normal plan.
func (s *Session) ProfileStep(token int32) ([]hip.OpTime, error) {
	if s == nil || s.model == nil {
		return nil, fmt.Errorf("gpu: session is closed")
	}
	if token < 0 || int(token) >= s.model.config.VocabSize {
		return nil, fmt.Errorf("gpu: token id %d is out of range", token)
	}
	s.model.StepMu.Lock()
	defer s.model.StepMu.Unlock()
	if err := s.Gate.CheckReady(); err != nil {
		return nil, err
	}
	if s.Pos >= s.Cap {
		return nil, fmt.Errorf("gpu: context capacity %d exhausted", s.Cap)
	}
	return core.RunDecodeLocked(&s.SessionBase,
		core.DecodeRequest{Token: token, Tail: true, Profile: true},
		core.DecodeHooks{
			Execute: func(req core.DecodeRequest) ([]hip.OpTime, error) {
				times, err := s.plan.ExecuteProfiled(s.model.Stream, req.Token, uint32(req.Pos), req.Tail, s.model.Event)
				if err != nil {
					s.Gate.Fail(err, s.SyncFailure)
					return nil, s.Gate.Err()
				}
				if err := s.model.Event.Wait(); err != nil {
					s.Gate.Fail(err, s.SyncFailure)
					return nil, s.Gate.Err()
				}
				return times, nil
			},
		})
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
	m.StepMu.Lock()
	defer m.StepMu.Unlock()
	if s.Gate.Closed() {
		return nil
	}
	m.Active--
	return s.release()
}

// release tears down session resources. Caller must hold model.StepMu.
func (s *Session) release() error {
	s.Gate.Close()
	var err error
	if s.model != nil && s.model.Stream != nil {
		err = errors.Join(err, s.model.Stream.Synchronize())
	}
	if g := s.Graph.Retire(); g != nil {
		err = errors.Join(err, g.Close())
	}
	for _, plan := range []*hip.Plan{s.plan, s.tracePlan} {
		err = errors.Join(err, plan.Close())
	}
	s.plan, s.tracePlan = nil, nil
	err = errors.Join(err, s.plans.Close())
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
	if s.TableBuf != nil {
		err = errors.Join(err, s.TableBuf.Close())
	}
	if s.Dyn != nil {
		err = errors.Join(err, s.Dyn.Close())
	}
	return err
}
