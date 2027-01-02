//go:build hip && linux

package qwen4exp

import (
	"encoding/binary"
	"fmt"
	"math"
)

// The MTP prefix snapshot wraps one YQ4S session snapshot with the draft state
// at the prompt boundary: the draft position and last prompt token plus the two
// pending target hidden rows. A cached prompt with this sidecar can resume an
// MTP request (exact prompt hit or prefix plus suffix) without replaying the
// prompt, while plain requests can still restore the embedded YQ4S state and
// ignore the draft fields.
const (
	mtpPrefixMagic      = "YQ4M"
	mtpPrefixVersion    = 1
	mtpPrefixHeaderSize = 32
)

type qwen4MTPPrefixState struct {
	yq4s          []byte
	mtpPos        int
	lastToken     int32
	pending       []float32
	targetPending []float32
}

func encodeQwen4MTPPrefixSnapshot(yq4s []byte, mtpPos int, lastToken int32,
	pending, targetPending []float32) ([]byte, error) {
	if len(yq4s) == 0 || mtpPos < 0 {
		return nil, fmt.Errorf("gpu: invalid MTP prefix snapshot state")
	}
	if len(pending) == 0 || len(pending) != len(targetPending) {
		return nil, fmt.Errorf("gpu: MTP prefix snapshot hidden rows have lengths %d and %d",
			len(pending), len(targetPending))
	}
	if lastToken < 0 {
		return nil, fmt.Errorf("gpu: invalid MTP prefix snapshot token %d", lastToken)
	}
	rowBytes := len(pending) * 4
	total := mtpPrefixHeaderSize + len(yq4s) + 2*rowBytes
	out := make([]byte, total)
	copy(out[:4], mtpPrefixMagic)
	binary.LittleEndian.PutUint32(out[4:], mtpPrefixVersion)
	binary.LittleEndian.PutUint64(out[8:], uint64(len(yq4s)))
	binary.LittleEndian.PutUint64(out[16:], uint64(mtpPos))
	binary.LittleEndian.PutUint32(out[24:], uint32(lastToken))
	off := mtpPrefixHeaderSize
	copy(out[off:], yq4s)
	off += len(yq4s)
	for _, values := range [][]float32{pending, targetPending} {
		for _, value := range values {
			binary.LittleEndian.PutUint32(out[off:], math.Float32bits(value))
			off += 4
		}
	}
	return out, nil
}

func decodeQwen4MTPPrefixSnapshot(data []byte) (qwen4MTPPrefixState, bool) {
	var state qwen4MTPPrefixState
	if len(data) < mtpPrefixHeaderSize || string(data[:4]) != mtpPrefixMagic ||
		binary.LittleEndian.Uint32(data[4:]) != mtpPrefixVersion {
		return state, false
	}
	yq4sLen := binary.LittleEndian.Uint64(data[8:])
	if yq4sLen == 0 || yq4sLen > uint64(len(data)-mtpPrefixHeaderSize) {
		return state, false
	}
	mtpPos := binary.LittleEndian.Uint64(data[16:])
	if mtpPos > uint64(math.MaxInt) {
		return state, false
	}
	off := mtpPrefixHeaderSize + int(yq4sLen)
	rest := data[off:]
	if len(rest) == 0 || len(rest)%8 != 0 {
		return state, false
	}
	rowValues := len(rest) / 8
	pending := make([]float32, rowValues)
	targetPending := make([]float32, rowValues)
	for i := range rowValues {
		pending[i] = math.Float32frombits(binary.LittleEndian.Uint32(rest[i*4:]))
	}
	second := rest[rowValues*4:]
	for i := range rowValues {
		targetPending[i] = math.Float32frombits(binary.LittleEndian.Uint32(second[i*4:]))
	}
	state = qwen4MTPPrefixState{
		yq4s:          data[mtpPrefixHeaderSize:off],
		mtpPos:        int(mtpPos),
		lastToken:     int32(binary.LittleEndian.Uint32(data[24:])),
		pending:       pending,
		targetPending: targetPending,
	}
	return state, true
}

// MTPPrefixSnapshotReady reports whether state is a serialized qwen4exp MTP
// prompt snapshot with the draft state needed to resume an MTP request. Plain
// YQ4S snapshots return false. The embedded model state is validated when a
// session restores it.
func MTPPrefixSnapshotReady(state []byte) bool {
	// Cheap O(1) header/bounds check: does not decode or copy the pending
	// hidden rows (full parsing happens once when the session restores state).
	if len(state) < mtpPrefixHeaderSize || string(state[:4]) != mtpPrefixMagic ||
		binary.LittleEndian.Uint32(state[4:]) != mtpPrefixVersion {
		return false
	}
	yq4sLen := binary.LittleEndian.Uint64(state[8:])
	if yq4sLen < 4 || yq4sLen > uint64(len(state)-mtpPrefixHeaderSize) {
		return false
	}
	if string(state[mtpPrefixHeaderSize:mtpPrefixHeaderSize+4]) != "YQ4S" {
		return false
	}
	if binary.LittleEndian.Uint64(state[16:]) > uint64(math.MaxInt) {
		return false
	}
	if int32(binary.LittleEndian.Uint32(state[24:])) < 0 {
		return false
	}
	restLen := len(state) - mtpPrefixHeaderSize - int(yq4sLen)
	return restLen > 0 && restLen%8 == 0
}

// SnapshotMTP serializes the session state at an MTP prompt boundary: the
// YQ4S snapshot plus the draft position, last prompt token, and pending target
// hidden rows. It requires a completed MTP prompt and is the snapshot the
// serving MTP prompt snapshot. The snapshot resumes an MTP request from the
// cached prefix, which writes the draft KV row at position-1; the backend
// reports this through MTPResumeMutatesLastBlock so callers sharing cached
// blocks keep that page private.
func (s *Qwen4Session) SnapshotMTP() ([]byte, error) {
	if err := s.checkLive(); err != nil {
		return nil, err
	}
	s.model.stepMu.Lock()
	defer s.model.stepMu.Unlock()
	if s.gate.Closed() || s.gate.Failed() {
		return nil, fmt.Errorf("gpu: qwen4exp session has no valid snapshot state")
	}
	if !s.mtpReady {
		return nil, fmt.Errorf("gpu: MTP snapshot requires a completed MTP prompt")
	}
	hc := int(s.model.width.hc)
	if len(s.mtpPending) != hc || len(s.mtpTargetPending) != hc {
		return nil, fmt.Errorf("gpu: MTP snapshot hidden rows have incomplete state")
	}
	yq4s, err := s.snapshot()
	if err != nil {
		return nil, err
	}
	return encodeQwen4MTPPrefixSnapshot(yq4s, s.mtpPos, s.mtpLastToken,
		s.mtpPending, s.mtpTargetPending)
}

// resumeMTPPrefixLocked resumes an MTP prompt prefill before its first suffix
// chunk by writing the draft KV row at position-1 from the cached last token
// and the cached pending hidden row. The restored snapshot left the target
// hidden row of the last cached token in mtpTargetDev for the suffix draft
// rows. It requires the model lock.
func (s *Qwen4Session) resumeMTPPrefixLocked() error {
	m := s.model
	if !s.mtpReady || s.mtpPromptStarted || !s.mtpPrefixResume {
		return fmt.Errorf("gpu: MTP prefix resume needs a restored prompt snapshot")
	}
	if s.position <= 0 || s.mtpPos != s.position-1 {
		return fmt.Errorf("gpu: MTP prefix resume position %d does not match draft position %d",
			s.position, s.mtpPos)
	}
	if m.prefill.tokens == nil || m.prefill.mtpSource == nil {
		return fmt.Errorf("gpu: MTP prefix resume needs a multi-row prefill allocation")
	}
	if err := s.ensureMTPBuffersLocked(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return err
	}
	if err := m.device.UploadFloats(s.mtpPendingDev, s.mtpPending); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return err
	}
	if err := m.device.UploadFloats(s.mtpTargetDev, s.mtpTargetPending); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return err
	}
	rowBytes := uint64(m.width.hc) * 4
	if err := m.device.CopyBuffer(m.stream, m.prefill.mtpSource, 0, s.mtpPendingDev, 0, rowBytes, nil); err != nil {
		return s.gate.Fail(err, s.syncFailure)
	}
	if err := m.device.UploadInt32(m.prefill.tokens, []int32{s.mtpLastToken}); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return err
	}
	plan, err := s.mtpPrefillPlan(1)
	if err != nil {
		s.gate.Fail(err, s.syncFailure)
		return err
	}
	if err := plan.Execute(m.stream, 0, uint32(s.mtpPos), false, m.event); err != nil {
		return s.gate.Fail(err, s.syncFailure)
	}
	if err := m.event.Wait(); err != nil {
		s.gate.Fail(err, s.syncFailure)
		return err
	}
	if err := m.device.CopyBuffer(m.stream, s.mtpPrevDev, 0, s.mtpTargetDev, 0, rowBytes, nil); err != nil {
		return s.gate.Fail(err, s.syncFailure)
	}
	s.mtpPos = s.position
	s.mtpPromptStarted = true
	s.mtpReady = false
	s.mtpDecodePrepared = false
	s.mtpPrefixResume = false
	return nil
}
