//go:build hip && linux

package qwen4exp

import (
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
)

// MemoryUsage returns the persistent residency budget for the current chunk.
func (m *Qwen4Model) MemoryUsage() Qwen4MemoryUsage {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	return m.usage
}

// Allocations returns the number of live model-owned device buffers.
func (m *Qwen4Model) Allocations() int {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	count := len(m.all) + len(m.prefillBufs)
	if m.specLogits != nil {
		count++
	}
	return count
}

// HasMTP reports whether the loaded qwen4exp model carries a draft block.
func (m *Qwen4Model) HasMTP() bool {
	return m != nil && m.config != nil && m.config.MTPCompressRatio != 0 &&
		m.config.NextNPredictLayers != 0
}

// qwen4MTPStateBytes returns the device bytes of the target non-paged state
// the MTP target checkpoint copies (matching the session state parts) and the
// draft indexer-tail checkpoint bytes. It is the single source shared by model
// admission budgeting and session checkpoint allocation.
func qwen4MTPStateBytes(parts []modelqwen4exp.SnapshotPart) (state, draftTail uint64) {
	for _, part := range parts {
		switch part.Kind {
		case modelqwen4exp.SnapshotPLEHistory:
			continue
		case modelqwen4exp.SnapshotIndexerTail:
			if part.Size <= 4 {
				continue
			}
			n := uint64(part.Size - 4)
			state += n
			if part.MTP {
				draftTail = n
			}
		default:
			state += uint64(part.Size)
		}
	}
	return state, draftTail
}

// qwen4MTPScratchBytes returns the per-session MTP scratch buffer bytes
// allocated beyond the target checkpoint and draft indexer tail: the four
// hidden-row buffers, the argmax/draft-token/verify arrays, and the device
// draft token slot.
func (m *Qwen4Model) qwen4MTPScratchBytes() uint64 {
	bytes := 3 * uint64(maxSpecDraft) * 4 // argmax, draft tokens, verify argmax
	bytes += 4                            // device draft token slot
	bytes += 4 * uint64(m.width.hc) * 4   // src, previous, pending, target hidden rows
	return bytes
}

// MTPSessionBytes returns the per-session device bytes that MTP decode adds
// over a plain decode session: the target checkpoint copy of the non-paged
// state, the draft indexer-tail checkpoint, and the draft hidden/token scratch.
// The session's paged draft KV uses the same block table and pool allocation
// already budgeted for the request.
func (m *Qwen4Model) MTPSessionBytes() uint64 {
	if !m.HasMTP() {
		return 0
	}
	codec, err := modelqwen4exp.NewSnapshotCodec(m.config)
	if err != nil {
		return 0
	}
	state, tail := qwen4MTPStateBytes(codec.Parts())
	return state + tail + m.qwen4MTPScratchBytes()
}

// VocabSize returns the model vocabulary size.
func (m *Qwen4Model) VocabSize() int { return int(m.config.VocabSize) }

// DefaultStopTokens returns the model-specific stop tokens beyond tokenizer
// EOS (the PLE EOS token when configured).
func (m *Qwen4Model) DefaultStopTokens() []int32 {
	if m == nil || m.config == nil {
		return nil
	}
	return m.config.DefaultStopTokens()
}

// DeviceArchitecture returns the device's architecture name.
func (m *Qwen4Model) DeviceArchitecture() string { return m.device.Info().GCNArch }

// SetPackedHCDown selects the packed or original prefill route for subsequent
// submissions. Enabling it requires an open model with packed weights.
// It keeps both weight layouts resident and invalidates cached prefill plans.
func (m *Qwen4Model) SetPackedHCDown(enabled bool) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return fmt.Errorf("gpu: packed HC down requires an open model with packed weights")
	}
	if m.active > 1 {
		return fmt.Errorf("gpu: SetPackedHCDown is a benchmark-only route override and requires a single session (active sessions: %d); use Qwen4ExpOptions at Open for shared/serving models", m.active)
	}
	if enabled && len(m.packedHCDown) == 0 {
		return fmt.Errorf("gpu: packed HC down requires an open model with packed weights")
	}
	if m.opts.PackedHCDown != enabled {
		m.opts.PackedHCDown = enabled
		m.prefillGen++
	}
	return nil
}

// SetMoEVerifySelected selects the small-batch selected-expert verify route for
// subsequent submissions. Enabling it forces the selected route on the tier-1
// path too; disabling it lists the grouped work-tile route for A/B measurement
// even on the production fast route. It invalidates cached prefill plans.
func (m *Qwen4Model) SetMoEVerifySelected(enabled bool) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return fmt.Errorf("gpu: qwen4exp model is closed")
	}
	if m.active > 1 {
		return fmt.Errorf("gpu: SetMoEVerifySelected is a benchmark-only route override and requires a single session (active sessions: %d); use Qwen4ExpOptions at Open for shared/serving models", m.active)
	}
	moE, grouped := enabled, !enabled
	if m.opts.Tuning.MoE.VerifySelected != moE || m.opts.Tuning.MoE.DisableVerifySelected != grouped {
		m.opts.Tuning.MoE.VerifySelected = moE
		m.opts.Tuning.MoE.DisableVerifySelected = grouped
		m.prefillGen++
	}
	return nil
}

// SetMTPAdaptiveDepth toggles the acceptance-adaptive draft length for
// subsequent MTP decodes. It does not invalidate cached prefill plans.
func (m *Qwen4Model) SetMTPAdaptiveDepth(enabled bool) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return fmt.Errorf("gpu: qwen4exp model is closed")
	}
	if m.active > 1 {
		return fmt.Errorf("gpu: SetMTPAdaptiveDepth is a benchmark-only route override and requires a single session (active sessions: %d); use Qwen4ExpOptions at Open for shared/serving models", m.active)
	}
	m.opts.MTPAdaptiveDepth = enabled
	return nil
}

// Allocator returns the allocator shared by the model's KV and indexer pools.
func (m *Qwen4Model) Allocator() *memory.Allocator { return m.alloc }

// BlockSize returns the number of token positions in each page.
func (m *Qwen4Model) BlockSize() int { return m.blockSize }

// CopyBlock copies one physical page of main KV and compressed indexer keys.
// It returns only after all submitted copies have finished.
func (m *Qwen4Model) CopyBlock(dst, src int) error {
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed || dst < 0 || src < 0 || dst >= m.blocks || src >= m.blocks {
		return fmt.Errorf("gpu: invalid qwen4exp page copy %d <- %d", dst, src)
	}
	if dst == src {
		return nil
	}
	for i, ratio := range m.config.AllRatios() {
		if ratio == 0 {
			continue
		}
		kvBytes := uint64(m.blockSize) * m.kvRow
		for _, page := range []struct {
			buf   *hip.Buffer
			bytes uint64
		}{{m.poolK[i], kvBytes}, {m.poolV[i], kvBytes}, {m.poolIdx[i], uint64(m.blockSize/int(ratio)) * m.idxRow}} {
			if err := m.device.CopyBuffer(m.stream, page.buf, uint64(dst)*page.bytes,
				page.buf, uint64(src)*page.bytes, page.bytes, nil); err != nil {
				return errors.Join(err, m.stream.Synchronize())
			}
		}
	}
	return m.stream.Synchronize()
}
