//go:build hip && linux

package qwen4exp

import (
	"bytes"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	qwen4ref "github.com/yuuka-ai/yuuka/model/qwen4exp/ref"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4SnapshotCodecRoundTrip encodes with each path and decodes with the
// other. Re-encoding after the restore must reproduce the input byte for byte,
// which proves every component survived its foreign decoder.
func TestQwen4SnapshotCodecRoundTrip(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4FusedMTPFixture(t)
	const capacity = 32
	tokens := qwen4Tokens(8)

	cpuState, err := qwen4ref.NewStateWithFormat(model.Config, capacity, memory.KVF32)
	qwen4OK(t, err)
	_, err = qwen4ref.Forward(model, tokens, cpuState)
	qwen4OK(t, err)
	cpuSnapshot := cpuState.Snapshot()

	m, err := OpenQwen4(model, core.Options{
		BlockSize: 16, Blocks: 4, PrefillChunk: 1,
		KVType: tensor.F32, KVTypeSet: true,
	}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, m.Close()) })

	newSession := func(position int, state []byte) *Qwen4Session {
		table := memory.NewTable(m.Allocator())
		t.Cleanup(func() { qwen4OK(t, table.Release()) })
		qwen4OK(t, table.Cover(capacity))
		s, err := m.NewSession(table, position, state, core.SessionOptions{})
		qwen4OK(t, err)
		t.Cleanup(func() { qwen4OK(t, s.Close()) })
		return s
	}

	device := newSession(0, nil)
	_, err = device.Prefill(tokens, true)
	qwen4OK(t, err)
	deviceSnapshot, err := device.Snapshot()
	qwen4OK(t, err)
	if len(deviceSnapshot) != len(cpuSnapshot) {
		t.Fatalf("GPU snapshot is %d bytes, CPU snapshot is %d", len(deviceSnapshot), len(cpuSnapshot))
	}

	codec, err := modelqwen4exp.NewSnapshotCodec(model.Config)
	qwen4OK(t, err)
	have := make(map[modelqwen4exp.SnapshotPartKind]bool, len(codec.Parts()))
	mtp := false
	for _, part := range codec.Parts() {
		have[part.Kind] = true
		mtp = mtp || part.MTP
	}
	for _, kind := range []modelqwen4exp.SnapshotPartKind{
		modelqwen4exp.SnapshotPLEHistory, modelqwen4exp.SnapshotPLEConvolution,
		modelqwen4exp.SnapshotRecurrentConvolution, modelqwen4exp.SnapshotRecurrentState,
		modelqwen4exp.SnapshotIndexerTail,
	} {
		if !have[kind] {
			t.Fatalf("fixture layout lacks component %d", kind)
		}
	}
	if !mtp {
		t.Fatal("fixture layout lacks the MTP indexer tail")
	}

	// CPU encoder, GPU decoder.
	fromCPU := newSession(len(tokens), cpuSnapshot)
	reencoded, err := fromCPU.Snapshot()
	qwen4OK(t, err)
	if !bytes.Equal(reencoded, cpuSnapshot) {
		t.Fatal("GPU decoder did not preserve the CPU-encoded snapshot")
	}

	// GPU encoder, CPU decoder.
	fromGPU, err := qwen4ref.NewStateWithFormat(model.Config, capacity, memory.KVF32)
	qwen4OK(t, err)
	qwen4OK(t, fromGPU.RestoreAt(deviceSnapshot, len(tokens)))
	if back := fromGPU.Snapshot(); !bytes.Equal(back, deviceSnapshot) {
		t.Fatal("CPU decoder did not preserve the GPU-encoded snapshot")
	}
}
