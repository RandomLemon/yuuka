package qwen4exp

import (
	"bytes"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
)

// TestSnapshotCodecLayout pins the shared YQ4S component order and verifies
// that the CPU state encodes exactly the layout the codec declares.
func TestSnapshotCodecLayout(t *testing.T) {
	m := fixture4(t)
	codec, err := NewSnapshotCodec(m.Config)
	if err != nil {
		t.Fatal(err)
	}
	st, err := NewStateWithFormat(m.Config, 16, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	tokens := []int32{1, 5, 9, 13, 17, 21}
	if _, err := m.Prefill(tokens, st, true); err != nil {
		t.Fatal(err)
	}
	snapshot := st.Snapshot()
	if len(snapshot) != codec.Size() {
		t.Fatalf("snapshot is %d bytes, codec declares %d", len(snapshot), codec.Size())
	}
	want := map[SnapshotPartKind]int{
		SnapshotPLEHistory:           1,
		SnapshotPLEConvolution:       1,
		SnapshotRecurrentConvolution: 3,
		SnapshotRecurrentState:       3,
		SnapshotIndexerTail:          1,
	}
	have := make(map[SnapshotPartKind]int, len(want))
	offset := snapshotHeaderSize
	for i, part := range codec.Parts() {
		if part.Size <= 0 {
			t.Fatalf("part %d (%d) has size %d", i, part.Kind, part.Size)
		}
		if codec.Offset(i) != offset {
			t.Fatalf("part %d offset %d, want %d", i, codec.Offset(i), offset)
		}
		offset += part.Size
		have[part.Kind]++
		if part.Kind == SnapshotIndexerTail && (part.Ratio <= 0 || part.Layer != 3 || part.MTP) {
			t.Fatalf("indexer tail %d has ratio %d, MTP %v", part.Layer, part.Ratio, part.MTP)
		}
	}
	if offset != codec.Size() {
		t.Fatalf("parts end at %d, codec declares %d", offset, codec.Size())
	}
	for kind, count := range want {
		if have[kind] != count {
			t.Fatalf("kind %d appears %d times, want %d", kind, have[kind], count)
		}
	}
	fork, err := NewStateWithFormat(m.Config, 16, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	if err := fork.RestoreAt(snapshot, st.Pos); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(fork.Snapshot(), snapshot) {
		t.Fatal("CPU snapshot round trip is not byte-identical")
	}
}
