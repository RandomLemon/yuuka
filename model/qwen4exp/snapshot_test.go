package qwen4exp

import "testing"

// TestSnapshotCodecLayout pins the shared YQ4S component order and payload
// offsets declared by SnapshotCodec. The CPU state round-trip that consumes
// this layout is tested in model/qwen4exp/ref.
func TestSnapshotCodecLayout(t *testing.T) {
	m := fixture4(t)
	codec, err := NewSnapshotCodec(m.Config)
	if err != nil {
		t.Fatal(err)
	}
	if codec.Size() <= 0 || len(codec.Buffer()) != codec.Size() {
		t.Fatalf("codec size %d inconsistent with buffer %d", codec.Size(), len(codec.Buffer()))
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
}
