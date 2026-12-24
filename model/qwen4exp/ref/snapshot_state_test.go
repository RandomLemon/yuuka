package ref

import (
	"bytes"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
)

// TestCPUStateSnapshotMatchesCodec verifies that CPU state snapshots encode
// exactly the layout SnapshotCodec declares and round-trip byte-identically.
func TestCPUStateSnapshotMatchesCodec(t *testing.T) {
	m := fixture4(t)
	codec, err := qwen4exp.NewSnapshotCodec(m.Config)
	if err != nil {
		t.Fatal(err)
	}
	st, err := NewStateWithFormat(m.Config, 16, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	tokens := []int32{1, 5, 9, 13, 17, 21}
	if _, err := Prefill(m, tokens, st, true); err != nil {
		t.Fatal(err)
	}
	snapshot := st.Snapshot()
	if len(snapshot) != codec.Size() {
		t.Fatalf("snapshot is %d bytes, codec declares %d", len(snapshot), codec.Size())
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
