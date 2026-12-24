package cpu_test

import (
	"bytes"
	"path/filepath"
	"testing"

	cpucore "github.com/yuuka-ai/yuuka/engine/cpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func assertSameBits(t *testing.T, label string, a, b []float32) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s length %d != %d", label, len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("%s differs at %d: %v != %v", label, i, a[i], b[i])
		}
	}
}

func TestEngineAndServingCPUStateConsistencyQwen35(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	m, err := qwen35.Load(r)
	if err != nil {
		t.Fatal(err)
	}
	rt, err := cpucore.NewRuntime(m, 32, qwen35.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	b, err := servicpu.NewQwen35BackendWithFormat(m, "tiny", 32, 8, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	table := memory.NewTable(b.Allocator())
	defer table.Release()
	if err := table.Cover(32); err != nil {
		t.Fatal(err)
	}
	seq, err := b.NewSession(table, 32, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer seq.Close()

	prompt := []int32{3, 7, 11, 19, 23}
	l1, err := rt.Forward(prompt)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := seq.Prefill(prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	assertSameBits(t, "prefill logits", l1, l2)
	s1, _ := seq.Snapshot()
	s2, _, _ := rt.SnapshotState()
	if !bytes.Equal(s1, s2) {
		t.Fatal("engine/cpu and serving nonpaged snapshots differ after identical prefill")
	}
	d1, err := rt.Step(29)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := seq.Decode(29)
	if err != nil {
		t.Fatal(err)
	}
	assertSameBits(t, "decode logits", d1, d2)
}

func TestEngineAndServingCPUStateConsistencyQwen4(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny4.gguf")
	if err := fixture.WriteTinyQwen4Exp(path); err != nil {
		t.Fatal(err)
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	m, err := qwen4exp.Load(r)
	if err != nil {
		t.Fatal(err)
	}
	rt, err := cpucore.NewQwen4Runtime(m, 32, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	bs, blks, err := m.Config.KVPageGeometry(32)
	if err != nil {
		t.Fatal(err)
	}
	b, err := servicpu.NewQwen4ExpBackendWithFormat(m, "tiny4", blks, bs, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	table := memory.NewTable(b.Allocator())
	defer table.Release()
	if err := table.Cover(32); err != nil {
		t.Fatal(err)
	}
	seq, err := b.NewSession(table, 32, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer seq.Close()

	prompt := []int32{2, 5, 8, 13, 21}
	l1, err := rt.Forward(prompt)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := seq.Prefill(prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	assertSameBits(t, "qwen4 prefill logits", l1, l2)
	d1, err := rt.Step(34)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := seq.Decode(34)
	if err != nil {
		t.Fatal(err)
	}
	assertSameBits(t, "qwen4 decode logits", d1, d2)
}
