//go:build hip && linux

package qwen35

import (
	"errors"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"path/filepath"
	"sync"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func openTinySessionRuntime(t *testing.T) *Runtime {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny-modelqwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	model, err := modelqwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	rt, err := New(model, 16)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	t.Cleanup(func() { _ = rt.Close() })
	return rt
}

func TestSessionStickyFailureResetAndRestore(t *testing.T) {
	rt := openTinySessionRuntime(t)
	s := rt.session
	sentinel := errors.New("injected post-submit failure")

	s.model.stepMu.Lock()
	failedErr := s.failLocked(sentinel)
	s.model.stepMu.Unlock()
	if !errors.Is(failedErr, sentinel) {
		t.Fatalf("failLocked error = %v, want wrapped sentinel", failedErr)
	}

	if _, err := s.Prefill([]int32{1, 2}, true); !errors.Is(err, sentinel) {
		t.Fatalf("Prefill on failed session = %v, want sticky failure", err)
	}
	if _, err := s.Decode(1); !errors.Is(err, sentinel) {
		t.Fatalf("Decode on failed session = %v, want sticky failure", err)
	}
	if _, err := s.PrefillLogits([]int32{1, 2}); !errors.Is(err, sentinel) {
		t.Fatalf("PrefillLogits on failed session = %v, want sticky failure", err)
	}
	if _, err := s.Snapshot(); !errors.Is(err, sentinel) {
		t.Fatalf("Snapshot on failed session = %v, want sticky failure", err)
	}
	if err := s.SetPosition(3); !errors.Is(err, sentinel) {
		t.Fatalf("SetPosition on failed session = %v, want sticky failure", err)
	}
	if _, err := s.ProfileStep(1); !errors.Is(err, sentinel) {
		t.Fatalf("ProfileStep on failed session = %v, want sticky failure", err)
	}
	if _, _, err := s.ForwardTrace([]int32{1}); !errors.Is(err, sentinel) {
		t.Fatalf("ForwardTrace on failed session = %v, want sticky failure", err)
	}

	// Snapshot captured before failure restores cleanly and clears failure.
	if err := s.Reset(); err != nil {
		t.Fatalf("Reset on failed session must be allowed to recover: %v", err)
	}
	snap, err := s.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Prefill([]int32{1, 2, 3}, true); err != nil {
		t.Fatal(err)
	}
	posBefore := s.Position()
	if posBefore == 0 {
		t.Fatal("Prefill did not advance position")
	}

	s.model.stepMu.Lock()
	s.failLocked(sentinel)
	s.model.stepMu.Unlock()
	if err := s.Restore(snap); err != nil {
		t.Fatalf("Restore recovery failed: %v", err)
	}
	if err := s.SetPosition(2); err != nil {
		t.Fatalf("SetPosition after successful Restore failed: %v", err)
	}
	if s.Position() != 2 {
		t.Fatalf("Position = %d, want 2", s.Position())
	}

	// Close is terminal for Reset and public ops; Runtime.Reset reports closed.
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if err := s.Reset(); err == nil {
		t.Fatal("closed Session.Reset returned nil")
	}
	if _, err := s.Decode(1); err == nil {
		t.Fatal("closed Session.Decode returned nil")
	}
	if err := rt.Close(); err != nil {
		t.Fatal(err)
	}
	if err := rt.Reset(); err == nil {
		t.Fatal("closed Runtime.Reset returned nil")
	}
}

func TestSessionConcurrentPositionAndClose(t *testing.T) {
	rt := openTinySessionRuntime(t)
	s := rt.session
	var wg sync.WaitGroup
	stop := make(chan struct{})
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_ = s.Position()
					_ = s.GraphActive()
					_ = s.Capacity()
				}
			}
		}()
	}
	// Concurrent Close must not race with Position/GraphActive readers.
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	close(stop)
	wg.Wait()
	if err := s.Reset(); err == nil {
		t.Fatal("Reset after concurrent Close returned nil")
	}
}

func TestSessionCloseSyncsBeforeFreeingState(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-modelqwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	qmodel, err := modelqwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	// Small pool with 4-token blocks so fresh tables recycle released KV blocks.
	m, err := Open(qmodel, core.Options{Blocks: 8, BlockSize: 4, PrefillChunk: 16}, Qwen35Options{})
	if err != nil {
		t.Skipf("HIP model unavailable: %v", err)
	}
	defer m.Close()

	newTableSession := func() (*memory.Table, *Session) {
		table := memory.NewTable(m.alloc)
		if err := table.Cover(16); err != nil {
			t.Fatal(err)
		}
		s, err := m.NewSession(table, 0, nil, core.SessionOptions{Capacity: 16})
		if err != nil {
			table.Release()
			t.Fatal(err)
		}
		return table, s
	}

	// Reference logits from a clean synchronous prefill, then release blocks.
	refTable, refS := newTableSession()
	ref, err := refS.Prefill([]int32{1, 2, 3}, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := refS.Close(); err != nil {
		t.Fatal(err)
	}
	refTable.Release()

	for iter := 0; iter < 8; iter++ {
		table, s := newTableSession()
		// Submit GPU plan work on the model stream without host wait and
		// immediately close the session. release() must synchronize the stream
		// before destroying plans and state buffers so KV blocks can be reused.
		if err := s.plan.Execute(m.stream, 1, uint32(iter), true, nil); err != nil {
			t.Fatalf("async Execute failed: %v", err)
		}
		if err := s.Close(); err != nil {
			t.Fatalf("Close after in-flight submission failed: %v", err)
		}
		table.Release()

		// Fresh session on recycled KV blocks must reproduce reference logits.
		table2, s2 := newTableSession()
		got, err := s2.Prefill([]int32{1, 2, 3}, true)
		if err != nil {
			t.Fatal(err)
		}
		maxDiff := 0.0
		for i := range ref {
			d := float64(ref[i] - got[i])
			if d < 0 {
				d = -d
			}
			if d > maxDiff {
				maxDiff = d
			}
		}
		if err := s2.Close(); err != nil {
			t.Fatal(err)
		}
		table2.Release()
		if maxDiff > 1e-4 {
			t.Fatalf("iter %d logits drifted after in-flight close: maxDiff=%g", iter, maxDiff)
		}
	}
}
