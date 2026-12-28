//go:build hip && linux

package core

import (
	"errors"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// openWorkspaceDevice returns the HIP device the workspace helpers allocate
// from. Only a device-open failure may skip; every later failure fails.
func openWorkspaceDevice(t *testing.T) *hip.Device {
	t.Helper()
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	return dev
}

// assertClosed fails when buf still accepts a transfer, that is when it was not
// released.
func assertClosed(t *testing.T, dev *hip.Device, buf *hip.Buffer, label string) {
	t.Helper()
	if err := dev.Upload(buf, []byte{1, 2, 3, 4}); err == nil ||
		!strings.Contains(err.Error(), "buffer is closed") {
		t.Fatalf("%s still accepts a transfer (err=%v), want a released buffer", label, err)
	}
}

// assertOpen fails when buf rejects a transfer, that is when it was released.
func assertOpen(t *testing.T, dev *hip.Device, buf *hip.Buffer, label string) {
	t.Helper()
	if err := dev.Upload(buf, []byte{1, 2, 3, 4}); err != nil {
		t.Fatalf("%s rejects a transfer: %v", label, err)
	}
}

// TestAllocSpecsRollsBackOnFailure pins the allocation-with-rollback contract:
// allocation stops at the first failure, every buffer allocated so far is
// released, the targets it wrote are cleared, and the injected error stays
// reachable.
func TestAllocSpecsRollsBackOnFailure(t *testing.T) {
	dev := openWorkspaceDevice(t)
	var targets [4]*hip.Buffer
	specs := make([]BufferSpec, len(targets))
	for i := range targets {
		specs[i] = BufferSpec{Target: &targets[i], Bytes: 64}
	}

	sentinel := errors.New("injected allocation failure")
	var allocated []*hip.Buffer
	calls := 0
	alloc := func(bytes uint64) (*hip.Buffer, error) {
		calls++
		if calls == 3 {
			return nil, sentinel
		}
		buf, err := dev.Alloc(bytes)
		if err != nil {
			return nil, err
		}
		allocated = append(allocated, buf)
		return buf, nil
	}

	list, err := AllocSpecs(specs, alloc)
	if err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("AllocSpecs error = %v, want the injected failure", err)
	}
	if list != nil {
		t.Fatalf("AllocSpecs returned %d buffers on failure", len(list))
	}
	if calls != 3 {
		t.Fatalf("allocator called %d times, want 3", calls)
	}
	for i, target := range targets {
		if target != nil {
			t.Fatalf("target %d was left set to %v after rollback", i, target)
		}
	}
	if len(allocated) != 2 {
		t.Fatalf("allocated %d buffers before the failure, want 2", len(allocated))
	}
	for i, buf := range allocated {
		assertClosed(t, dev, buf, "rolled-back buffer")
		_ = i
	}

	// The control proves the closed check is meaningful: a live buffer accepts
	// the same transfer.
	live, err := dev.Alloc(64)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = live.Close() }()
	assertOpen(t, dev, live, "live buffer")
}

// TestAllocSpecsRejectsMissingTargetAndEmptyAllocation pins the two programming
// errors the helper refuses instead of writing a nil buffer into a workspace.
func TestAllocSpecsRejectsMissingTargetAndEmptyAllocation(t *testing.T) {
	dev := openWorkspaceDevice(t)
	var target *hip.Buffer
	calls := 0
	alloc := func(bytes uint64) (*hip.Buffer, error) {
		calls++
		return dev.Alloc(bytes)
	}

	list, err := AllocSpecs([]BufferSpec{{Bytes: 64}, {Target: &target, Bytes: 64}}, alloc)
	if err == nil || !strings.Contains(err.Error(), "no target") || list != nil || calls != 0 {
		t.Fatalf("missing target: err=%v list=%v calls=%d", err, list, calls)
	}

	list, err = AllocSpecs([]BufferSpec{{Target: &target, Bytes: 64}},
		func(uint64) (*hip.Buffer, error) { return nil, nil })
	if err == nil || !strings.Contains(err.Error(), "no buffer and no error") || list != nil || target != nil {
		t.Fatalf("empty allocation: err=%v list=%v target=%v", err, list, target)
	}
}

// TestWorkspaceSwapOrdersSyncInstallAndClose pins the resize sequence: a
// synchronization failure closes the new set and leaves the old workspace live
// without installing anything, and a successful swap synchronizes, installs
// while the old set is still usable, and only then closes the old set.
func TestWorkspaceSwapOrdersSyncInstallAndClose(t *testing.T) {
	dev := openWorkspaceDevice(t)
	alloc := func(n int) []*hip.Buffer {
		t.Helper()
		out := make([]*hip.Buffer, n)
		for i := range out {
			buf, err := dev.Alloc(64)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = buf
		}
		return out
	}

	t.Run("synchronization failure rolls back", func(t *testing.T) {
		next, extraNext := alloc(2), alloc(1)
		old, extraOld := alloc(2), alloc(1)
		sentinel := errors.New("injected synchronization failure")
		installed := 0
		err := WorkspaceSwap{
			Next: next, Old: old, ExtraNext: extraNext, ExtraOld: extraOld,
			Sync:    func() error { return sentinel },
			Install: func() { installed++ },
		}.Commit()
		if err == nil || !errors.Is(err, sentinel) {
			t.Fatalf("Commit error = %v, want the injected synchronization failure", err)
		}
		if installed != 0 {
			t.Fatal("a failed synchronization installed the new workspace")
		}
		for i, buf := range append(append([]*hip.Buffer{}, next...), extraNext...) {
			assertClosed(t, dev, buf, "new buffer")
			_ = i
		}
		for i, buf := range append(append([]*hip.Buffer{}, old...), extraOld...) {
			assertOpen(t, dev, buf, "old buffer")
			_ = i
		}
		for _, buf := range append(append([]*hip.Buffer{}, old...), extraOld...) {
			if err := buf.Close(); err != nil {
				t.Fatal(err)
			}
		}
	})

	t.Run("successful swap", func(t *testing.T) {
		next, extraNext := alloc(2), alloc(1)
		old, extraOld := alloc(2), alloc(1)
		order := []string{}
		installed := 0
		err := WorkspaceSwap{
			Next: next, Old: old, ExtraNext: extraNext, ExtraOld: extraOld,
			Sync: func() error {
				order = append(order, "sync")
				// The old set must still be usable while the swap is pending.
				assertOpen(t, dev, old[0], "old buffer at synchronize")
				return nil
			},
			Install: func() {
				installed++
				order = append(order, "install")
				assertOpen(t, dev, old[0], "old buffer at install")
				assertOpen(t, dev, next[0], "new buffer at install")
			},
		}.Commit()
		if err != nil {
			t.Fatalf("Commit: %v", err)
		}
		if installed != 1 || len(order) != 2 || order[0] != "sync" || order[1] != "install" {
			t.Fatalf("sequence = %v (installed %d times), want sync then install once", order, installed)
		}
		for _, buf := range append(append([]*hip.Buffer{}, old...), extraOld...) {
			assertClosed(t, dev, buf, "replaced buffer")
		}
		for _, buf := range append(append([]*hip.Buffer{}, next...), extraNext...) {
			assertOpen(t, dev, buf, "live buffer")
			if err := buf.Close(); err != nil {
				t.Fatal(err)
			}
		}
	})
}
