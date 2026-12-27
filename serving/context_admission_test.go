package serving

import (
	"errors"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/scheduler"
)

// TestNewManagerRejectsOversizedContext pins that an explicitly requested
// context size the KV pool cannot map fails instead of being clamped silently.
// The effective context used to be reported as the requested one by the HTTP
// layer while the manager enforced the pool capacity, so the API admitted a
// prompt the manager then rejected.
func TestNewManagerRejectsOversizedContext(t *testing.T) {
	h := newTinyHarness(t)
	// 8 blocks of 16 tokens map 128 positions.
	backend, err := newTestQwen35Backend(h.model, "context-admission-test", 8, 16)
	if err != nil {
		t.Fatal(err)
	}
	opts := func(contextSize int) Options {
		return Options{
			ContextSize: contextSize,
			Scheduler: scheduler.Config{
				MaxActive:      1,
				MaxQueue:       1,
				RequestTimeout: time.Second,
			},
		}
	}

	if _, err := NewManager(backend, h.tok, opts(129)); !errors.Is(err, ErrContextLength) {
		t.Fatalf("oversized context: err = %v, want ErrContextLength", err)
	}

	exact, err := NewManager(backend, h.tok, opts(128))
	if err != nil {
		t.Fatalf("context at pool capacity: %v", err)
	}
	if got := exact.Limits().ContextSize; got != 128 {
		t.Fatalf("context at pool capacity = %d, want 128", got)
	}
	if err := exact.Close(); err != nil {
		t.Fatalf("close manager at pool capacity: %v", err)
	}

	auto, err := NewManager(backend, h.tok, opts(0))
	if err != nil {
		t.Fatalf("unset context: %v", err)
	}
	if got := auto.Limits().ContextSize; got != 128 {
		t.Fatalf("unset context = %d, want the pool capacity 128", got)
	}
	if err := auto.Close(); err != nil {
		t.Fatalf("close manager with unset context: %v", err)
	}
}
