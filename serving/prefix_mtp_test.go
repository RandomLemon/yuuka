package serving

import (
	"context"
	"slices"
	"testing"

	"github.com/yuuka-ai/yuuka/scheduler"
)

func TestMTPAndPlainPrefixCoexistWithoutClobbering(t *testing.T) {
	h := newTinyHarness(t)
	manager := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 4096), 4096, true, scheduler.Config{})
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	base := h.prompt(t, "Hello world")
	mtp1, err := manager.Generate(context.Background(), Request{
		Prompt: base, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil || mtp1.PrefixCacheHit {
		t.Fatalf("first MTP base should miss: %+v %v", mtp1, err)
	}

	// Plain request on the exact same prompt: even if plain lookup reuses the
	// MTP envelope, its own plain snapshot insert must NOT destroy the cached
	// MTP-ready snapshot.
	plain1, err := manager.Generate(context.Background(), Request{
		Prompt: base, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatalf("plain request failed: %v", err)
	}
	if !slices.Equal(plain1.Tokens, mtp1.Tokens) {
		t.Fatalf("plain tokens %v differ from MTP tokens %v", plain1.Tokens, mtp1.Tokens)
	}

	// Directly insert a plain-state entry for the exact same token sequence to
	// prove tag-keyed storage keeps the MTP entry intact even when plain inserts.
	plainBlocks := make([]int, 0)
	nBlocks := (len(base) + manager.backend.BlockSize() - 1) / manager.backend.BlockSize()
	for i := 0; i < nBlocks; i++ {
		id, err := manager.alloc.Acquire()
		if err != nil {
			t.Fatal(err)
		}
		plainBlocks = append(plainBlocks, id)
	}
	if err := manager.cache.Insert(base, plainBlocks, []byte("plain-only-state"), []byte{1}); err != nil {
		t.Fatalf("plain insert into cache: %v", err)
	}

	// A second MTP request on the exact same prefix must still hit the MTP-ready
	// cached snapshot (old code clobbered it with the plain YQ4S snapshot above).
	mtp2, err := manager.Generate(context.Background(), Request{
		Prompt: base, MaxTokens: 5, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil {
		t.Fatalf("second MTP failed: %v", err)
	}
	if !mtp2.PrefixCacheHit || mtp2.PrefixTokens != len(base) {
		t.Fatalf("second MTP request did not hit preserved MTP cache entry: %+v", mtp2)
	}
	if !slices.Equal(mtp2.Tokens, plain1.Tokens) {
		t.Fatalf("second MTP tokens %v, plain %v", mtp2.Tokens, plain1.Tokens)
	}
}

func TestMTPPrefixSharingPolicyFollowsBackendCapability(t *testing.T) {
	h := newTinyHarness(t)
	long := h.prompt(t, "Hello world, the capital of France is")
	if len(long) < 16 {
		t.Fatalf("tiny prompt has %d tokens, want at least 16", len(long))
	}
	prompt := long[:16] // block aligned for the fake backend's block size 8
	backend := newFakeMTPBackendWithResume(t, h, true, 4096, false)
	manager := newMTPTestManager(t, h, backend, 4096, true, scheduler.Config{})
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	// Seed the MTP-ready cache entry for the aligned prompt.
	first, err := manager.Generate(context.Background(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil || first.PrefixCacheHit {
		t.Fatalf("seed MTP request = %+v, err %v", first, err)
	}

	// A backend whose resume never writes cached positions shares the last full
	// cached block.
	backend.copies.Store(0)
	shared, err := manager.Generate(context.Background(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !shared.PrefixCacheHit || shared.PrefixTokens != len(prompt) {
		t.Fatalf("shared-policy request = %+v, want prefix hit of %d", shared, len(prompt))
	}
	if got := backend.copies.Load(); got != 0 {
		t.Fatalf("shared-policy prefix hit copied %d blocks, want 0", got)
	}
	if !slices.Equal(shared.Tokens, first.Tokens) {
		t.Fatalf("shared-policy tokens %v, want %v", shared.Tokens, first.Tokens)
	}

	// A backend whose resume may mutate the last cached position keeps the last
	// full block private with one copy.
	backend.resumeMutates = true
	backend.copies.Store(0)
	private, err := manager.Generate(context.Background(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !private.PrefixCacheHit || private.PrefixTokens != len(prompt) {
		t.Fatalf("mutating-policy request = %+v, want prefix hit of %d", private, len(prompt))
	}
	if got := backend.copies.Load(); got != 1 {
		t.Fatalf("mutating-policy prefix hit copied %d blocks, want 1", got)
	}
	if !slices.Equal(private.Tokens, first.Tokens) {
		t.Fatalf("mutating-policy tokens %v, want %v", private.Tokens, first.Tokens)
	}
}

func TestMTPPrefixLookupFallsBackToShorterMTPReadyPrefix(t *testing.T) {
	h := newTinyHarness(t)
	manager := newMTPTestManager(t, h, newFakeMTPBackend(t, h, true, 8192), 8192, true, scheduler.Config{})
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	shortPrompt := h.prompt(t, "Hello")
	longPrompt := h.prompt(t, "Hello world, this is a much longer prompt with suffix")

	// Cache a short MTP prefix first.
	shortMTP, err := manager.Generate(context.Background(), Request{
		Prompt: shortPrompt, MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil || shortMTP.PrefixCacheHit {
		t.Fatalf("short MTP prefill: %+v %v", shortMTP, err)
	}
	// Cache a longer plain-only prefix sharing the same token prefix. On old code
	// this also overwrote entries and Lookup returned only the longest plain match,
	// causing MTP lookups for longPrompt to miss even though a shorter MTP prefix exists.
	if _, err := manager.Generate(context.Background(), Request{
		Prompt: longPrompt, MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
	}); err != nil {
		t.Fatal(err)
	}

	// An MTP request for longPrompt must reuse the shorter MTP-ready prefix via
	// LookupFiltered rather than missing on the longer plain entry.
	mtpSuffix, err := manager.Generate(context.Background(), Request{
		Prompt: longPrompt, MaxTokens: 4, Sampler: samplerFor(t, h.tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !mtpSuffix.PrefixCacheHit || mtpSuffix.PrefixTokens != len(shortPrompt) {
		t.Fatalf("MTP suffix lookup = %+v, want hit on shorter MTP prefix of %d tokens", mtpSuffix, len(shortPrompt))
	}
}
