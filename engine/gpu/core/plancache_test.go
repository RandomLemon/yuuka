//go:build hip && linux

package core

import (
	"errors"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// TestPlanCacheGenerationInvalidation pins the cache contract: a miss builds
// and caches, a hit returns the same plan, a generation change closes the
// whole set, an unchanged generation keeps it, and Close empties the cache.
func TestPlanCacheGenerationInvalidation(t *testing.T) {
	var cache PlanCache[string]
	builds := 0
	build := func() (*hip.Plan, error) {
		builds++
		return new(hip.Plan), nil
	}

	if cache.Len() != 0 || cache.Get("a") != nil {
		t.Fatal("a fresh cache is not empty")
	}
	first, err := cache.GetOrBuild("a", build)
	if err != nil || first == nil || builds != 1 || cache.Len() != 1 {
		t.Fatalf("first GetOrBuild: plan=%v err=%v builds=%d len=%d", first, err, builds, cache.Len())
	}
	again, err := cache.GetOrBuild("a", build)
	if err != nil || again != first || builds != 1 {
		t.Fatalf("cached GetOrBuild rebuilt: plan=%v err=%v builds=%d", again, err, builds)
	}
	if cache.Get("a") != first {
		t.Fatal("Get did not return the cached plan")
	}

	// A different key builds a different plan.
	second, err := cache.GetOrBuild("b", build)
	if err != nil || second == first || builds != 2 || cache.Len() != 2 {
		t.Fatalf("second key: plan=%v err=%v builds=%d len=%d", second, err, builds, cache.Len())
	}

	// The first Sync adopts the generation and drops anything cached before the
	// cache had a baseline, so a plan can never outlive the state it was built
	// against.
	if err := cache.Sync(7); err != nil || cache.Len() != 0 {
		t.Fatalf("first Sync: err=%v len=%d", err, cache.Len())
	}
	first, err = cache.GetOrBuild("a", build)
	if err != nil || builds != 3 {
		t.Fatalf("rebuild after the first Sync: plan=%v err=%v builds=%d", first, err, builds)
	}
	if _, err := cache.GetOrBuild("b", build); err != nil || builds != 4 || cache.Len() != 2 {
		t.Fatalf("second key after the first Sync: err=%v builds=%d len=%d", err, builds, cache.Len())
	}

	// The same generation keeps the set.
	if err := cache.Sync(7); err != nil || cache.Len() != 2 || cache.Get("a") != first {
		t.Fatalf("Sync with an unchanged generation dropped plans: err=%v len=%d", err, cache.Len())
	}

	// An advanced generation closes the whole set and empties the cache.
	if err := cache.Sync(8); err != nil || cache.Len() != 0 || cache.Get("a") != nil {
		t.Fatalf("Sync with a new generation: err=%v len=%d", err, cache.Len())
	}
	rebuilt, err := cache.GetOrBuild("a", build)
	if err != nil || rebuilt == first || builds != 5 {
		t.Fatalf("rebuild after invalidation: plan=%v err=%v builds=%d", rebuilt, err, builds)
	}

	// Range visits every entry.
	seen := map[string]bool{}
	cache.Range(func(key string, _ *hip.Plan) { seen[key] = true })
	if !seen["a"] {
		t.Fatalf("Range visited %v, want the cached key", seen)
	}

	if err := cache.Close(); err != nil || cache.Len() != 0 {
		t.Fatalf("Close: err=%v len=%d", err, cache.Len())
	}
}

// TestPlanCacheBuildFailureAndPut pins that a failed build caches nothing, that
// a builder that returns neither a plan nor an error is an error rather than a
// nil plan, and that Put takes ownership of a caller-built plan.
func TestPlanCacheBuildFailureAndPut(t *testing.T) {
	var cache PlanCache[int]
	sentinel := errors.New("build failed")
	if plan, err := cache.GetOrBuild(1, func() (*hip.Plan, error) { return nil, sentinel }); !errors.Is(err, sentinel) || plan != nil {
		t.Fatalf("failed build: plan=%v err=%v", plan, err)
	}
	if cache.Len() != 0 {
		t.Fatal("a failed build cached a plan")
	}
	if plan, err := cache.GetOrBuild(2, func() (*hip.Plan, error) { return nil, nil }); err == nil || plan != nil {
		t.Fatalf("empty build: plan=%v err=%v, want an error", plan, err)
	}

	injected := new(hip.Plan)
	cache.Put(3, injected)
	if cache.Get(3) != injected || cache.Len() != 1 {
		t.Fatal("Put did not cache the injected plan")
	}
}

// TestPlanCacheSetIsolatesDiagnostics pins that a diagnostic entry never
// aliases or evicts a production entry and that one Sync invalidates both.
func TestPlanCacheSetIsolatesDiagnostics(t *testing.T) {
	var set PlanCacheSet[string, string]
	prod := new(hip.Plan)
	diag := new(hip.Plan)
	if _, err := set.Production().GetOrBuild("k", func() (*hip.Plan, error) { return prod, nil }); err != nil {
		t.Fatal(err)
	}
	if _, err := set.Diagnostic().GetOrBuild("k", func() (*hip.Plan, error) { return diag, nil }); err != nil {
		t.Fatal(err)
	}
	if set.Production().Get("k") != prod || set.Diagnostic().Get("k") != diag {
		t.Fatal("a diagnostic entry aliased a production entry")
	}
	if set.Production().Len() != 1 || set.Diagnostic().Len() != 1 {
		t.Fatalf("cache sizes: production=%d diagnostic=%d", set.Production().Len(), set.Diagnostic().Len())
	}
	if err := set.Sync(3); err != nil {
		t.Fatal(err)
	}
	if set.Production().Len() != 0 || set.Diagnostic().Len() != 0 {
		t.Fatalf("Sync left entries: production=%d diagnostic=%d",
			set.Production().Len(), set.Diagnostic().Len())
	}
	if err := set.Close(); err != nil {
		t.Fatal(err)
	}
}
