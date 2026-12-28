//go:build hip && linux

package gputest

import "testing"

// TestComparisonHelpers pins the shared comparison helpers both architecture
// packages use: the largest absolute difference, the index of the largest
// value, and the engine argmax.
func TestComparisonHelpers(t *testing.T) {
	if got := MaxDiff([]float32{1, 2, 3}, []float32{1, 2.5, 3}); got != 0.5 {
		t.Fatalf("MaxDiff = %v, want 0.5", got)
	}
	if got := MaxDiff([]float32{1, 2}, []float32{1, 2}); got != 0 {
		t.Fatalf("MaxDiff of equal slices = %v, want 0", got)
	}
	if got := MaxDiff([]float32{-1, -2}, []float32{1, 2}); got != 4 {
		t.Fatalf("MaxDiff across signs = %v, want 4", got)
	}
	if got := Top1([]float32{1, 5, 3}); got != 1 {
		t.Fatalf("Top1 = %d, want 1", got)
	}
	if got := Top1([]float32{7}); got != 0 {
		t.Fatalf("Top1 of one value = %d, want 0", got)
	}
	if got := Argmax([]float32{1, 5, 3}); got != 1 {
		t.Fatalf("Argmax = %d, want 1", got)
	}
	if BenchmarkText == "" {
		t.Fatal("BenchmarkText is empty")
	}
}

// TestRequireHIPAndOK pins that the shared probe and assertion are usable: the
// probe either skips or returns, and the assertion fails the test on an error.
// A failure inside this test would be reported by the parent run, so the
// assertion is exercised through a subtest that is expected to fail.
func TestRequireHIPAndOK(t *testing.T) {
	RequireHIP(t)
	OK(t, nil)
	t.Run("OK fails on an error", func(t *testing.T) {
		inner := &testing.T{}
		// OK reports through t.Fatal, which calls runtime.Goexit on a real
		// test; the guard below keeps the outer test alive.
		defer func() { _ = recover() }()
		done := make(chan struct{})
		go func() {
			defer close(done)
			defer func() { _ = recover() }()
			OK(inner, errAssert)
		}()
		<-done
		if !inner.Failed() {
			t.Fatal("OK did not fail the test on an error")
		}
	})
}

var errAssert = &assertError{}

type assertError struct{}

func (*assertError) Error() string { return "injected" }
