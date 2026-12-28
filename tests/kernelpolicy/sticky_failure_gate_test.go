package kernelpolicy

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// stickyField matches a struct field that would re-implement the shared
// session gate's sticky-failure state inside an architecture package.
var stickyField = regexp.MustCompile(`^\s*failed\s+error\s*$`)

// stickyAssign matches an assignment to a sticky-failure field of any name.
var stickyAssign = regexp.MustCompile(`\b\w+\.failed\s*=[^=]`)

// localOwner matches a package-local method that would re-implement the
// sticky-failure contract the shared gate owns.
var localOwner = regexp.MustCompile(`^func \([^)]*\) (?:failLocked|stickyLocked)\(`)

// unsynchronizedRecord matches a recording that skips the injected
// synchronization.
var unsynchronizedRecord = regexp.MustCompile(`\bgate\.Record\(`)

// gateViolations returns every line of src that re-implements or bypasses the
// shared sticky-failure gate: a local sticky field, an assignment to one, a
// package-local recording helper, or - when requireSync is set - a recording
// that skips the injected synchronization.
func gateViolations(src string, requireSync bool) []string {
	var out []string
	for _, line := range strings.Split(src, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "//") {
			continue
		}
		switch {
		case stickyField.MatchString(line):
			out = append(out, "local sticky field: "+trimmed)
		case stickyAssign.MatchString(line):
			out = append(out, "sticky failure assigned directly: "+trimmed)
		case localOwner.MatchString(line):
			out = append(out, "package-local sticky-failure helper: "+trimmed)
		case requireSync && unsynchronizedRecord.MatchString(line):
			out = append(out, "failure recorded without synchronization: "+trimmed)
		}
	}
	return out
}

// TestStickyFailureDetection covers the detector itself: a local sticky field, a
// direct assignment, a package-local helper, and a recording that skips the
// synchronization must be reported; a recording through the shared gate must
// not be.
func TestStickyFailureDetection(t *testing.T) {
	const violating = `package p

type session struct {
	failed error
}

func (s *session) decode() error {
	s.failed = err
	return s.failed
}
`
	const localHelper = `package p

func (s *session) failLocked(err error) error {
	return err
}
`
	const unsynchronized = `package p

func (s *session) decode() error {
	return s.gate.Record(err)
}
`
	const routed = `package p

type session struct {
	gate core.SessionGate
}

func (s *session) decode() error {
	s.gate.Fail(err, s.syncFailure)
	return s.gate.Err()
}
`
	for _, tc := range []struct {
		name        string
		src         string
		requireSync bool
		want        int
	}{
		{"local field and assignment", violating, true, 2},
		{"package-local helper", localHelper, true, 1},
		{"recording without synchronization", unsynchronized, true, 1},
		{"recording through the gate", routed, true, 0},
		{"recording without synchronization allowed", unsynchronized, false, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := gateViolations(tc.src, tc.requireSync); len(got) != tc.want {
				t.Fatalf("detector found %d violations (%v), want %d", len(got), tc.want, tc.want)
			}
		})
	}
}

// TestStickyFailureHasOneOwner asserts that the sticky-failure contract lives in
// engine/gpu/core only: no architecture package declares its own sticky field,
// assigns one directly, or keeps a package-local recording helper, so a failure
// path can never skip the synchronization that makes in-flight device work safe
// to reuse or release. qwen4exp additionally may not record a failure without
// that synchronization, because an in-flight shared-expert side-stream range
// must finish before the caller reuses state.
func TestStickyFailureHasOneOwner(t *testing.T) {
	for _, pkg := range []struct {
		dir         string
		requireSync bool
	}{
		{filepath.Join("..", "..", "engine", "gpu", "qwen35"), false},
		{filepath.Join("..", "..", "engine", "gpu", "qwen4exp"), true},
	} {
		entries, err := os.ReadDir(pkg.dir)
		if err != nil {
			t.Fatal(err)
		}
		for _, entry := range entries {
			name := entry.Name()
			if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
				continue
			}
			data, err := os.ReadFile(filepath.Join(pkg.dir, name))
			if err != nil {
				t.Fatal(err)
			}
			for _, violation := range gateViolations(string(data), pkg.requireSync) {
				t.Errorf("%s/%s: %s", filepath.Base(pkg.dir), name, violation)
			}
		}
	}
}
