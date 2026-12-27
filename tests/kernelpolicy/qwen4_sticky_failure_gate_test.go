package kernelpolicy

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// stickyAssign matches an assignment to the qwen4exp sticky-failure field.
var stickyAssign = regexp.MustCompile(`\bs\.failed = `)

// funcStart matches a top-level function or method declaration.
var funcStart = regexp.MustCompile(`^func (?:\([^)]*\) )?(\w+)`)

// stickyViolations returns every line of src that assigns the sticky-failure
// field outside the owning helper. Two shapes are allowed: the helper body
// itself, and a multi-assignment that clears the field (its right-hand side
// ends in nil).
func stickyViolations(src string) []string {
	lines := strings.Split(src, "\n")
	var out []string
	enclosing := ""
	for _, line := range lines {
		if m := funcStart.FindStringSubmatch(line); m != nil {
			enclosing = m[1]
		}
		if !stickyAssign.MatchString(line) {
			continue
		}
		if enclosing == "failLocked" {
			continue
		}
		if strings.Contains(line, "s.failed = s.failLocked(") {
			continue
		}
		rhs := line[strings.Index(line, "s.failed = ")+len("s.failed = "):]
		if strings.HasSuffix(strings.TrimSpace(rhs), "nil") {
			continue
		}
		out = append(out, strings.TrimSpace(line))
	}
	return out
}

// TestStickyFailureDetection covers the detector itself: a raw assignment, an
// assignment that keeps its own stream synchronization, and a helper that does
// not route through the owner must be reported; the owner body, a routed
// assignment, and a clearing assignment must not be.
func TestStickyFailureDetection(t *testing.T) {
	const violating = `package p

func (s *Qwen4Session) decode() error {
	s.failed = err
	return s.failed
}
`
	const routed = `package p

func (s *Qwen4Session) decode() error {
	s.failed = s.failLocked(err)
	return s.failed
}
`
	const clearing = `package p

func (s *Qwen4Session) reset() {
	s.position, s.mtpPos, s.failed = 0, 0, nil
}
`
	const owner = `package p

func (s *Qwen4Session) failLocked(err error) error {
	s.failed = errors.Join(err, syncBothStreams(s.model))
	return s.failed
}
`
	for _, tc := range []struct {
		name string
		src  string
		want int
	}{
		{"raw assignment", violating, 1},
		{"routed assignment", routed, 0},
		{"clearing assignment", clearing, 0},
		{"owner body", owner, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := stickyViolations(tc.src); len(got) != tc.want {
				t.Fatalf("detector found %d violations (%v), want %d", len(got), got, tc.want)
			}
		})
	}
}

// TestQwen4StickyFailureHasOneOwner asserts that every qwen4exp path that
// records a sticky session failure goes through failLocked, so the failure
// contract - record the error and synchronize both model streams before the
// caller may reuse or release state - has a single implementation. A raw
// assignment would silently skip the synchronization of an in-flight
// shared-expert side-stream range.
func TestQwen4StickyFailureHasOneOwner(t *testing.T) {
	dir := filepath.Join("..", "..", "engine", "gpu", "qwen4exp")
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read %s: %v", dir, err)
	}
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		for _, line := range stickyViolations(string(data)) {
			t.Errorf("%s: sticky failure assigned outside failLocked: %s", name, line)
		}
	}
}
