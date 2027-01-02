//go:build hip && linux

package core

import "testing"

func TestBaseArchAndMeasuredTarget(t *testing.T) {
	for _, tc := range []struct {
		arch   string
		base   string
		target bool
	}{
		{"gfx1151", "gfx1151", true},
		{"gfx1151:xnack-", "gfx1151", true},
		{"gfx1151:xnack+", "gfx1151", true},
		{"gfx1100", "gfx1100", false},
		{"gfx1151-other", "gfx1151-other", false},
	} {
		if got := BaseArch(tc.arch); got != tc.base {
			t.Errorf("BaseArch(%q) = %q, want %q", tc.arch, got, tc.base)
		}
		if got := IsMeasuredTarget(tc.arch); got != tc.target {
			t.Errorf("IsMeasuredTarget(%q) = %v, want %v", tc.arch, got, tc.target)
		}
	}
}
