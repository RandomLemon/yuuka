//go:build hip && linux

package core

import "strings"

// BaseArch returns the device architecture without its feature suffix
// ("gfx1151:xnack-" -> "gfx1151"). Every measured-route predicate must use
// this predicate rather than comparing a raw device string or hand-parsing
// the colon suffix.
func BaseArch(arch string) string {
	base, _, _ := strings.Cut(arch, ":")
	return base
}

// IsMeasuredTarget reports whether arch (with or without a feature suffix) is
// the measured reference architecture, gfx1151.
func IsMeasuredTarget(arch string) bool {
	return BaseArch(arch) == "gfx1151"
}
