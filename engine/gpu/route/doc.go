//go:build hip && linux

// Package route owns the measured HIP route-selection policy consumed by the
// GPU planners. It contains no device handles, performs no I/O, and has no cgo
// dependency, so policy changes that follow benchmark measurements stay
// separate from the backend ABI and structural plan validation.
//
// Quantization capability traits and structural plan-field constants stay in
// backend/hip/route; this package re-exports them for the planners.
package route
