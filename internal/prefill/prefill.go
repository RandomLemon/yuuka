// Package prefill holds the prefill chunk geometry that the pure-Go loader
// helpers and the HIP execution packages share, so the default is defined once
// across the build-tag boundary.
package prefill

// DefaultChunk is the shared default prefill chunk size in tokens.
const DefaultChunk = 512
