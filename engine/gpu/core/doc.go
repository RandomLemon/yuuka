//go:build hip && linux

// Package core provides shared HIP execution scaffolding for the per-model
// engine/gpu packages. It owns the launch-option contract, graph-mode
// resolution, device buffer and plan-cache cleanup helpers, and the matrix
// capability checks that both qwen35 and qwen4exp use. Model weights, plan
// builders, and architecture-specific session state stay in the architecture
// packages.
package core
