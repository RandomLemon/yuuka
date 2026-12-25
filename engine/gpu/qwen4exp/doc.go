//go:build hip && linux

// Package qwen4exp executes Qwen3.8-Flash-Next (qwen4exp) models on the HIP
// backend. Qwen4Model owns device weights, activations, paged KV and indexer
// pools, and the shared model lock; Qwen4Session binds a request table and
// owns its nonpaged recurrent, PLE, QSPARSE selection, and MTP state.
// Qwen4Runtime is the single-request engine.Runtime wrapper, while plan
// builders, MTP policy, and snapshot codecs stay package-local.
package qwen4exp
