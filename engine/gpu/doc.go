//go:build hip && linux

// Package gpu executes the Qwen3.5 and Qwen3.8-Flash-Next models on the HIP
// backend. A shared model owns device weights, activations, and KV pools; each
// request owns a block table and its nonpaged recurrent or sparse-attention
// state. Plans are built once and replayed for prefill and decode, optionally
// through a captured HIP graph.
//
// Model and Qwen4Model are the shared owners. Runtime and Qwen4Runtime are the
// single-request compatibility wrappers used by the CLI, while Model.NewSession
// and Qwen4Model.NewSession serve the continuous-batching backend. The Qwen3.5
// path executes dense GQA and gated delta-net layers; the Qwen3.8-Flash-Next
// path adds hyper-connections, per-layer embeddings, 8:1 sparse QSA, routed
// experts with a shared expert, and the MTP draft head.
package gpu
