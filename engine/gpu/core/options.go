//go:build hip && linux

package core

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/tensor"
)

// DefaultKVType is the full-attention KV pool storage used when
// Options.KVTypeSet is false.
const DefaultKVType = tensor.F16

// Default prefill and speculative row limits shared by the model planners.
const (
	// DefaultPrefillChunk is the default prompt chunk when Options leaves it 0.
	DefaultPrefillChunk = 512
	// MaxSpecDraft bounds the all-logits speculative verification rows.
	MaxSpecDraft = 16
	// MaxPrefillChunk is the largest generic qwen35 prefill submission admitted
	// before clamping. qwen4exp keeps its own measurement ceiling.
	MaxPrefillChunk = 4096
)

// Options configures the device geometry, KV pool, graph replay, and the
// route overrides that both model paths read. Model-specific options live in
// qwen35.Qwen35Options and qwen4exp.Qwen4ExpOptions; passing the wrong set is
// a compile error.
type Options struct {
	Blocks       int
	BlockSize    int
	PrefillChunk int

	// EnableGraph lets the session capture the decode plan into a HIP Graph
	// after GraphMinSteps steps and replay it; serving.md owns the contract.
	// The CLI and server default to direct decode. Replay is measured on the
	// reduced decode plan.
	EnableGraph   bool
	GraphMinSteps int

	// KVType selects the full-attention KV pool storage when KVTypeSet is true.
	// An unset selector uses DefaultKVType; tensor.F32 is the zero value, so it
	// must set KVTypeSet to request the reference format explicitly.
	KVType tensor.DType

	// KVTypeSet distinguishes an explicit KVType from an unset selector.
	KVTypeSet bool

	// ForceDecodeGemv keeps the per-row GEMV for every decode matvec, including
	// the output projection, where SelectDecodeGemvPath selects the streaming
	// kernel. It exists so a differential test can compare the two families on
	// identical plan inputs; production sessions leave it false.
	ForceDecodeGemv bool

	// ForceMoEQ8 keeps the grouped Q8_1 dp4a route for the routed-expert prefill
	// where SelectMoEPrefillPath would take the int8 WMMA route. It exists so the
	// two routes can be compared on identical plan inputs; production sessions
	// leave it false, and the int8 WMMA route is the measured default for the
	// shapes it serves (docs/kernels.md, docs/benchmarks/qwen3.6_35b_a3b.md).
	ForceMoEQ8 bool

	// LegacyDeltaNet builds the recurrent layer from the separate CONV1D,
	// L2NORM, GDN, and GATED_RMSNORM operations instead of the fused
	// CONV_L2NORM and RECURRENT_TOKEN pair, which is the selected path. It
	// exists so a differential test can compare the two plans on identical
	// inputs and so the unfused arithmetic stays reachable when a fused kernel
	// is suspect; production sessions leave it false.
	LegacyDeltaNet bool

	// NoPairFusion keeps two projections that share an activation row as two
	// launches instead of the fused pair that forms both dots over one traversal,
	// which is the default. With the SwiGLU epilogue it also restores the
	// separate SILU_MUL.
	NoPairFusion bool
}

// GraphMode is the tri-state per-session HIP Graph capture policy.
type GraphMode int

const (
	// GraphModeInherit resolves EnableGraph || model-level EnableGraph.
	GraphModeInherit GraphMode = iota
	// GraphModeForceOn enables graph capture regardless of model/session bools.
	GraphModeForceOn
	// GraphModeForceOff disables graph capture even if model EnableGraph is true.
	GraphModeForceOff
)

// SessionOptions configures one request execution state.
type SessionOptions struct {
	// Capacity is the number of token positions reserved by the block table.
	// Zero uses every position mapped by the table.
	Capacity int
	// EnableGraph is the legacy boolean graph request. Prefer GraphMode: when
	// GraphMode is GraphModeInherit, effective graph is EnableGraph || model
	// graph option; set GraphModeForceOff to explicitly override a model-wide
	// EnableGraph=true. Deprecated: use GraphMode for new callers.
	EnableGraph bool
	// GraphMode selects inherit / force-on / force-off graph capture for this
	// session. The zero value GraphModeInherit preserves EnableGraph semantics.
	GraphMode     GraphMode
	GraphMinSteps int
	// Trace allocates per-layer hidden-state buffers for ForwardTrace.
	Trace bool
	// TraceQSASelection allocates a per-layer buffer that copies each sparse
	// layer's selected KV block list, so the four-row union ratio can be
	// measured. It is a diagnostic switch and is off by default.
	TraceQSASelection bool
}

// ResolveSessionGraphMode applies the tri-state session graph policy to the
// model-level EnableGraph boolean.
func ResolveSessionGraphMode(modelGraph bool, opts SessionOptions) (bool, error) {
	switch opts.GraphMode {
	case GraphModeInherit:
		return opts.EnableGraph || modelGraph, nil
	case GraphModeForceOn:
		return true, nil
	case GraphModeForceOff:
		return false, nil
	default:
		return false, fmt.Errorf("gpu: invalid SessionOptions.GraphMode %d", int(opts.GraphMode))
	}
}
