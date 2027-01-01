//go:build hip && linux

package route

import "github.com/yuuka-ai/yuuka/tensor"

// RouteOpClass identifies the operator family a route candidate serves.
type RouteOpClass uint8

const (
	// OpClassDensePrefill is a dense prefill matrix projection.
	OpClassDensePrefill RouteOpClass = iota
	// OpClassDecodeMatvec is a single-row decode matrix-vector projection.
	OpClassDecodeMatvec
	// OpClassLMHead is the streaming output projection.
	OpClassLMHead
	// OpClassMoEExperts is a routed-expert projection.
	OpClassMoEExperts
	// OpClassMoEShared is the shared-expert projection.
	OpClassMoEShared
)

// String returns the diagnostic name of an operator class.
func (c RouteOpClass) String() string {
	switch c {
	case OpClassDensePrefill:
		return "dense-prefill"
	case OpClassDecodeMatvec:
		return "decode-matvec"
	case OpClassLMHead:
		return "lm-head"
	case OpClassMoEExperts:
		return "moe-experts"
	case OpClassMoEShared:
		return "moe-shared"
	default:
		return "unknown"
	}
}

// NumericalClass marks the numerical contract of a route. Exact routes keep
// the tier-1/parity arithmetic; fast routes meet the diverse-criteria gate.
type NumericalClass uint8

const (
	// NumericalExact keeps the reference/parity arithmetic of its family.
	NumericalExact NumericalClass = iota
	// NumericalFast is a measured tier-2 route that drifts from the reference.
	NumericalFast
)

// String returns the diagnostic name of a numerical class.
func (n NumericalClass) String() string {
	if n == NumericalFast {
		return "fast"
	}
	return "exact"
}

// RouteShape is the concrete shape a route candidate is queried for.
type RouteShape struct {
	Rows, K, N int64
}

// RouteCandidate is one plan-level route for an operator class and dtype.
// Exactly one of Path, Decode, and MoE is meaningful for the class.
type RouteCandidate struct {
	Class      RouteOpClass
	Device     string
	Numerical  NumericalClass
	Portable   bool
	Path       PrefillPath
	Decode     DecodeGemvPath
	MoE        MoEPrefillPath
	FallbackOf string
}

// densePrefillCandidates returns the ordered dense prefill routes for a dtype
// and shape. The first entry is the selected route; the portable route follows
// a fast table match so a rejected fast arm never drops the fallback.
func densePrefillCandidates(device string, dtype tensor.DType, shape RouteShape, fast bool) []RouteCandidate {
	traits := DTypeTraits(dtype)
	if !traits.HIPDense {
		return nil
	}
	var out []RouteCandidate
	if fast && DenseF16ShapeEligible(device, dtype, shape.Rows, shape.K, shape.N) {
		out = append(out, RouteCandidate{
			Class: OpClassDensePrefill, Device: device, Numerical: NumericalFast, Path: PrefillF16,
		})
	}
	portable := portableDensePrefillPath(dtype, shape)
	candidate := RouteCandidate{
		Class: OpClassDensePrefill, Device: "portable", Numerical: numericalClassOfPrefill(portable),
		Portable: true, Path: portable,
	}
	if len(out) != 0 {
		candidate.FallbackOf = "gfx1151-table"
	}
	out = append(out, candidate)
	return out
}

// portableDensePrefillPath is the portable shape fallback used when no device
// table cell matches.
func portableDensePrefillPath(dtype tensor.DType, shape RouteShape) PrefillPath {
	return SelectPrefillPath(dtype, shape.Rows, shape.K, shape.N)
}

func numericalClassOfPrefill(path PrefillPath) NumericalClass {
	switch path {
	case PrefillStreaming, PrefillStreamingWS, PrefillBatchedGemv:
		return NumericalExact
	default:
		return NumericalFast
	}
}

// decodeCandidates returns the decode matvec routes a dtype supports.
func decodeCandidates(device string, dtype tensor.DType, shape RouteShape) []RouteCandidate {
	traits := DTypeTraits(dtype)
	if !traits.HIPDense {
		return nil
	}
	path := SelectDecodeGemvPath(dtype, shape.K, shape.N, false)
	out := []RouteCandidate{{
		Class: OpClassDecodeMatvec, Device: device, Numerical: NumericalFast,
		Decode: path,
	}}
	if traits.Int8Matvec {
		out = append(out, RouteCandidate{
			Class: OpClassDecodeMatvec, Device: device, Numerical: NumericalFast,
			Decode: DecodeGemvInt8, FallbackOf: path.String(),
		})
	}
	out = append(out, RouteCandidate{
		Class: OpClassDecodeMatvec, Device: "portable", Numerical: NumericalExact,
		Portable: true, Decode: DecodeGemvPerRow,
	})
	return out
}

// lmHeadCandidates returns the streaming LM head route and its batched fallback.
func lmHeadCandidates(device string, dtype tensor.DType, shape RouteShape) []RouteCandidate {
	traits := DTypeTraits(dtype)
	if !traits.HIPDense {
		return nil
	}
	path := PrefillBatchedGemv
	if SelectLMHeadPath(dtype, shape.Rows, shape.K, shape.N) {
		path = PrefillStreaming
	} else if SelectLMHeadWSPath(dtype, shape.Rows, shape.K, shape.N) {
		path = PrefillStreamingWS
	}
	return []RouteCandidate{
		{Class: OpClassLMHead, Device: device, Numerical: NumericalExact, Path: path},
		{Class: OpClassLMHead, Device: "portable", Numerical: NumericalExact, Portable: true, Path: PrefillBatchedGemv},
	}
}

// moeCandidates returns the routed-expert routes a dtype supports for a shape.
func moeCandidates(device string, dtype tensor.DType, shape RouteShape, experts, used int64) []RouteCandidate {
	traits := DTypeTraits(dtype)
	if !traits.HIPMoE {
		return nil
	}
	var out []RouteCandidate
	// A candidate is listed when the dtype capability and the route alignment
	// admit it; the measured selector still owns the default ordering.
	if device == "gfx1151" && traits.F16Expert && shape.Rows >= MoEF16MinRows &&
		shape.K%traits.MoEF16KAlign == 0 && shape.N%traits.MoEF16NAlign == 0 {
		out = append(out, RouteCandidate{
			Class: OpClassMoEExperts, Device: device, Numerical: NumericalFast,
			MoE: MoEPrefillF16,
		})
	}
	if traits.MoEInt8Digits && shape.K%traits.MoEMMQKAlign == 0 && shape.N%traits.MoEMMQNAlign == 0 {
		out = append(out, RouteCandidate{
			Class: OpClassMoEExperts, Device: device, Numerical: NumericalFast,
			MoE: MoEPrefillMMQ,
		})
	}
	if traits.MoEDP4A && shape.K%traits.MoEDP4AKAlign == 0 && shape.N%traits.MoEDP4ANAlign == 0 {
		out = append(out, RouteCandidate{
			Class: OpClassMoEExperts, Device: device, Numerical: NumericalFast,
			MoE: MoEPrefillQ8,
		})
	}
	out = append(out, RouteCandidate{
		Class: OpClassMoEExperts, Device: "portable", Numerical: NumericalExact,
		Portable: true, MoE: MoEPrefillF32Grouped,
	})
	return out
}

// RouteCandidates returns every candidate route for an operator class, device,
// dtype, and shape. The table-driven coverage test calls it for every
// supported (dtype, class) pair.
func RouteCandidates(class RouteOpClass, device string, dtype tensor.DType, shape RouteShape, experts, used int64) []RouteCandidate {
	switch class {
	case OpClassDensePrefill, OpClassMoEShared:
		candidates := densePrefillCandidates(device, dtype, shape, device != "portable")
		for i := range candidates {
			candidates[i].Class = class
		}
		return candidates
	case OpClassDecodeMatvec:
		return decodeCandidates(device, dtype, shape)
	case OpClassLMHead:
		return lmHeadCandidates(device, dtype, shape)
	case OpClassMoEExperts:
		return moeCandidates(device, dtype, shape, experts, used)
	default:
		return nil
	}
}
