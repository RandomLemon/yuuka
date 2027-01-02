//go:build hip && linux

package route

import (
	hiproute "github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// ErrUnsupported reports a capability limit in a forced route request.
var ErrUnsupported = hiproute.ErrUnsupported

// Quantization capability vocabulary re-exported from backend/hip/route.
type QuantTraits = hiproute.QuantTraits
type DecodeKind = hiproute.DecodeKind

const (
	DecodeUnsupported = hiproute.DecodeUnsupported
	DecodeDense       = hiproute.DecodeDense
	DecodeQ4          = hiproute.DecodeQ4
	DecodeQ5          = hiproute.DecodeQ5
	DecodeQ8          = hiproute.DecodeQ8
	DecodeKQuant      = hiproute.DecodeKQuant
	DecodeQ2          = hiproute.DecodeQ2
	DecodeIQ4         = hiproute.DecodeIQ4
	DecodeIQCodebook  = hiproute.DecodeIQCodebook
)

// DTypeTraits returns the HIP capability descriptor for dtype.
func DTypeTraits(dtype tensor.DType) QuantTraits { return hiproute.DTypeTraits(dtype) }

// AllQuantTraits returns every known HIP descriptor in ascending DType order.
func AllQuantTraits() []QuantTraits { return hiproute.AllQuantTraits() }

// PackedHC capability vocabulary re-exported from backend/hip/route.
type PackedHCDownCapability = hiproute.PackedHCDownCapability

// PackedHCDownCapabilities returns a copy of the supported packed HC cells.
func PackedHCDownCapabilities() []PackedHCDownCapability {
	return hiproute.PackedHCDownCapabilities()
}

// PackedHCDownSupported reports whether hidden, streams, and lowRank identify a
// supported packed HC down cell.
func PackedHCDownSupported(hidden, streams, lowRank int64) (PackedHCDownCapability, bool) {
	return hiproute.PackedHCDownSupported(hidden, streams, lowRank)
}

// PackedHCDownShapeSupported reports whether nIn/nOut is a supported packed HC
// down shape.
func PackedHCDownShapeSupported(nIn, nOut int64) bool {
	return hiproute.PackedHCDownShapeSupported(nIn, nOut)
}

// Structural plan-field vocabulary re-exported from backend/hip/route.
type GemmPath = hiproute.GemmPath
type F32RouterSchedule = hiproute.F32RouterSchedule
type MMQDirectDecision = hiproute.MMQDirectDecision

const (
	GemmAuto       = hiproute.GemmAuto
	GemmWMMA       = hiproute.GemmWMMA
	GemmMMQ        = hiproute.GemmMMQ
	GemmF16        = hiproute.GemmF16
	GemmF32Native  = hiproute.GemmF32Native
	GemmBF16Native = hiproute.GemmBF16Native
)

const (
	F32ScheduleScalar            = hiproute.F32ScheduleScalar
	F32ScheduleTile64RowFirst    = hiproute.F32ScheduleTile64RowFirst
	F32ScheduleTile64ColumnFirst = hiproute.F32ScheduleTile64ColumnFirst
	F32ScheduleWide104           = hiproute.F32ScheduleWide104
	F32RouterMaxRows             = hiproute.F32RouterMaxRows
	F32RouterWideMinRows         = hiproute.F32RouterWideMinRows
	F32RouterOrderRows           = hiproute.F32RouterOrderRows
	F32RouterAlign               = hiproute.F32RouterAlign
	MaxLMHeadRows                = hiproute.MaxLMHeadRows
	MaxLMHeadWSRows              = hiproute.MaxLMHeadWSRows
	MMQDirectAlign               = hiproute.MMQDirectAlign
)
