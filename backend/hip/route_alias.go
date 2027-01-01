//go:build hip && linux

package hip

import (
	"github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Temporary migration aliases and forwards. Callers switch to the route package
// directly and this file is removed in the follow-up commit.

// DecodeKind aliases route.DecodeKind.
type DecodeKind = route.DecodeKind

// QuantTraits aliases route.QuantTraits.
type QuantTraits = route.QuantTraits

// PrefillPath aliases route.PrefillPath.
type PrefillPath = route.PrefillPath

// MoEPrefillPath aliases route.MoEPrefillPath.
type MoEPrefillPath = route.MoEPrefillPath

// MoEPrefillRoute aliases route.MoEPrefillRoute.
type MoEPrefillRoute = route.MoEPrefillRoute

// DecodeGemvPath aliases route.DecodeGemvPath.
type DecodeGemvPath = route.DecodeGemvPath

// MMQDirectDecision aliases route.MMQDirectDecision.
type MMQDirectDecision = route.MMQDirectDecision

// GemmPath aliases route.GemmPath.
type GemmPath = route.GemmPath

// F32RouterSchedule aliases route.F32RouterSchedule.
type F32RouterSchedule = route.F32RouterSchedule

// Decode kinds.
const (
	f32RouterAlign    = route.F32RouterAlign
	DecodeUnsupported = route.DecodeUnsupported
	DecodeDense       = route.DecodeDense
	DecodeQ4          = route.DecodeQ4
	DecodeQ5          = route.DecodeQ5
	DecodeQ8          = route.DecodeQ8
	DecodeKQuant      = route.DecodeKQuant
	DecodeQ2          = route.DecodeQ2
	DecodeIQ4         = route.DecodeIQ4
	DecodeIQCodebook  = route.DecodeIQCodebook
)

// Prefill paths.
const (
	PrefillBatchedGemv = route.PrefillBatchedGemv
	PrefillWMMA        = route.PrefillWMMA
	PrefillBLAS        = route.PrefillBLAS
	PrefillMMQ         = route.PrefillMMQ
	PrefillStreaming   = route.PrefillStreaming
	PrefillTile        = route.PrefillTile
	PrefillStreamingWS = route.PrefillStreamingWS
	PrefillF16         = route.PrefillF16
)

// MoE prefill paths and routes.
const (
	MoEPrefillF32Grouped          = route.MoEPrefillF32Grouped
	MoEPrefillQ8                  = route.MoEPrefillQ8
	MoEPrefillMMQ                 = route.MoEPrefillMMQ
	MoEPrefillF16                 = route.MoEPrefillF16
	MoEPrefillRouteAuto           = route.MoEPrefillRouteAuto
	MoEPrefillRouteMMQ            = route.MoEPrefillRouteMMQ
	MoEPrefillRouteQ8             = route.MoEPrefillRouteQ8
	MoEPrefillRouteF32            = route.MoEPrefillRouteF32
	MoEPrefillRouteF16            = route.MoEPrefillRouteF16
	MoEF16MinRows                 = route.MoEF16MinRows
	MoEF16Tile                    = route.MoEF16Tile
	MoEPrefillMinRows             = route.MoEPrefillMinRows
	DecodeGemvPerRow              = route.DecodeGemvPerRow
	DecodeGemvStreaming           = route.DecodeGemvStreaming
	DecodeGemvInt8                = route.DecodeGemvInt8
	MMQDirectAlign                = route.MMQDirectAlign
	F32ScheduleScalar             = route.F32ScheduleScalar
	F32ScheduleTile64RowFirst     = route.F32ScheduleTile64RowFirst
	F32ScheduleTile64ColumnFirst  = route.F32ScheduleTile64ColumnFirst
	F32ScheduleWide104            = route.F32ScheduleWide104
	GemmAuto                      = route.GemmAuto
	GemmWMMA                      = route.GemmWMMA
	GemmMMQ                       = route.GemmMMQ
	GemmF16                       = route.GemmF16
	GemmF32Native                 = route.GemmF32Native
	GemmBF16Native                = route.GemmBF16Native
	MaxLMHeadRows                 = route.MaxLMHeadRows
	MaxLMHeadWSRows               = route.MaxLMHeadWSRows
	AttentionPrefillBLASMinPrefix = route.AttentionPrefillBLASMinPrefix
)

// Route selection forwards.
func SelectPrefillPath(dtype tensor.DType, rows, nIn, nOut int64) PrefillPath {
	return route.SelectPrefillPath(dtype, rows, nIn, nOut)
}

func SelectMoEPrefillPath(dtype tensor.DType, rows, used, experts, nIn, nOut int64, forceQ8 bool) (MoEPrefillPath, int64) {
	return route.SelectMoEPrefillPath(dtype, rows, used, experts, nIn, nOut, forceQ8)
}

func SelectMoEPrefillPathTile(dtype tensor.DType, rows, used, experts, nIn, nOut int64, forceQ8 bool, tileJ int64) (MoEPrefillPath, int64) {
	return route.SelectMoEPrefillPathTile(dtype, rows, used, experts, nIn, nOut, forceQ8, tileJ)
}

func SelectMoEPrefillPathForced(routeKind MoEPrefillRoute, dtype tensor.DType, rows, used, experts, nIn, nOut int64) (MoEPrefillPath, int64, error) {
	return route.SelectMoEPrefillPathForced(routeKind, dtype, rows, used, experts, nIn, nOut)
}

func SelectMoEPrefillPathForcedTile(routeKind MoEPrefillRoute, dtype tensor.DType, rows, used, experts, nIn, nOut, tileJ int64) (MoEPrefillPath, int64, error) {
	return route.SelectMoEPrefillPathForcedTile(routeKind, dtype, rows, used, experts, nIn, nOut, tileJ)
}

func MoEF16MinK() int64                   { return route.MoEF16MinK() }
func MoEF16DType(dtype tensor.DType) bool { return route.MoEF16DType(dtype) }
func MoEMMQMinK(dtype tensor.DType) int64 { return route.MoEMMQMinK(dtype) }
func MoEMMQDType(dtype tensor.DType) bool { return route.MoEMMQDType(dtype) }

func SelectLMHeadPath(dtype tensor.DType, rows, nIn, nOut int64) bool {
	return route.SelectLMHeadPath(dtype, rows, nIn, nOut)
}

func SelectLMHeadWSPath(dtype tensor.DType, rows, nIn, nOut int64) bool {
	return route.SelectLMHeadWSPath(dtype, rows, nIn, nOut)
}

func SelectVerifyStreamingPath(dtype tensor.DType, rows, nIn, nOut int64) bool {
	return route.SelectVerifyStreamingPath(dtype, rows, nIn, nOut)
}

func IsInt8DecodeDType(dtype tensor.DType) bool { return route.IsInt8DecodeDType(dtype) }

func SelectDecodeGemvPathWithFloor(dtype tensor.DType, nIn, nOut int64, int8Matvec bool, minOutputs int64) DecodeGemvPath {
	return route.SelectDecodeGemvPathWithFloor(dtype, nIn, nOut, int8Matvec, minOutputs)
}

func SelectGemmPath(dtype tensor.DType) GemmPath { return route.SelectGemmPath(dtype) }
func SelectWideF16Tile(nOut int64) uint32        { return route.SelectWideF16Tile(nOut) }
func SelectWideF16Threads(tile uint32) uint32    { return route.SelectWideF16Threads(tile) }

func SelectF32RouterSchedule(nIn, nOut, rows int64, legacy bool, order int) F32RouterSchedule {
	return route.SelectF32RouterSchedule(nIn, nOut, rows, legacy, order)
}

func SelectDecodeGemvPath(dtype tensor.DType, nIn, nOut int64, int8Matvec bool) DecodeGemvPath {
	return route.SelectDecodeGemvPath(dtype, nIn, nOut, int8Matvec)
}

func MoEF16AutoDType(dtype tensor.DType) bool { return route.MoEF16AutoDType(dtype) }
func MoEF16AutoEligible(gate, down tensor.DType, rows int64) bool {
	return route.MoEF16AutoEligible(gate, down, rows)
}
func DenseF16ShapeEligible(device string, dtype tensor.DType, rows, nIn, nOut int64) bool {
	return route.DenseF16ShapeEligible(device, dtype, rows, nIn, nOut)
}
func SelectMoEMMQDirectAll(dtype tensor.DType, tileJ, rows, hidden, ffn int64) bool {
	return route.SelectMoEMMQDirectAll(dtype, tileJ, rows, hidden, ffn)
}
func MMQDirectShape(dtype tensor.DType, nIn, nOut, rows int64) bool {
	return route.MMQDirectShape(dtype, nIn, nOut, rows)
}
func SelectMMQDirectTileJ(nIn, nOut int64, override uint32) (uint32, error) {
	return route.SelectMMQDirectTileJ(nIn, nOut, override)
}
func SelectMMQDirectSwizzle(dtype tensor.DType, nIn, nOut, rows int64, swizzleOverride uint32) (bool, error) {
	return route.SelectMMQDirectSwizzle(dtype, nIn, nOut, rows, swizzleOverride)
}
func ResolveMMQDirectDecision(dtype tensor.DType, nIn, nOut, rows int64, tileOverride, swizzleOverride uint32) (MMQDirectDecision, error) {
	return route.ResolveMMQDirectDecision(dtype, nIn, nOut, rows, tileOverride, swizzleOverride)
}
func AttentionPrefillSplitCount(rows int64, dtype tensor.DType, first int64, hasScratch bool) int {
	return route.AttentionPrefillSplitCount(rows, dtype, first, hasScratch)
}
func AttentionPrefillWMMAGroups(heads, kvHeads, headDim int64, dtype tensor.DType, allowRatio12 bool) int {
	return route.AttentionPrefillWMMAGroups(heads, kvHeads, headDim, dtype, allowRatio12)
}
func AttentionPrefillWMMASharedBytes(headDim int64) int64 {
	return route.AttentionPrefillWMMASharedBytes(headDim)
}
func AttentionPrefillWMMAEligible(heads, kvHeads, headDim, blockSize int64, dtype tensor.DType, allowRatio12 bool) bool {
	return route.AttentionPrefillWMMAEligible(heads, kvHeads, headDim, blockSize, dtype, allowRatio12)
}
func AttentionPrefillWMMAThresholds(dtype tensor.DType, rows int64) (minRows, minPrefix, q8MinPosition int64) {
	return route.AttentionPrefillWMMAThresholds(dtype, rows)
}
func AttentionPrefillWMMAPreferred(dtype tensor.DType, rows, position int64) bool {
	return route.AttentionPrefillWMMAPreferred(dtype, rows, position)
}
func AttentionPrefillBLASPreferred(minPrefix, position, rows, displacement int64) bool {
	return route.AttentionPrefillBLASPreferred(minPrefix, position, rows, displacement)
}
func DTypeTraits(dtype tensor.DType) QuantTraits { return route.DTypeTraits(dtype) }
func AllQuantTraits() []QuantTraits              { return route.AllQuantTraits() }
