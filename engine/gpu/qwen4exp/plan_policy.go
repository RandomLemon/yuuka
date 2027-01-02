//go:build hip && linux

package qwen4exp

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// addGemmResolvedAt appends a GEMM after resolving the implementation path and
// the F32 router kernel form from the measured route policy. The backend keeps
// only structural plan validation and the alignment fallback.
func (m *Qwen4Model) addGemmResolvedAt(p *hip.Plan, w *hip.Buffer, wOff uint64,
	x *hip.Buffer, xOff uint64, out *hip.Buffer, outOff uint64,
	nIn, nOut, rows int64, dtype tensor.DType, flags uint32, routerOrder int) error {
	path := route.SelectGemmPath(dtype)
	if routerOrder < 0 || routerOrder > 2 {
		return fmt.Errorf("gpu: invalid F32 router order %d (want 0..2)", routerOrder)
	}
	var schedule route.F32RouterSchedule
	if path == route.GemmF32Native {
		schedule = route.SelectF32RouterSchedule(nIn, nOut, rows,
			flags&hip.GemmFlagRouterLegacy != 0, routerOrder)
	} else if routerOrder != 0 {
		return fmt.Errorf("gpu: F32 router order %d requires the native F32 path", routerOrder)
	}
	return p.AddGemmPathFlagsScheduleAt(w, wOff, x, xOff, out, outOff,
		nIn, nOut, rows, dtype, path, flags, schedule)
}

// qwen4MMQDecision resolves the measured direct-route decision for one int8
// MMQ prefill GEMM.
func qwen4MMQDecision(dtype tensor.DType, nIn, nOut, rows int64,
	tileOverride, swizzleOverride uint32) (route.MMQDirectDecision, error) {
	return route.ResolveMMQDirectDecision(dtype, nIn, nOut, rows, tileOverride, swizzleOverride)
}

// qwen4MoEDirectAll resolves the non-fused MMQ gate/up direct-all schedule
// from the planner tuning selector and the measured shape table.
func (m *Qwen4Model) qwen4MoEDirectAll(dtype tensor.DType, tileJ, rows, hidden, ffn int64) (bool, error) {
	switch m.opts.Tuning.MoE.DirectAllSchedule {
	case 0:
		return route.SelectMoEMMQDirectAll(dtype, tileJ, rows, hidden, ffn), nil
	case 1:
		return true, nil
	case 2:
		return false, nil
	default:
		return false, fmt.Errorf("gpu: MoEMMQDirectAllSchedule must be 0, 1, or 2, got %d",
			m.opts.Tuning.MoE.DirectAllSchedule)
	}
}

// qwen4ResolvedDenseTileThreads resolves the wide F16 dense channel tile and
// wave layout, honoring the tuning overrides and otherwise selecting the
// measured pair for the output width.
func (m *Qwen4Model) qwen4ResolvedDenseTileThreads(nOut int64) (uint32, uint32) {
	tile := m.qwen4DenseChannelTile()
	if tile == 0 {
		tile = route.SelectWideF16Tile(nOut)
	}
	threads := m.qwen4DenseThreads()
	if threads == 0 {
		threads = route.SelectWideF16Threads(tile)
	}
	return tile, threads
}
