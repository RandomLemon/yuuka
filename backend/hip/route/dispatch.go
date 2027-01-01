//go:build hip && linux

// Package route owns the measured HIP route-selection policy and the
// quantization trait tables consumed by the Go planners.
//
// It contains no device handles, performs no I/O, and has no cgo dependency,
// so policy changes that follow benchmark measurements stay separate from the
// backend ABI.
package route

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/tensor"
)

// PrefillPath is the selected prefill matmul implementation.
type PrefillPath int

const (
	// PrefillBatchedGemv reuses each weight element across a small batch.
	PrefillBatchedGemv PrefillPath = iota
	// PrefillWMMA is the custom rocWMMA GEMM with FP32 activations.
	PrefillWMMA
	// PrefillBLAS uses rocBLAS with matching F16 or BF16 operands.
	PrefillBLAS
	// PrefillMMQ is the int8 MMQ route: Q8_1 activations, int8-decoded
	// K-quant weights, exact int32 accumulation, and FP32 weight scales.
	PrefillMMQ
	// PrefillStreaming streams packed weights across a small FP32 row block.
	PrefillStreaming
	// PrefillTile selects the FP32-activation AUTO kernel for narrow BF16 weights.
	PrefillTile
	// PrefillStreamingWS is the weight-staged multi-row streaming form. It
	// decodes each K step of a wave's channels once for the whole submission
	// and stays bitwise equal to the 16-row streaming tile.
	PrefillStreamingWS
	// PrefillF16 is the prefill-only wide F16 WMMA route: Q8_0, BF16, F16,
	// Q4_K, Q5_K, Q6_K, or IQ4_XS weights are decoded to F16 in shared memory
	// and dotted with F16 WMMA over a 128-channel by 128-token tile with FP32
	// accumulation. It needs
	// gfx1151, at least 128 rows, K%64 == 0, and N%128 == 0; every other shape
	// keeps the measured route.
	PrefillF16
)

// String returns the diagnostic name of a prefill path.
func (p PrefillPath) String() string {
	switch p {
	case PrefillBatchedGemv:
		return "batched-gemv"
	case PrefillWMMA:
		return "wmma"
	case PrefillBLAS:
		return "rocblas"
	case PrefillMMQ:
		return "mmq"
	case PrefillStreaming:
		return "streaming"
	case PrefillTile:
		return "tile"
	case PrefillStreamingWS:
		return "streaming-ws"
	case PrefillF16:
		return "f16-wide"
	default:
		return "unknown"
	}
}

// SelectPrefillPath returns the measured route for a dtype, row count and
// shape. Small K-quant row blocks can use FP32 streaming. Wider blocks
// retain FP16-operand WMMA until the Q8_1 MMQ threshold at 64 rows.
// F16 weights also use rocBLAS for the shape classes measured in
// docs/benchmarks/qwen3.5_4b.md.
func SelectPrefillPath(dtype tensor.DType, rows, nIn, nOut int64) PrefillPath {
	if rows <= 0 {
		return PrefillBatchedGemv
	}
	if dtype == tensor.F16 {
		if rows < 4 {
			return PrefillBatchedGemv
		}
		if nIn > nOut {
			if rows <= 64 {
				return PrefillBLAS
			}
			return PrefillWMMA
		}
		// Wide F16 projections keep batched GEMV below M=8: WMMA is 17%
		// slower at 2560->9216 and only within noise at 2560->8192.
		if rows < 8 {
			return PrefillBatchedGemv
		}
		if rows >= 128 {
			return PrefillBLAS
		}
		return PrefillWMMA
	}
	switch {
	case DTypeTraits(dtype).Int8Digits && DTypeTraits(dtype).Decode == DecodeKQuant:
		if SelectLMHeadPath(dtype, rows, nIn, nOut) {
			return PrefillStreaming
		}
		if nIn%DTypeTraits(dtype).MMQKAlign == 0 && nOut >= 64 && rows >= 64 {
			return PrefillMMQ
		}
	}
	if rows < 4 || (nIn > nOut && rows < 8) {
		return PrefillBatchedGemv
	}
	return PrefillWMMA
}

// MoEPrefillPath is the selected routed-expert prefill implementation.
type MoEPrefillPath int

const (
	// MoEPrefillF32Grouped is the grouped kernel over FP32 activations. It
	// serves every dtype the MoE kernels decode but pays the scalar decode and
	// dot per weight value, so it is the fallback for shapes the quantized
	// routes do not cover.
	MoEPrefillF32Grouped MoEPrefillPath = iota
	// MoEPrefillQ8 is the grouped Q8_1 dp4a route. It serves the IQ codebooks
	// and the shapes whose K or output width does not fit the WMMA tile.
	MoEPrefillQ8
	// MoEPrefillMMQ is the grouped int8 WMMA route: the same Q8_1 activation
	// tile dotted by 16x16x16 int8 WMMA over an assignment tile of TileJ rows,
	// so one decoded weight tile serves the whole assignment tile. It decodes
	// the K-quants and the IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S codebooks.
	MoEPrefillMMQ
	// MoEPrefillF16 is the grouped F16 WMMA route: packed Q4_K/Q5_K/Q6_K and
	// Q8_0 expert weights are decoded to F16 once per K32 stage, kept in
	// registers across a 128-assignment tile, and dotted with 16x16x16 F16
	// WMMA. The activation tile is an F16 copy of the layer input (gate/up) or
	// the F16 SwiGLU rows (down). It writes the SwiGLU product directly, so the
	// route skips the separate Q8_1 quantization pass.
	MoEPrefillF16
)

// String returns the diagnostic name of a MoE prefill path.
func (p MoEPrefillPath) String() string {
	switch p {
	case MoEPrefillF32Grouped:
		return "fp32-grouped"
	case MoEPrefillQ8:
		return "q8-dp4a"
	case MoEPrefillMMQ:
		return "mmq"
	case MoEPrefillF16:
		return "f16"
	default:
		return "unknown"
	}
}

// SelectMoEPrefillPath returns the routed-expert prefill route and, for the
// int8 WMMA route, its assignment tile width.
//
// The int8 WMMA route serves the K-quant and the IQ expert dtypes, including
// IQ2_XS; IQ1_M stays on the FP32 grouped route because its per-run delta does
// not fit the int8 digit form. It applies when every weight row satisfies
// MoEMMQMinK and the output width fills the 128-channel tile; its assignment
// tile width comes from the measured table in moeAssignmentTile. Both quantized
// routes require at least MoEPrefillMinRows rows: below that the Q8_1 activation pass and the grouped
// tile cost more than they save, which is also why the one-row FFN of the last
// prefill chunk stays on the FP32 grouped route. Everything else falls back to
// the Q8_1 dp4a route for the IQ codebooks and to the FP32 grouped route
// otherwise. These are plan-build-time decisions; the measured stage times that
// motivate them are in docs/benchmarks/qwen3.5_4b.md and
// docs/benchmarks/qwen3.6_35b_a3b.md.
//
// forceQ8 keeps the Q8_1 dp4a route for the routed experts (Options.ForceMoEQ8).
// It exists so the two routes can be compared on identical plan inputs and does
// not change what a production session runs.
func SelectMoEPrefillPath(dtype tensor.DType, rows, used, experts, nIn, nOut int64, forceQ8 bool) (MoEPrefillPath, int64) {
	return SelectMoEPrefillPathTile(dtype, rows, used, experts, nIn, nOut, forceQ8, 0)
}

// SelectMoEPrefillPathTile is SelectMoEPrefillPath with an optional explicit
// assignment tileJ for the MMQ route (0 uses the measured moeAssignmentTile
// table; non-zero tileJ is passed by model planners instead of overriding a
// backend-returned tile after selection).
func SelectMoEPrefillPathTile(dtype tensor.DType, rows, used, experts, nIn, nOut int64, forceQ8 bool, tileJ int64) (MoEPrefillPath, int64) {
	if rows <= 0 || used <= 0 || experts <= 0 || nIn <= 0 || nOut <= 0 {
		return MoEPrefillF32Grouped, 0
	}
	if rows < MoEPrefillMinRows {
		return MoEPrefillF32Grouped, 0
	}
	if !forceQ8 && MoEMMQDType(dtype) && nIn%MoEMMQMinK(dtype) == 0 &&
		nOut%DTypeTraits(dtype).MoEMMQNAlign == 0 {
		if tileJ != 0 {
			return MoEPrefillMMQ, tileJ
		}
		return MoEPrefillMMQ, moeAssignmentTile(rows, experts, used)
	}
	if trait := DTypeTraits(dtype); trait.MoEDP4A &&
		nIn%trait.MoEDP4AKAlign == 0 && nOut%trait.MoEDP4ANAlign == 0 {
		return MoEPrefillQ8, 0
	}
	return MoEPrefillF32Grouped, 0
}

// MoEPrefillRoute forces one routed-expert prefill route for benchmark and
// differential runs. Auto keeps the measured dispatch; every other value is
// explicit, and a value the dtype or shape does not support is a plan-build
// error instead of a silent fallback. The route is a measurement-only option:
// production sessions leave it at Auto.
type MoEPrefillRoute int

const (
	// MoEPrefillRouteAuto keeps the measured routed-expert dispatch.
	MoEPrefillRouteAuto MoEPrefillRoute = iota
	// MoEPrefillRouteMMQ forces the grouped int8 WMMA route.
	MoEPrefillRouteMMQ
	// MoEPrefillRouteQ8 forces the grouped Q8_1 dp4a route.
	MoEPrefillRouteQ8
	// MoEPrefillRouteF32 forces the FP32 grouped route.
	MoEPrefillRouteF32
	// MoEPrefillRouteF16 forces the prefill-only F16 WMMA route. It decodes the
	// K-quants and Q8_0 and requires at least MoEF16MinRows rows.
	MoEPrefillRouteF16
)

// String returns the diagnostic name of a routed-expert route override.
func (r MoEPrefillRoute) String() string {
	switch r {
	case MoEPrefillRouteAuto:
		return "auto"
	case MoEPrefillRouteMMQ:
		return "mmq"
	case MoEPrefillRouteQ8:
		return "q8"
	case MoEPrefillRouteF32:
		return "fp32-grouped"
	case MoEPrefillRouteF16:
		return "f16"
	default:
		return "unknown"
	}
}

// SelectMoEPrefillPathForced returns the routed-expert path and assignment
// tile for one explicit route. Auto delegates to SelectMoEPrefillPath with the
// measured dispatch. A forced route validates the dtype, row floor, and K/N
// alignment; unsupported combinations return an error so an A/B run cannot
// silently profile a different route.
func SelectMoEPrefillPathForced(route MoEPrefillRoute, dtype tensor.DType,
	rows, used, experts, nIn, nOut int64) (MoEPrefillPath, int64, error) {
	return SelectMoEPrefillPathForcedTile(route, dtype, rows, used, experts, nIn, nOut, 0)
}

// SelectMoEPrefillPathForcedTile is SelectMoEPrefillPathForced with an explicit
// assignment tileJ passed for the MMQ route (0 uses moeAssignmentTile).
func SelectMoEPrefillPathForcedTile(route MoEPrefillRoute, dtype tensor.DType,
	rows, used, experts, nIn, nOut, tileJ int64) (MoEPrefillPath, int64, error) {
	if route == MoEPrefillRouteAuto {
		path, tile := SelectMoEPrefillPathTile(dtype, rows, used, experts, nIn, nOut, false, tileJ)
		return path, tile, nil
	}
	if rows <= 0 || used <= 0 || experts <= 0 || nIn <= 0 || nOut <= 0 {
		return 0, 0, fmt.Errorf("invalid expert shape rows=%d used=%d experts=%d nIn=%d nOut=%d",
			rows, used, experts, nIn, nOut)
	}
	// The FP32 grouped route is the fallback for every shape, including the
	// one-row final FFN, so it has no quantized row floor.
	if route == MoEPrefillRouteF32 {
		return MoEPrefillF32Grouped, 0, nil
	}
	if rows < MoEPrefillMinRows {
		return 0, 0, fmt.Errorf("route %s needs at least %d rows, got %d",
			route, MoEPrefillMinRows, rows)
	}
	switch route {
	case MoEPrefillRouteMMQ:
		if !MoEMMQDType(dtype) {
			return 0, 0, fmt.Errorf("%w: route mmq does not decode dtype %v", ErrUnsupported, dtype)
		}
		if nIn%MoEMMQMinK(dtype) != 0 || nOut%DTypeTraits(dtype).MoEMMQNAlign != 0 {
			return 0, 0, fmt.Errorf("route mmq needs K%%%d and N%%%d == 0, got %d->%d",
				MoEMMQMinK(dtype), DTypeTraits(dtype).MoEMMQNAlign, nIn, nOut)
		}
		if tileJ != 0 {
			return MoEPrefillMMQ, tileJ, nil
		}
		return MoEPrefillMMQ, moeAssignmentTile(rows, experts, used), nil
	case MoEPrefillRouteQ8:
		trait := DTypeTraits(dtype)
		if !trait.MoEDP4A {
			return 0, 0, fmt.Errorf("%w: route q8 does not decode dtype %v", ErrUnsupported, dtype)
		}
		if nIn%trait.MoEDP4AKAlign != 0 || nOut%trait.MoEDP4ANAlign != 0 {
			return 0, 0, fmt.Errorf("route q8 needs K%%%d and N%%%d == 0, got %d->%d",
				trait.MoEDP4AKAlign, trait.MoEDP4ANAlign, nIn, nOut)
		}
		return MoEPrefillQ8, 0, nil
	case MoEPrefillRouteF16:
		if !MoEF16DType(dtype) {
			return 0, 0, fmt.Errorf("%w: route f16 does not decode dtype %v", ErrUnsupported, dtype)
		}
		if rows < MoEF16MinRows {
			return 0, 0, fmt.Errorf("route f16 needs at least %d rows, got %d",
				MoEF16MinRows, rows)
		}
		trait := DTypeTraits(dtype)
		if nIn%trait.MoEF16KAlign != 0 || nOut%trait.MoEF16NAlign != 0 {
			return 0, 0, fmt.Errorf("route f16 needs K%%%d and N%%%d == 0, got %d->%d",
				trait.MoEF16KAlign, trait.MoEF16NAlign, nIn, nOut)
		}
		return MoEPrefillF16, MoEF16Tile, nil
	default:
		return 0, 0, fmt.Errorf("unknown expert route %d", route)
	}
}

// MoEF16MinRows is the smallest chunk the F16 expert route serves. The route
// decodes a whole expert K stage into registers, so it needs enough assignments
// to amortize the decode; the measured cell starts at the fast-prefill minimum
// of 128 rows.
const MoEF16MinRows = 128

// MoEF16Tile is the assignment tile width of the F16 expert route.
const MoEF16Tile = 128

// MoEF16MinK returns the input alignment of the F16 expert route. The decode
// stage is 32 values wide and every quantization block is 256 values, so K must
// be a multiple of 256.
func MoEF16MinK() int64 { return 256 }

// MoEF16DType reports whether the F16 expert route decodes a weight dtype.
func MoEF16DType(dtype tensor.DType) bool {
	return DTypeTraits(dtype).F16Expert
}

// MoEMMQMinK returns the input alignment for a supported int8 WMMA expert dtype.
func MoEMMQMinK(dtype tensor.DType) int64 {
	if trait := DTypeTraits(dtype); trait.MoEMMQKAlign > 0 {
		return trait.MoEMMQKAlign
	}
	return 256
}

// MoEMMQDType reports whether the int8 WMMA expert route decodes a weight
// dtype: the K-quants through the shared MMQ tile staging and the IQ codebooks
// through its IQ span decoder. The shape rules are separate; see
// SelectMoEPrefillPath.
func MoEMMQDType(dtype tensor.DType) bool {
	return DTypeTraits(dtype).MoEInt8Digits
}

// MoEPrefillMinRows is the smallest chunk either quantized expert route serves.
// Below it the 16-row assignment tile and the Q8_1 activation pass waste more
// work than they save, and the FP32 grouped route is the measured choice.
const MoEPrefillMinRows = 16

// moeTileTable is the measured assignment-tile table of the int8 WMMA expert
// route: a chunk of at least minRows rows stages tileJ assignments per weight
// pass. Each entry is the smallest width that won its row class in the sweep of
// docs/benchmarks/qwen3.6_35b_a3b.md at the qwen35moe shape (256 experts, top-8,
// hidden 2048, expert FFN 512, IQ2_XXS gate/up): 16 through 384 rows, 32 from
// 512 to 2048, and 64 from 4096. A wider tile than the bucket mean needs costs
// one weight pass per expert, which is cheap; a tile narrower than the bucket
// costs one more pass, which is not, so the table sits at the measured size
// rather than at the bucket mean.
var moeTileTable = [...]struct {
	minRows int64
	tileJ   int64
}{
	{1, 16},
	{512, 32},
	{4096, 64},
}

// moeAssignmentTile returns the measured assignment tile for a chunk of rows.
// The compact 512-expert, top-10 sweep uses 2560/640 projections and mixed
// IQ3_XXS/IQ4_NL and IQ4_XS/Q2_0 weights on gfx1151. See
// docs/benchmarks/qwen3.8_flash_next_iq3_s.md for the two measured crossovers.
func moeAssignmentTile(rows, experts, used int64) int64 {
	if experts == 512 && used == 10 {
		switch {
		case rows >= 2048:
			return 64
		case rows >= 1024:
			return 32
		default:
			return 16
		}
	}
	tileJ := moeTileTable[0].tileJ
	for _, entry := range moeTileTable {
		if rows >= entry.minRows {
			tileJ = entry.tileJ
		}
	}
	return tileJ
}

// SelectLMHeadPath reports whether the streaming LM head kernel is selected for
// an output projection. The kernel serves 1..16 rows and streams every packed
// weight row once, which is what makes both output tails bandwidth bound
// instead of latency bound; it is measured against the per-row GEMV in
// docs/benchmarks/qwen3.5_4b.md. The prefill tail and the decode tail use it directly, and
// SelectDecodeGemvPath uses it for the whole decode matvec family; any shape it
// does not cover keeps the per-row GEMV, which stays the documented fallback
// rather than a silent substitution.
func SelectLMHeadPath(dtype tensor.DType, rows, nIn, nOut int64) bool {
	return rows > 0 && rows <= MaxLMHeadRows && nIn > 0 &&
		nOut >= lmHeadMinOutputsFor(dtype) && nIn%streamWidthAlignment(dtype) == 0 && DTypeTraits(dtype).HIPDense
}

// lmHeadWSMinOutputs is the measured output-width floor of the weight-staged
// streaming form, and lmHeadWSMaxOutputs its measured ceiling: the 32-row tile
// beats the row-blocked route at 512 rows for every tested dtype at 8192->2048,
// 512->2048, and 2048->512, is level at 4096->4096, and loses at 2048->8192 and
// 2048->12288 for the quantized dtypes. The sweep table is in
// docs/benchmarks/qwen4_35b_a3b.md.
const (
	lmHeadWSMinOutputs = 64
	lmHeadWSMaxOutputs = 2048
)

// SelectLMHeadWSPath reports whether the weight-staged multi-row streaming
// kernel is selected for a projection of more than 16 rows. It requires the
// 16-row route to be the streaming head as well, because the kernel reproduces
// that arithmetic bitwise and the batched GEMV fallback does not share it, and
// the output width to be inside the measured window of the sweep.
func SelectLMHeadWSPath(dtype tensor.DType, rows, nIn, nOut int64) bool {
	return rows > MaxLMHeadRows && rows <= MaxLMHeadWSRows && nIn > 0 &&
		nOut >= lmHeadWSMinOutputs && nOut <= lmHeadWSMaxOutputs &&
		nIn%streamWidthAlignment(dtype) == 0 && DTypeTraits(dtype).HIPDense &&
		SelectLMHeadPath(dtype, MaxLMHeadRows, nIn, nOut)
}

// SelectVerifyStreamingPath reports whether a small speculative-verify row
// block may use the packed-span multi-row streaming matvec for one dense
// projection. The single-row decode path keeps its own output-width floor; this
// predicate serves rows 2..MaxLMHeadRows for any dense projection whose input
// width satisfies the streaming alignment, so narrow projections that would
// otherwise take the scalar batched GEMV use the shared packed-span mapping.
func SelectVerifyStreamingPath(dtype tensor.DType, rows, nIn, nOut int64) bool {
	return rows >= 2 && rows <= MaxLMHeadRows && nIn > 0 && nOut > 0 &&
		nIn%streamWidthAlignment(dtype) == 0 && DTypeTraits(dtype).HIPDense
}

func streamWidthAlignment(dtype tensor.DType) int64 {
	if align := DTypeTraits(dtype).StreamKAlign; align > 0 {
		return align
	}
	return 256
}

// lmHeadMinOutputsFor is the measured crossover of the 1-16-row prefill tail
// below which the per-row GEMV is still the better route. It uses the value
// measured for the multi-row channel-parallel form: at 2560 input values that
// form wins from 512 outputs upward for Q4_K, Q5_K, and Q6_K and from 1536
// upward for Q8_0 and F16. The 1024-output cell of Q8_0 and F16 is level with
// the per-row form and 1536 is the measured win, so they keep the higher
// threshold. One-row decode no longer shares this predicate; see
// decodeMinOutputs and SelectDecodeGemvPath. Sweeps: build/yuuka_prefill_sweep
// (LMHEAD cells) and build/yuuka_gemv_decode_sweep --threshold.
func lmHeadMinOutputsFor(dtype tensor.DType) int64 {
	if outputs := DTypeTraits(dtype).LMHeadMinOutputs; outputs > 0 {
		return outputs
	}
	return 1024
}

// DecodeGemvPath is the selected decode matvec implementation.
type DecodeGemvPath int

const (
	// DecodeGemvPerRow is one 256-thread block per output row with a block-wide
	// tree reduction and, for Q4_K/Q5_K, two barriers per 256-value K step. It
	// is the fallback for shapes the streaming kernel does not cover and the
	// reference the kernel test compares against.
	DecodeGemvPerRow DecodeGemvPath = iota
	// DecodeGemvStreaming is the streaming kernel family. A one-row block with
	// a 512-value K step takes the remapped form (gemv_row_kernel): one wave per
	// output row, sixteen K values per lane, no shared-memory staging and no
	// barrier inside K. Other row counts and K widths take the channel-parallel
	// form (lm_head_kernel): one wave owns four output channels over a
	// 256-value staged activation step. Both reduce with one wave shuffle per
	// output and keep the packed weights quantized.
	DecodeGemvStreaming
	// DecodeGemvInt8 is the same mapping over an int8 activation: the four
	// packed digits of a lane are dotted against the Q8_1 activation word with
	// one v_dot4 instead of being decoded to FP32 first, and the block scale
	// and minimum are applied once per sub-block.
	DecodeGemvInt8
)

// IsInt8DecodeDType reports whether the int8 decode matvec serves a weight
// dtype. The route decodes the packed digits straight to int8, so it exists
// only for the dtypes whose per-value form is an integer plus an affine block
// scale: the K-quants and Q8_0. F32, F16, Q4_0, and Q5_0 keep the FP32
// streaming kernel.
func IsInt8DecodeDType(dtype tensor.DType) bool {
	return DTypeTraits(dtype).Int8Matvec
}

// String returns the diagnostic name of a decode matvec path.
func (p DecodeGemvPath) String() string {
	switch p {
	case DecodeGemvPerRow:
		return "per-row"
	case DecodeGemvStreaming:
		return "streaming"
	case DecodeGemvInt8:
		return "int8"
	default:
		return "unknown"
	}
}

// decodeMinOutputs is the F32 decode matvec floor. The one-row streaming
// mapping is ahead of the per-row GEMV from 256 outputs for every dtype, but
// the F32 router at 256 outputs keeps the per-row reduction it was gated with:
// expert selection is sensitive to the last bits. decodeNarrowMinOutputs is the
// floor for the other dtypes. The 512-output dense projections (attention K/V,
// the BF16 indexer query, and the shared-expert gate/up pair) take the
// streaming route with this floor. See docs/benchmarks/qwen3.5_4b.md for the
// decode sweep.
const decodeMinOutputs = 512

// decodeNarrowMinOutputs is the measured crossover for the non-F32 decode
// projections: the one-row streaming mapping is ahead of the per-row GEMV from
// 256 outputs upward. The 256-output Q8_0 hyper-connection down projection is
// the shape this floor serves; the F32 router above stays at 512.
const decodeNarrowMinOutputs = 256

// selectStreamingDecode is the decode-only shape predicate. minOutputs <= 0
// keeps the measured per-dtype floor: 512 for F32 (expert selection is
// sensitive to the last bits of its reduction) and 256 for the other dtypes.
// A positive floor pins the crossover for a planner route that must reproduce
// an earlier numerical floor. It is separate from SelectLMHeadPath because the
// prefill tail keeps the multi-row crossover (512 outputs for K-quants, 1024
// for the other dtypes) while the one-row decode sweep measures the streaming
// form ahead from 256 outputs.
func selectStreamingDecode(dtype tensor.DType, nIn, nOut, minOutputs int64) bool {
	if minOutputs <= 0 {
		minOutputs = int64(decodeNarrowMinOutputs)
		if dtype == tensor.F32 {
			minOutputs = decodeMinOutputs
		}
	}
	return nIn > 0 && nOut >= minOutputs &&
		nIn%streamWidthAlignment(dtype) == 0 && DTypeTraits(dtype).HIPDense
}

// SelectDecodeGemvPathWithFloor returns the decode matvec choice with an
// explicit output-width floor. A positive minOutputs keeps a planner route
// that must reproduce an earlier numerical floor on its original crossover;
// zero keeps the measured per-dtype floor. The int8 route is selected only
// above the floor, as in SelectDecodeGemvPath.
func SelectDecodeGemvPathWithFloor(dtype tensor.DType, nIn, nOut int64, int8Matvec bool, minOutputs int64) DecodeGemvPath {
	if !selectStreamingDecode(dtype, nIn, nOut, minOutputs) {
		return DecodeGemvPerRow
	}
	if int8Matvec && IsInt8DecodeDType(dtype) {
		return DecodeGemvInt8
	}
	return DecodeGemvStreaming
}

// SelectGemmPath resolves the measured prefill GEMM implementation for a
// weight dtype: the native FP32 kernel for FP32 weights, the native BF16 kernel
// for BF16 weights, and the WMMA kernel for every other dtype. It is what the
// AUTO path resolved to inside the dispatch before the plan had to name the
// implementation.
func SelectGemmPath(dtype tensor.DType) GemmPath {
	switch dtype {
	case tensor.F32:
		return GemmF32Native
	case tensor.BF16:
		return GemmBF16Native
	default:
		return GemmWMMA
	}
}

// SelectWideF16Tile resolves the measured channel tile of the wide F16 dense
// GEMM for an output width: the 256-channel tile when the width is 256-aligned,
// and the 128-channel tile otherwise.
func SelectWideF16Tile(nOut int64) uint32 {
	if nOut%256 == 0 {
		return 256
	}
	return 128
}

// SelectWideF16Threads resolves the measured wave layout of the wide F16 dense
// GEMM for a channel tile: 512 threads for the 256-channel tile and 256 for the
// 128-channel tile.
func SelectWideF16Threads(tile uint32) uint32 {
	if tile == 256 {
		return 512
	}
	return 256
}

// SelectF32RouterSchedule resolves the kernel form of the native F32 GEMM for
// one submission. It is what the launcher used to decide from the shape: the
// scalar kernel for every shape outside the measured 2048->256 router cell, the
// wide tile from f32RouterWideMinRows rows, and the 64x64 tile below it with
// the grid order that keeps the cold operand resident. legacy keeps the 64x64
// tile for the whole range, and order 1 and 2 force the row-major and
// column-major grid for an A/B measurement.
func SelectF32RouterSchedule(nIn, nOut, rows int64, legacy bool, order int) F32RouterSchedule {
	if nIn != 2048 || nOut != 256 || rows <= 0 || rows > F32RouterMaxRows {
		return F32ScheduleScalar
	}
	if !legacy && rows >= F32RouterWideMinRows {
		return F32ScheduleWide104
	}
	switch order {
	case 1:
		return F32ScheduleTile64RowFirst
	case 2:
		return F32ScheduleTile64ColumnFirst
	}
	if rows <= F32RouterOrderRows {
		return F32ScheduleTile64RowFirst
	}
	return F32ScheduleTile64ColumnFirst
}

// SelectDecodeGemvPath returns the measured decode matvec choice for a weight
// dtype and shape. The streaming mapping is bandwidth bound on every shape the
// decode graph dispatches (measured 93-230 GB/s in step against 25-76 GB/s for
// the per-row form), and the per-row GEMV stays below the crossover and for the
// shapes it cannot serve (a K step that is not a stream width, an unsupported
// dtype, or more than one row).
//
// The FP32 streaming kernel is the selected route for every dtype. The int8
// route is implemented and reachable through int8Matvec, and it is measured
// slower end to end on gfx1151: the decode step reads one row of weights per
// matvec and is not instruction bound, so the ALU saving does not pay for the
// activation quantization the route needs (docs/benchmarks/qwen3.5_4b.md).
// It stays available so that measurement is reproducible and so a device or a
// later fusion can be re-evaluated against it.
//
// The narrow recurrent projections (ssm_alpha and ssm_beta, 32 outputs) stay on
// the per-row form because the streaming kernel needs 32 blocks to fill the
// device: at 32 outputs it runs one block and measures 3.7 GB/s against 9.5.
// Merging those launches is a launch-count change that is not implemented.
func SelectDecodeGemvPath(dtype tensor.DType, nIn, nOut int64, int8Matvec bool) DecodeGemvPath {
	return SelectDecodeGemvPathWithFloor(dtype, nIn, nOut, int8Matvec, 0)
}
