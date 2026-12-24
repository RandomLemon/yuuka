//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/binding"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
)

// DefaultKVType is the full-attention KV pool storage used when
// Options.KVTypeSet is false.
const DefaultKVType = tensor.F16

type weight struct {
	buf   *hip.Buffer
	dtype tensor.DType
}

type activations struct {
	x       *hip.Buffer
	norm    *hip.Buffer
	q       *hip.Buffer
	k       *hip.Buffer
	v       *hip.Buffer
	attn    *hip.Buffer
	tmp     *hip.Buffer
	qkv     *hip.Buffer
	z       *hip.Buffer
	beta    *hip.Buffer
	alpha   *hip.Buffer
	conv    *hip.Buffer
	gdn     *hip.Buffer
	gdnNorm *hip.Buffer
	ffnGate *hip.Buffer
	ffnUp   *hip.Buffer
	logits  *hip.Buffer
	scores  *hip.Buffer
	// MoE decode scratch. The routed experts write one slot per selected
	// expert, so every buffer is sized by the used-expert count.
	moeLogits        *hip.Buffer // router logits [experts]
	moeIDs           *hip.Buffer // int32 routing ids [used]
	moeWeights       *hip.Buffer // normalized routing weights [used]
	moeCounts        *hip.Buffer // int32 per-expert assignment counts [experts]
	moeAssignRows    *hip.Buffer // int32 binned assignment rows [experts*used]
	moeAssignSlots   *hip.Buffer // int32 binned assignment slots [experts*used]
	moeAssignWeights *hip.Buffer // binned assignment weights [experts*used]
	moeAct           *hip.Buffer // silu(gate)*up per slot [used*ExpertFFNSize]
	moeOut           *hip.Buffer // expert down outputs per slot [used*hidden]
}

// int8Activations holds the Q8_1 form of one decode activation row. The plan
// quantizes a row once per group of matvecs that read it, and the group's
// operations reuse the same digits, so one pair of buffers serves the whole
// decode graph.
type int8Activations struct {
	qs *hip.Buffer // int8 digits, one per activation value
	ds *hip.Buffer // float2 block scales the quantizer writes
}

type prefillActivations struct {
	attentionBlas  *hip.Buffer
	attentionSplit *hip.Buffer
	x              *hip.Buffer
	norm           *hip.Buffer
	q              *hip.Buffer
	k              *hip.Buffer
	v              *hip.Buffer
	attn           *hip.Buffer
	tmp            *hip.Buffer
	qkv            *hip.Buffer
	z              *hip.Buffer
	beta           *hip.Buffer
	alpha          *hip.Buffer
	conv           *hip.Buffer
	gdnNorm        *hip.Buffer
	ffnGate        *hip.Buffer
	ffnUp          *hip.Buffer
	xF16           *hip.Buffer
	yF16           *hip.Buffer
	xQ8            *hip.Buffer
	xDS            *hip.Buffer
	tokens         *hip.Buffer
	// MoE prefill scratch. The grouped kernels bin every token's selected
	// experts, so these are sized by rows*used. moeCounts and the three
	// assignment buffers are the routing bins that AddMoERoute fills.
	moeLogits        *hip.Buffer // router logits [rows,experts]
	moeIDs           *hip.Buffer // int32 routing ids [rows,used]
	moeWeights       *hip.Buffer // normalized routing weights [rows,used]
	moeCounts        *hip.Buffer // int32 per-expert counts [experts]
	moeAssignRows    *hip.Buffer // int32 binned rows [experts,rows*used]
	moeAssignSlots   *hip.Buffer // int32 binned slots [experts,rows*used]
	moeAssignWeights *hip.Buffer // binned weights [experts,rows*used]
	moeGate          *hip.Buffer // expert gate projections [rows*used,ffn]
	moeUp            *hip.Buffer // expert up projections [rows*used,ffn]
	moeOut           *hip.Buffer // weighted expert output [rows*used,hidden]
	moeQ8            *hip.Buffer // int8 silu(gate)*up per slot [rows*used,ffn]
	moeDS            *hip.Buffer // float2 Q8_1 scales for moeQ8
}

// Options configures the device geometry, KV pool, graph replay, and the
// route overrides that both model paths read. Model-specific options live in
// Qwen35Options and Qwen4ExpOptions; passing the wrong set is a compile error.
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

// Qwen35Options configures routes that only the qwen35 path reads. Passing a
// Qwen4ExpOptions value to Open is a compile error.
type Qwen35Options struct {
	// LegacyBlasAttention selects the rocBLAS prefill attention path for F16 KV
	// pools. It is off by default: the FP16 MMA kernel covers the shapes this
	// path can stage and is measured faster at every chunk length it accepts
	// (kernels.md section 5.3). The path stays available for A/B measurement.
	LegacyBlasAttention bool

	// ForceTiledAttention keeps the tiled paged prefill attention kernel where
	// the FP16 MMA kernel would be selected. It exists so a differential test
	// can compare the two kernels on identical plan inputs.
	ForceTiledAttention bool

	// Int8Matvec selects the int8 decode matvec instead of the FP32 streaming
	// kernel for the K-quants and Q8_0. It is off by default because the route
	// is measured slower end to end on gfx1151, and it exists so the two
	// arithmetics can be compared on identical plans (no default path changes).
	Int8Matvec bool

	// PrequantizedInt8 submits one Q8_1 quantization operation per activation
	// group instead of letting each int8 matvec block quantize the row itself.
	// It exists so the two activation sources can be measured against each other;
	// the fused form is the selected one (docs/benchmarks/qwen3.5_4b.md).
	PrequantizedInt8 bool

	// NoResidualFusion keeps the decode matvec that ends a sub-layer and the
	// separate residual ADD as two operations instead of letting the matvec add
	// the residual in its epilogue, which is the default.
	NoResidualFusion bool
}

// Qwen4ExpOptions configures routes that only the qwen4exp path reads. Passing
// a Qwen35Options value to OpenQwen4 is a compile error.
type Qwen4ExpOptions struct {
	// TraceQSASelection forwards SessionOptions.TraceQSASelection so a runtime
	// can record each sparse layer's selected KV blocks for the union
	// measurement. Production sessions leave it false.
	TraceQSASelection bool

	// HCNormBF16 skips the FP32 hyper-connection norm write when the fused
	// injection consumes the exact registers, and makes the up/mix read the
	// BF16 norm. It is a measurement-only toggle: the dual-corpus parity gate
	// in the prefill optimization record has not accepted it, so production
	// sessions keep the FP32 norm.
	HCNormBF16 bool

	// PackedHCDown requires packed BF16 HC down weights at model open and
	// reports an error if the qwen4exp prefill route cannot be selected.
	PackedHCDown bool

	// ReencodePrefillQ8 re-encodes packed quantized prefill matrices to Q8_0 at
	// model open, so future codebook dtypes without a direct prefill kernel can
	// take the Q8_0 WMMA/MMQ routes while decode keeps reading the original
	// packed weights. The re-encoded copy is resident in device memory and is
	// charged to admission; when the option is false no copy is created.
	ReencodePrefillQ8 bool

	// DisablePackedHCDown keeps the original BF16 HC down weights for prefill.
	// By default, eligible qwen4exp models select the packed route when the
	// additional weights fit in the UMA budget.
	DisablePackedHCDown bool

	// PrefillRowLimit overrides the qwen4exp prefill row cap for one model. It
	// is a measurement-only override: production sessions leave it zero and
	// take the row cap constant.
	PrefillRowLimit int

	// PrefillFastNumerics selects the qwen4exp fast prefill route: the tier-2
	// quantized multi-row routes (MMQ, FP16-staged WMMA, BF16 rocBLAS, fused
	// shared expert, int8 routed experts) for plans of at least
	// qwen4FastPrefillMinRows rows, and the 512-row submission that makes those
	// routes pay off. Those routes are faster but are not bitwise equal to the
	// 16-row arithmetic; they are accepted only by the diverse-criteria gate.
	// It is the production default for the qwen4exp model; a plan below the row
	// threshold keeps the tier-1 route either way, except that a final tail of
	// 16..127 rows after a fast chunk may take the measured lower-row fast
	// routes unless DisablePrefillTailFast is set.
	PrefillFastNumerics bool

	// DisablePrefillTailFast keeps the tier-1 routes for a final qwen4exp
	// prefill tail of 16..127 rows that follows a fast chunk. The fast tail
	// uses the lower-row quantized dense/MoE and recurrent routes, which are
	// faster than the 16-row-blocked tier-1 arithmetic but are not bitwise
	// equal to it. Standalone plans below qwen4FastPrefillMinRows always keep
	// tier 1; this option is the A/B measurement opt-out.
	DisablePrefillTailFast bool

	// DisablePrefillDenseMultiRow keeps the qwen4exp dense projections on the
	// row-blocked streaming and batched GEMV routes at every chunk size. It
	// exists so the weight-staged multi-row route can be compared against the
	// blocked route on identical plan inputs.
	DisablePrefillDenseMultiRow bool

	// DisableVerifyStreaming keeps the tier-1 batched GEMV for the dense
	// projections of an all-logits verification row block (rows 2..maxSpecDraft)
	// instead of the packed-span multi-row streaming matvec. It exists so the
	// two verify routes can be compared on identical plan inputs; the streaming
	// route is the measured default on the production route.
	DisableVerifyStreaming bool

	// DisablePrefillDenseF16 keeps the int8 MMQ and rocBLAS routes for the
	// qwen4exp dense projections on plans where the wide F16 WMMA route would
	// otherwise be selected. It exists so the two dense routes can be compared
	// on identical plan inputs; the wide F16 route is the measured default for
	// the Q8_0 and BF16 projection cells listed in its shape table on gfx1151
	// at 128 rows or more.
	DisablePrefillDenseF16 bool

	// PrefillDenseTile overrides the wide F16 dense channel tile for A/B
	// measurement: 0 selects the measured default (256 channels when the output
	// width is 256-aligned, 128 otherwise), 128 keeps the reference tile, and
	// 256 requires a 256-aligned output width. Production sessions leave it 0.
	PrefillDenseTile int

	// PrefillDenseThreads overrides the wave layout of the 256-channel wide F16
	// dense tile: 0 selects the measured default (512 threads, two channel
	// fragments by two token waves), 512 keeps it, and 256 selects the
	// 256-thread transpose form. Measurement only.
	PrefillDenseThreads int

	// DisablePrefillDensePrefetch restores the pre-P5.1 wide F16 dense kernel
	// (one-stage blocking loads, no register prefetch, weight-fastest launch
	// order) for A/B measurement. Both forms are bit-identical.
	DisablePrefillDensePrefetch bool

	// DisablePrefillHCMixRetile restores the pre-P5.2 lane-shuffle
	// hyper-connection up/read-mix epilogue and the standalone HC_SCALE_SILU
	// input pass for A/B measurement. Both forms are bit-identical.
	DisablePrefillHCMixRetile bool

	// DisablePrefillQSAPipeline keeps the pre-P5.3 dense WMMA route and
	// four-query sparse tile instead of the software-pipelined packed QSA
	// tiles on the fast 8:1 F16 prefill route. It is the A/B measurement arm.
	DisablePrefillQSAPipeline bool

	// DisablePrefillQSADenseSplit keeps the P5.3 software-pipelined tiles but
	// runs a chunk that crosses the QSA selection budget through one dense or
	// sparse choice instead of splitting the pre-budget rows into the dense
	// tile and the remaining rows into the sparse tile. It is the A/B
	// measurement arm for the P5.5 long-context dense split.
	DisablePrefillQSADenseSplit bool

	// DisablePrefillGDNRowSplit keeps the prepared split-register recurrent
	// prefill route (and its standalone preparation and gated RMSNorm passes)
	// instead of the fused per-value-head row-split kernel on the fast gfx1151
	// qwen4exp route. Both routes are bit-identical; this is the A/B arm.
	DisablePrefillGDNRowSplit bool

	// DisablePrefillSSMConv keeps the standalone four-tap convolution before
	// the gated delta-net recurrence instead of fusing it into the wide F16
	// input projection's epilogue. It exists so the two routes can be compared
	// on identical plan inputs; the fused route is the measured default on
	// gfx1151 at 128 rows or more.
	DisablePrefillSSMConv bool

	// DisablePrefillHCQ8 keeps the split hyper-connection up projection and
	// read-mix on plans where the fused Q8_0 up/read-mix kernel would otherwise
	// be selected. It exists so the two routes can be compared on identical
	// plan inputs; the fused route is the measured default on gfx1151 at 128
	// rows or more.
	DisablePrefillHCQ8 bool

	// ForceMoEF32Grouped keeps the qwen4exp routed experts on the FP32 grouped
	// route at every row count, including the row counts where
	// SelectMoEPrefillPath selects a quantized route. It exists so the
	// quantized and grouped routes can be compared on identical plan inputs.
	ForceMoEF32Grouped bool

	// PrefillExpertRoute forces the qwen4exp routed-expert prefill route for
	// benchmark and differential runs. Auto keeps the measured dispatch; MMQ,
	// Q8, F32, and F16 select one explicit route, and an unsupported dtype or
	// shape fails plan construction. It is mutually exclusive with ForceMoEQ8
	// and ForceMoEF32Grouped.
	PrefillExpertRoute hip.MoEPrefillRoute

	// MoEVerifySelected routes the qwen4exp speculative-verify experts through
	// the selected-expert kernels with rows greater than one instead of the
	// grouped work-tile route. The production fast route selects it by default
	// for two-to-eight-row verify blocks; this override forces it on even when
	// the fast route is disabled so the two small-batch verify routes can be
	// measured on identical tier-1 plan inputs.
	MoEVerifySelected bool

	// DisableMoEVerifySelected keeps the grouped work-tile route for the
	// speculative-verify experts on plans where the selected-expert route would
	// otherwise be selected. It exists so the two small-batch verify routes can
	// be measured on identical plan inputs.
	DisableMoEVerifySelected bool

	// DisableMoEPrefillF16 keeps the int8 WMMA route for the qwen4exp routed
	// experts on plans where the F16 WMMA route would otherwise be selected. It
	// exists so the two routes can be compared on identical plan inputs; the
	// F16 route is the measured default for Q4_K/Q5_K/Q6_K/Q8_0 experts on
	// gfx1151 at 128 rows or more.
	DisableMoEPrefillF16 bool

	// DisableQSAPacked keeps the single-row sparse QSA tile on the 8:1 group
	// where the four-query packed tile would otherwise run. It exists so the
	// two schedules can be compared on identical plan inputs; the packed tile
	// is the measured default for F16 prefill beyond the selection budget.
	DisableQSAPacked bool

	// MoEF16ReferenceRoute keeps the LDS weight-block F16 expert kernels on
	// plans where the register-resident route would otherwise run. It exists
	// for the Phase 1 A/B measurement and the bit-exactness comparison of the
	// two routes; production sessions leave it false.
	MoEF16ReferenceRoute bool

	// DisableMoEF16Wide keeps the 256-thread narrow tiled F16 expert kernels on
	// plans where the 512-thread wide-output tile would otherwise run. Both
	// routes are bit-identical; the wide tile is the measured default on
	// gfx1151 and this option is the A/B arm.
	DisableMoEF16Wide bool

	// DisablePrefillHCCombineNorm keeps the split HC_WRITE_COMBINE and
	// HC_NORM_QUANT_Q8 passes for the residual update that precedes the next
	// hyper-connection mixer instead of the fused pass. It exists so the two
	// forms can be compared on identical plan inputs; the fused form is
	// bit-identical and is the measured default on the fast prefill route.
	DisablePrefillHCCombineNorm bool

	// DisablePrefillAttentionFusion keeps the split RMSNorm-heads, RoPE, and
	// paged KV store passes for QSA attention projections instead of fusing
	// them into the wide F16 projection epilogue. It exists so the two forms
	// can be compared on identical plan inputs; the fused form is bit-identical
	// and is the measured default on the fast prefill route.
	DisablePrefillAttentionFusion bool

	// DisablePrefillSharedExpertFusion keeps the split shared-expert gate/up
	// projection, SwiGLU, and Q8_1/F16 staging passes instead of writing the
	// down projection's tiled Q8 or F16 activation directly. It exists so the
	// two forms can be compared on identical plan inputs; the fused Q8 form is
	// bit-identical to the split route on the fast prefill route.
	DisablePrefillSharedExpertFusion bool

	// DisablePrefillSharedExpertOverlap keeps the Q8_0 shared-expert gate/up
	// and down projections on the main prefill stream instead of overlapping
	// them with the routed experts of the same layer on the model side stream.
	// Both schedules are bit-identical; the overlapped form is the measured
	// default on the gfx1151 fast prefill route.
	DisablePrefillSharedExpertOverlap bool

	// DisablePrefillPairWide keeps the 16-channel-per-matrix paired narrow
	// projection kernel instead of the 64-output wide paired kernel that shares
	// one activation operand across four WMMA accumulators on the gfx1151 fast
	// prefill route. Both routes are bit-identical.
	DisablePrefillPairWide bool

	// DisablePrefillW8A8 keeps the P2.4 row-major Q8_1 activation path and the
	// legacy direct Q8_0 MMQ tiles instead of the P3 W8A8 blocked kernel,
	// tiled Q8 HC producers, and fused HC F16 output. It exists so the P3
	// routes can be compared on identical plan inputs; the default fast
	// gfx1151 route is bit-identical.
	DisablePrefillW8A8 bool

	// DisablePrefillReduceCombine keeps the routed-expert reduce, the
	// hyper-connection residual update, and the next mixer's norm, Q8_1
	// quantization, and injection as three separate passes instead of the one
	// fused pass. It exists so the two forms can be compared on identical plan
	// inputs; the fused form is the measured default on gfx1151 where the fused
	// Q8_0 hyper-connection route is selected.
	DisablePrefillReduceCombine bool

	// DisablePrefillMoEOutF16 keeps the routed-expert down rows in FP32 instead
	// of writing them as F16 for the fused reduce. The F16 rows are the
	// round-to-nearest image of the FP32 rows and the vectorized half-read
	// reduce is the measured gfx1151 fast-route default when the fused reduce
	// is active; the opt-out restores the FP32 rows for A/B measurement.
	DisablePrefillMoEOutF16 bool

	// MTPAdaptiveDepth lets the qwen4exp MTP loop choose the draft length from
	// observed acceptance instead of always using the full maxDraft. It grows
	// only after fully accepted chains and backs off to the accepted count on a
	// rejection, so predictable text uses a deeper chain while a context that
	// rejects the extra draft falls back. maxDraft remains the upper bound.
	MTPAdaptiveDepth bool

	// DisableMoETiles builds the routed-expert prefill with the legacy
	// schedule: the one-thread-per-expert ordered scatter and the unpadded
	// flat work schedule (and no MMQ or F16 work-tile descriptors). It exists
	// so the two schedules can be compared on identical plan inputs;
	// production sessions leave it false, and the descriptor schedule is the
	// measured default (docs/kernels.md section 5.8).
	DisableMoETiles bool

	// DisableRouterTile keeps the legacy 64x64 FP32 router tile at every row
	// count on plans where the wide 104x256 tile would otherwise be selected
	// from 256 rows. It exists so the two tiles can be compared on identical
	// plan inputs; both are bit-identical, and the wide tile is the measured
	// default (docs/kernels.md section 5.5).
	DisableRouterTile bool

	// Kernel/launcher policy overrides moved out of C launchers (Step 4.3).
	// Defaults preserve the measured launcher behavior bit for bit.
	// DisableDenseLargeRaster keeps the four-block raster group on large (>24 MiB)
	// F16 activations instead of all-channel raster (launch order only, bit-identical).
	DisableDenseLargeRaster bool
	// DisableGDNRowPair disables the K4 row-pair depthwise convolution path.
	DisableGDNRowPair bool
	// F32RouterOrder: 0 measured (row-major grid up to 512 rows), 1 row-major, 2 col-major.
	F32RouterOrder int
	// MMQDirectTileJ: 0 measured direct Q8 policy table, or explicit 32/64.
	MMQDirectTileJ int
	// MMQDirectSwizzle: 0 measured policy table, 1 force swizzle on, 2 force off.
	MMQDirectSwizzle int
	// MoEMMQDirectAllSchedule: 0 auto policy table, 1 force direct-all, 2 force flat.
	MoEMMQDirectAllSchedule int
}

// qwen4ModelOptions is the merged option pair stored on a Qwen4Model.
type qwen4ModelOptions struct {
	Options
	Qwen4ExpOptions
}

const (
	// maxPrefillChunk is the largest prefill submission the generic model
	// admits. The qwen4exp fast route keeps its own cap and measurement ceiling
	// in qwen4MaxPrefillChunk.
	maxPrefillChunk = 4096
	// maxAttentionBlasScratch bounds the reusable per-model scratch allocated
	// for matrixized prefill attention. Pools whose requirement exceeds the
	// budget keep the tiled kernel instead of failing model open.
	maxAttentionBlasScratch = 4096 << 20
)

// Model owns device weights, shared decode/prefill activations, the KV block
// pools, and the block allocator. Sessions bind request block tables to the
// pool. Model execution is serialized by stepMu, so sessions must be stepped
// one at a time; the serving scheduler guarantees that ordering.
type Model struct {
	outputName string
	device     *hip.Device
	stream     *hip.Stream
	event      *hip.Event
	config     *qwen35.Config
	alloc      *memory.Allocator

	weights map[string]weight
	act     activations
	act8    int8Activations
	prefill prefillActivations

	poolK     []*hip.Buffer
	poolV     []*hip.Buffer
	blockSize int
	blocks    int
	capacity  int
	kvType    tensor.DType
	kvRow     uint64

	attentionBlasCapable bool
	attentionBlasEnabled bool
	forceTiledAttention  bool
	forceDecodeGemv      bool
	int8Matvec           bool
	forceMoEQ8           bool
	prequantizedInt8     bool
	legacyDeltaNet       bool
	noResidualFusion     bool
	noPairFusion         bool
	// int8Act and int8ActWidth record the activation row whose Q8_1 digits the
	// int8 matvecs of the current group read. They are a build-time check: the
	// plan is sequential, so a matvec on any other row means the planner forgot
	// to quantize it.
	int8Act      *hip.Buffer
	int8ActWidth int64
	prefillRows  int
	prefillGen   int64
	prefillAll   []*hip.Buffer
	// prefillAllocHook is a test-only fault-injection hook for configurePrefill
	// buffer allocations (nil uses allocTransient/device.Alloc).
	prefillAllocHook func(uint64) (*hip.Buffer, error)

	specLogits *hip.Buffer

	stepMu sync.Mutex
	all    []*hip.Buffer
	active int
	closed bool
}

// Open uploads weights and allocates the device pool shared by all sessions.
func Open(model *qwen35.Model, opts Options, route Qwen35Options) (*Model, error) {
	if model == nil {
		return nil, fmt.Errorf("gpu: model is required")
	}
	bindings := model.Bindings()
	if len(bindings) == 0 {
		return nil, fmt.Errorf("gpu: model has no weight bindings (must be loaded with qwen35.Load)")
	}
	if opts.Blocks <= 0 || opts.BlockSize <= 0 {
		return nil, fmt.Errorf("gpu: KV pool needs positive blocks and block size")
	}
	if err := validateModelSupport(model); err != nil {
		return nil, err
	}
	kvType := opts.KVType
	if !opts.KVTypeSet {
		kvType = DefaultKVType
	}
	kvRow, err := hip.KVRowBytes(kvType, int64(model.Config.KVHeadCount*model.Config.HeadDim))
	if err != nil {
		return nil, err
	}
	alloc, err := memory.NewAllocator(opts.Blocks, opts.BlockSize)
	if err != nil {
		return nil, err
	}
	device, err := hip.Open(0)
	if err != nil {
		return nil, err
	}
	stream, err := device.NewStream()
	if err != nil {
		_ = device.Close()
		return nil, err
	}
	event, err := device.NewEvent()
	if err != nil {
		_ = stream.Close()
		_ = device.Close()
		return nil, err
	}
	useBlasAttention := kvType == tensor.F16 && route.LegacyBlasAttention
	outputName := "output.weight"
	if model.OutputTied() {
		outputName = "token_embd.weight"
	}
	m := &Model{
		attentionBlasCapable: useBlasAttention,
		attentionBlasEnabled: useBlasAttention,
		forceTiledAttention:  route.ForceTiledAttention,
		forceDecodeGemv:      opts.ForceDecodeGemv,
		int8Matvec:           route.Int8Matvec,
		forceMoEQ8:           opts.ForceMoEQ8,
		prequantizedInt8:     route.PrequantizedInt8,
		legacyDeltaNet:       opts.LegacyDeltaNet,
		noResidualFusion:     route.NoResidualFusion,
		noPairFusion:         opts.NoPairFusion,
		device:               device,
		stream:               stream,
		event:                event,
		config:               model.Config,
		alloc:                alloc,
		weights:              make(map[string]weight, len(bindings)),
		outputName:           outputName,
		blockSize:            opts.BlockSize,
		blocks:               opts.Blocks,
		capacity:             opts.Blocks * opts.BlockSize,
		kvType:               kvType,
		kvRow:                kvRow,
		poolK:                make([]*hip.Buffer, model.Config.BlockCount),
		poolV:                make([]*hip.Buffer, model.Config.BlockCount),
	}
	if err := m.setup(bindings); err != nil {
		_ = m.Close()
		return nil, err
	}
	chunk := opts.PrefillChunk
	if chunk <= 0 {
		chunk = defaultPrefillChunk
	}
	if chunk > maxPrefillChunk {
		chunk = maxPrefillChunk
	}
	if chunk > m.capacity {
		chunk = m.capacity
	}
	if err := m.configurePrefill(chunk); err != nil {
		_ = m.Close()
		return nil, err
	}
	return m, nil
}

const (
	defaultPrefillChunk = 512
	maxSpecDraft        = 16
)

func (m *Model) setup(bindings []binding.Binding) error {
	for _, b := range bindings {
		if b.Kind != binding.KindPacked || len(b.Packed) == 0 || b.Name == "" {
			return fmt.Errorf("gpu: invalid model weight binding %q", b.Name)
		}
		if _, dup := m.weights[b.Name]; dup {
			return fmt.Errorf("gpu: duplicate model weight binding %q", b.Name)
		}
		buf, err := m.allocDevice(uint64(len(b.Packed)))
		if err != nil {
			return fmt.Errorf("allocate %s: %w", b.Name, err)
		}
		if err := m.device.Upload(buf, b.Packed); err != nil {
			return fmt.Errorf("upload %s: %w", b.Name, err)
		}
		m.weights[b.Name] = weight{buf: buf, dtype: b.DType}
	}
	if err := m.allocActivations(); err != nil {
		return err
	}
	if err := m.allocPools(); err != nil {
		return err
	}
	spec, err := m.allocDevice(uint64(maxSpecDraft) * uint64(m.config.VocabSize) * 4)
	if err != nil {
		return fmt.Errorf("allocate speculative logits: %w", err)
	}
	m.specLogits = spec
	return m.stream.Synchronize()
}

func (m *Model) allocDevice(bytes uint64) (*hip.Buffer, error) {
	if bytes == 0 {
		return nil, fmt.Errorf("zero-byte allocation")
	}
	buf, err := m.device.Alloc(bytes)
	if err != nil {
		return nil, err
	}
	m.all = append(m.all, buf)
	return buf, nil
}

// allocTransient allocates a session-owned buffer that is not tracked in the
// model lifetime list. The session is responsible for closing it.
func (m *Model) allocTransient(bytes uint64) (*hip.Buffer, error) {
	if bytes == 0 {
		return nil, fmt.Errorf("zero-byte allocation")
	}
	return m.device.Alloc(bytes)
}

// Allocations returns the number of model-lifetime device allocations. Session
// buffers are not included; this is used by tests to detect growth.
func (m *Model) Allocations() int { return len(m.all) }

// decodeAttentionWideContext and decodeAttentionTile select the number of key
// positions one split-key decode attention block owns, and must match
// flash_tile in kernels/hip/attention/attention.hip: 32 positions below the
// threshold, 64 above it.
const (
	decodeAttentionWideContext = 1024
	decodeAttentionTile        = 32
	decodeAttentionWideTile    = 64
)

// decodeAttentionScratch returns the float count of the decode attention
// workspace. The tiled kernel writes one partial output vector per head and tile
// plus a running max and normalizer per head and tile, laid out as
// heads * ntiles * (headDim + 2) floats with ntiles = ceil(capacity / tile).
// The serial fallback needs heads * scoreStride floats, so the workspace is the
// larger of the two. scoreStride is the per-head score stride the plan passes
// (the model capacity), which bounds capacity.
func decodeAttentionScratch(heads, headDim, scoreStride, capacity int) uint64 {
	tile := decodeAttentionTile
	if capacity > decodeAttentionWideContext {
		tile = decodeAttentionWideTile
	}
	tiles := (capacity + tile - 1) / tile
	tiled := heads * tiles * (headDim + 2)
	serial := heads * scoreStride
	if tiled > serial {
		return uint64(tiled)
	}
	return uint64(serial)
}

// moeDecodeUsesSelectedRoute reports whether the one-token decode form can use
// AddMoERouteSelected. The selected router keeps the candidates of one row in
// one wave, so it serves at most 1024 experts and 32 selected slots; any other
// shape keeps the binned route and its assignment buffers.
func (m *Model) moeDecodeUsesSelectedRoute() bool {
	cfg := m.config
	return cfg.IsMoE() && cfg.ExpertCount > 0 && cfg.ExpertCount <= 1024 &&
		cfg.ExpertUsedCount > 0 && cfg.ExpertUsedCount <= cfg.ExpertCount &&
		cfg.ExpertUsedCount <= 32
}

// ffnWidth returns the widest feed-forward activation width a layer writes.
// A dense layer writes its single FFN width; an MoE layer writes the shared
// expert and the routed expert widths, so the shared activation buffers must
// hold the wider of the two.
func (m *Model) ffnWidth() int {
	cfg := m.config
	if cfg.IsMoE() {
		return max(cfg.ExpertFFNSize, cfg.SharedFFNSize)
	}
	return cfg.FFNSize
}

func (m *Model) allocActivations() error {
	cfg := m.config
	var err error
	ffnWidth := m.ffnWidth()
	type activationSize struct {
		dst **hip.Buffer
		n   uint64
	}
	sizes := []activationSize{
		{&m.act.x, uint64(cfg.HiddenSize)},
		{&m.act.norm, uint64(cfg.HiddenSize)},
		{&m.act.q, uint64(cfg.HeadCount * cfg.HeadDim * 2)},
		{&m.act.k, uint64(cfg.KVHeadCount * cfg.HeadDim)},
		{&m.act.v, uint64(cfg.KVHeadCount * cfg.HeadDim)},
		{&m.act.attn, uint64(cfg.HeadCount * cfg.HeadDim)},
		{&m.act.tmp, uint64(cfg.HiddenSize)},
		{&m.act.qkv, uint64(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)},
		{&m.act.z, uint64(cfg.SSMInnerSize)},
		{&m.act.beta, uint64(cfg.SSMTimeStepRank)},
		{&m.act.alpha, uint64(cfg.SSMTimeStepRank)},
		{&m.act.conv, uint64(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)},
		{&m.act.gdn, uint64(cfg.SSMInnerSize)},
		{&m.act.gdnNorm, uint64(cfg.SSMInnerSize)},
		{&m.act.ffnGate, uint64(ffnWidth)},
		{&m.act.ffnUp, uint64(ffnWidth)},
		{&m.act.logits, uint64(cfg.VocabSize)},
		{&m.act.scores, decodeAttentionScratch(cfg.HeadCount, int(cfg.HeadDim), m.capacity, m.capacity)},
	}
	if cfg.IsMoE() {
		experts := uint64(cfg.ExpertCount)
		used := uint64(cfg.ExpertUsedCount)
		sizes = append(sizes,
			activationSize{&m.act.moeLogits, experts},
			activationSize{&m.act.moeIDs, used},
			activationSize{&m.act.moeWeights, used},
			activationSize{&m.act.moeAct, used * uint64(cfg.ExpertFFNSize)},
			activationSize{&m.act.moeOut, used * uint64(cfg.HiddenSize)},
		)
		// The binned route's counts and assignment buckets are only needed by
		// a decode shape the one-wave selected form rejects.
		if !m.moeDecodeUsesSelectedRoute() {
			sizes = append(sizes,
				activationSize{&m.act.moeCounts, experts},
				activationSize{&m.act.moeAssignRows, experts * used},
				activationSize{&m.act.moeAssignSlots, experts * used},
				activationSize{&m.act.moeAssignWeights, experts * used},
			)
		}
	}
	for _, entry := range sizes {
		buf, err := m.allocDevice(entry.n * 4)
		if err != nil {
			return err
		}
		*entry.dst = buf
	}
	// One Q8_1 row wide enough for the widest decode matvec input: hidden for
	// the attention and feed-forward projections, and each layer's own width for
	// its output projection and value path.
	widest := uint64(cfg.HiddenSize)
	for _, width := range []uint64{
		uint64(cfg.HeadCount * cfg.HeadDim),
		uint64(cfg.SSMInnerSize),
		uint64(ffnWidth),
	} {
		if width > widest {
			widest = width
		}
	}
	if m.act8.qs, err = m.allocDevice(widest); err != nil {
		return err
	}
	if m.act8.ds, err = m.allocDevice((widest / 32) * 8); err != nil {
		return err
	}
	return nil
}

// allocPools allocates one K and V block pool per full-attention layer. The
// pools use allocator block IDs directly.
func (m *Model) allocPools() error {
	cfg := m.config
	bytes := uint64(m.blocks) * uint64(m.blockSize) * m.kvRow
	for i := range cfg.BlockCount {
		if cfg.IsRecurrent(i) {
			continue
		}
		k, err := m.allocDevice(bytes)
		if err != nil {
			return err
		}
		v, err := m.allocDevice(bytes)
		if err != nil {
			return err
		}
		if err := m.device.Memset(m.stream, k, 0, bytes); err != nil {
			return err
		}
		if err := m.device.Memset(m.stream, v, 0, bytes); err != nil {
			return err
		}
		m.poolK[i] = k
		m.poolV[i] = v
	}
	return nil
}

// SetPrefillChunk selects the prompt chunk size. Existing sessions detect the
// generation change and rebuild their cached chunk plans.
func (m *Model) SetPrefillChunk(rows int) error {
	if m == nil || m.closed {
		return fmt.Errorf("gpu: model is closed")
	}
	if rows <= 0 {
		return fmt.Errorf("gpu: prefill chunk %d must be positive", rows)
	}
	if rows > maxPrefillChunk {
		rows = maxPrefillChunk
	}
	if rows > m.capacity {
		rows = m.capacity
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	return m.configurePrefill(rows)
}

func (m *Model) configurePrefill(rows int) error {
	if rows <= 0 {
		return fmt.Errorf("gpu: prefill chunk %d must be positive", rows)
	}
	if rows == m.prefillRows && m.prefill.x != nil {
		return nil
	}
	// Build into a fresh local struct and local buffer slice so a failure never
	// closes or partially overwrites the live prefill buffers or cached plans.
	next := prefillActivations{}
	cfg := m.config
	p := &next
	ffnWidth := m.ffnWidth()
	maxWidth := cfg.HiddenSize
	for _, width := range []int{ffnWidth, cfg.HeadCount * cfg.HeadDim, cfg.SSMInnerSize} {
		if width > maxWidth {
			maxWidth = width
		}
	}
	// The rocBLAS routes write n_out*batch FP16 results per matmul, and their
	// widest n_out is either a projection width or the gated-delta-net QKV
	// width. The int8 route stages one Q8_1 activation tile pair for the widest
	// K-quant projection; token_embd and output are excluded because the first
	// is only gathered by the embedding op and the second only feeds the
	// single-row LM head, and their Q8_1 form would reserve memory no prefill
	// matmul reads.
	maxOutWidth := maxWidth
	if convDim := 2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize; convDim > maxOutWidth {
		maxOutWidth = convDim
	}
	// An MoE router writes one logit row per expert; the rocBLAS staging buffer
	// must hold that output when the router selects the FP16 route.
	if cfg.IsMoE() && cfg.ExpertCount > maxOutWidth {
		maxOutWidth = cfg.ExpertCount
	}
	rowElems := func(width int) uint64 { return uint64(rows) * uint64(width) * 4 }
	entries := []bufferSpec{
		{&p.x, rowElems(cfg.HiddenSize)},
		{&p.norm, rowElems(cfg.HiddenSize)},
		{&p.q, rowElems(cfg.HeadCount * cfg.HeadDim * 2)},
		{&p.k, rowElems(cfg.KVHeadCount * cfg.HeadDim)},
		{&p.v, rowElems(cfg.KVHeadCount * cfg.HeadDim)},
		{&p.attn, rowElems(cfg.HeadCount * cfg.HeadDim)},
		{&p.tmp, rowElems(cfg.HiddenSize)},
		{&p.qkv, rowElems(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)},
		{&p.z, rowElems(cfg.SSMInnerSize)},
		{&p.beta, rowElems(cfg.SSMTimeStepRank)},
		{&p.alpha, rowElems(cfg.SSMTimeStepRank)},
		{&p.conv, rowElems(2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)},
		{&p.gdnNorm, rowElems(cfg.SSMInnerSize)},
		{&p.ffnGate, rowElems(ffnWidth)},
		{&p.ffnUp, rowElems(ffnWidth)},
		{&p.xF16, uint64(rows) * uint64(maxWidth) * 2},
		{&p.yF16, uint64(rows) * uint64(maxOutWidth) * 2},
		{&p.tokens, uint64(rows) * 4},
	}
	if cfg.IsMoE() {
		experts := uint64(cfg.ExpertCount)
		used := uint64(cfg.ExpertUsedCount)
		rowSlots := uint64(rows) * used
		expertWidth := uint64(cfg.ExpertFFNSize)
		hiddenWidth := uint64(cfg.HiddenSize)
		entries = append(entries,
			bufferSpec{&p.moeLogits, uint64(rows) * experts * 4},
			bufferSpec{&p.moeIDs, rowSlots * 4},
			bufferSpec{&p.moeWeights, rowSlots * 4},
			bufferSpec{&p.moeCounts, experts * 4},
			bufferSpec{&p.moeAssignRows, experts * rowSlots * 4},
			bufferSpec{&p.moeAssignSlots, experts * rowSlots * 4},
			bufferSpec{&p.moeAssignWeights, experts * rowSlots * 4},
			bufferSpec{&p.moeGate, rowSlots * expertWidth * 4},
			bufferSpec{&p.moeUp, rowSlots * expertWidth * 4},
			bufferSpec{&p.moeOut, rowSlots * hiddenWidth * 4},
		)
		// The Q8_1 expert tile only exists when an expert row holds a whole
		// 32-value quantization group; the tiny F32 fixture has a shorter
		// expert width and selects the FP32 grouped route.
		if expertWidth%32 == 0 {
			entries = append(entries,
				bufferSpec{&p.moeQ8, rowSlots * expertWidth},
				bufferSpec{&p.moeDS, rowSlots * (expertWidth / 32) * 8},
			)
		}
	}
	p.attentionBlas = nil
	p.attentionSplit = nil
	arch, _, _ := strings.Cut(m.device.Info().GCNArch, ":")
	measuredRows := rows == 512 || (m.kvType == tensor.F16 && (rows == 1024 || rows == 2048))
	splitMinPosition := 6144
	if m.kvType == tensor.Q8_0 {
		splitMinPosition = 8192
	}
	if arch == "gfx1151" && measuredRows && m.capacity >= splitMinPosition+512 &&
		cfg.HeadDim == 256 && cfg.HeadCount == 4*cfg.KVHeadCount &&
		!m.forceTiledAttention {
		values := 4*(cfg.HeadDim+2) + 1
		bytes := uint64(rows) * uint64(cfg.HeadCount) * uint64(values) * 4
		entries = append(entries, bufferSpec{&p.attentionSplit, bytes})
	}
	nextBlasEnabled := m.attentionBlasCapable
	if nextBlasEnabled {
		// Per-chunk reusable FP16 Q/K/V, attention-score, and PV matrices.
		// The bound keeps the default path from reserving an unbounded amount
		// of device memory for large KV pools.
		qElems := uint64(cfg.HeadCount) * uint64(rows) * uint64(cfg.HeadDim)
		kvElems := uint64(cfg.KVHeadCount) * uint64(m.capacity) * uint64(cfg.HeadDim)
		scoreElems := uint64(cfg.HeadCount) * uint64(rows) * uint64(m.capacity)
		bytes := 6*qElems + 4*kvElems + 6*scoreElems
		if bytes > maxAttentionBlasScratch {
			nextBlasEnabled = false
		} else {
			entries = append(entries, bufferSpec{&p.attentionBlas, bytes})
		}
	}
	// Q8_1 activations for the int8 prefill GEMM: one int8 value per element
	// and one float2 block scale pair per 32 values.
	entries = append(entries,
		bufferSpec{&p.xQ8, uint64(rows) * uint64(maxOutWidth)},
		bufferSpec{&p.xDS, uint64(rows) * ((uint64(maxOutWidth) + 31) / 32) * 8})
	allocFn := m.allocTransient
	if m.prefillAllocHook != nil {
		allocFn = m.prefillAllocHook
	}
	nextAll := make([]*hip.Buffer, 0, len(entries))
	for _, entry := range entries {
		buf, err := allocFn(entry.bytes)
		if err != nil {
			closeErr := closePrefillBufferList(nextAll)
			return fmt.Errorf("allocate prefill chunk buffer: %w", errors.Join(err, closeErr))
		}
		*entry.target = buf
		nextAll = append(nextAll, buf)
	}
	// Sync model stream before releasing old buffers (old cached plans are
	// invalidated by prefillGen only once new workspace is swapped in).
	if err := m.stream.Synchronize(); err != nil {
		return errors.Join(err, closePrefillBufferList(nextAll))
	}
	oldAll := m.prefillAll
	m.prefill = next
	m.prefillAll = nextAll
	m.attentionBlasEnabled = nextBlasEnabled
	m.prefillRows = rows
	m.prefillGen++

	var closeErr error
	for i := len(oldAll) - 1; i >= 0; i-- {
		closeErr = errors.Join(closeErr, oldAll[i].Close())
	}
	if closeErr != nil {
		return fmt.Errorf("prefill resize committed but closing old prefill buffers failed: %w", closeErr)
	}
	return nil
}

// lmHeadWeightName returns the bound LM head key from model output metadata.
// The map fallback only serves tests that construct Model literals directly.
func (m *Model) lmHeadWeightName() string {
	if m.outputName != "" {
		return m.outputName
	}
	if _, ok := m.weights["output.weight"]; ok {
		return "output.weight"
	}
	return "token_embd.weight"
}

func (m *Model) weight(name string) (weight, error) {
	w, ok := m.weights[name]
	if !ok {
		return weight{}, fmt.Errorf("missing device weight %q", name)
	}
	return w, nil
}

// CopyBlock copies one complete KV block for every full-attention layer. It is
// synchronous with the model stream and is used for private prefix blocks.
func (m *Model) CopyBlock(dst, src int) error {
	if dst < 0 || dst >= m.blocks || src < 0 || src >= m.blocks {
		return fmt.Errorf("gpu: KV block copy %d <- %d is out of range", dst, src)
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	rowBytes := uint64(m.blockSize) * m.kvRow
	dstOff := uint64(dst) * rowBytes
	srcOff := uint64(src) * rowBytes
	copies := 0
	for i := range m.poolK {
		if m.poolK[i] == nil {
			continue
		}
		if err := m.device.CopyBuffer(m.stream, m.poolK[i], dstOff, m.poolK[i], srcOff, rowBytes, nil); err != nil {
			return err
		}
		if err := m.device.CopyBuffer(m.stream, m.poolV[i], dstOff, m.poolV[i], srcOff, rowBytes, nil); err != nil {
			return err
		}
		copies++
	}
	if copies == 0 {
		return nil
	}
	return m.stream.Synchronize()
}

// Allocator returns the shared KV block allocator.
func (m *Model) Allocator() *memory.Allocator { return m.alloc }

// BlockSize returns the KV block size.
func (m *Model) BlockSize() int { return m.blockSize }

// VocabSize returns the model vocabulary size.
func (m *Model) VocabSize() int { return m.config.VocabSize }

// Capacity returns the maximum number of positions in the pool.
func (m *Model) Capacity() int { return m.capacity }

// Close releases the stream, device, and every allocation. Sessions must be
// closed first; Close rejects the call while any session is open.
func (m *Model) Close() error {
	if m == nil {
		return nil
	}
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if m.closed {
		return nil
	}
	if m.active != 0 {
		return fmt.Errorf("gpu: model still has %d open sessions", m.active)
	}
	m.closed = true
	var err error
	if m.stream != nil {
		err = m.stream.Synchronize()
	}
	for i := len(m.prefillAll) - 1; i >= 0; i-- {
		err = errors.Join(err, m.prefillAll[i].Close())
	}
	m.prefillAll = nil
	for i := len(m.all) - 1; i >= 0; i-- {
		err = errors.Join(err, m.all[i].Close())
	}
	m.all = nil
	if m.event != nil {
		err = errors.Join(err, m.event.Close())
	}
	if m.stream != nil {
		err = errors.Join(err, m.stream.Close())
	}
	if m.device != nil {
		err = errors.Join(err, m.device.Close())
	}
	return err
}
