//go:build hip && linux

package route

// GemmPath selects the prefill GEMM implementation recorded in the plan.
type GemmPath uint32

// F32RouterSchedule selects the kernel form of the native F32 GEMM recorded in
// the plan's u[2]. It is explicit: 0 is rejected.
type F32RouterSchedule uint32

const (
	// F32ScheduleScalar is the dense scalar kernel. It serves every shape.
	F32ScheduleScalar F32RouterSchedule = 1
	// F32ScheduleTile64RowFirst is the 64x64 router tile with the row-major
	// grid, which keeps the cold weight matrix resident.
	F32ScheduleTile64RowFirst F32RouterSchedule = 2
	// F32ScheduleTile64ColumnFirst is the 64x64 router tile with the
	// column-major grid, which keeps the activation resident.
	F32ScheduleTile64ColumnFirst F32RouterSchedule = 3
	// F32ScheduleWide104 is the wide 104x256 router tile.
	F32ScheduleWide104 F32RouterSchedule = 4
)

// The measured router-cell rules the plan and the native validator share. They
// mirror YUUKA_F32_ROUTER_* in yuuka_types.h.
const (
	F32RouterMaxRows     = 16384
	F32RouterWideMinRows = 256
	F32RouterOrderRows   = 512
	F32RouterAlign       = 16
)

const (
	// GemmAuto is the request to resolve the measured path for the dtype. The
	// planner resolves it through engine/gpu/route.SelectGemmPath before
	// planning, and the backend rejects it explicitly, so a plan never carries
	// it and yuuka_plan_add rejects it too.
	GemmAuto GemmPath = 0
	// GemmWMMA is the custom rocWMMA kernel with FP32 activations.
	GemmWMMA GemmPath = 2
	// GemmMMQ is the int8 route: K-quant or IQ4 weights, Q8_1 activations, and
	// exact int32 accumulation with FP32 weight scales. It needs the Q8_1
	// activation and scale buffers, so it is only appended with AddGemmMmqAt.
	GemmMMQ GemmPath = 3
	// GemmF16 is the prefill-only wide WMMA route: Q8_0, BF16, F16, Q4_K, Q5_K,
	// Q6_K, or IQ4_XS weights decoded to F16 in shared memory, FP32 activations,
	// a 128- or 256-channel by 128-token tile, and FP32 output. It is
	// gfx1151-only and needs at least 128 rows with K%64 and N%128 == 0.
	// AddGemmF16ActAt is the fused form that reads an F16 activation copy.
	GemmF16 GemmPath = 5
	// GemmF32Native is the native FP32 kernel with FP32 activations: the scalar
	// dense form, or the measured 2048->256 router tile when the plan's
	// schedule selects one. It requires F32 weights.
	GemmF32Native GemmPath = 6
	// GemmBF16Native is the native BF16 kernel with FP32 activations. It
	// requires BF16 weights.
	GemmBF16Native GemmPath = 7
)

// MaxLMHeadRows is the row-block cap of the streaming LM head kernel. The
// prefill tail uses one row, and speculative verification uses at most one row
// per draft token, which is the same cap.
const MaxLMHeadRows = 16

// MaxLMHeadWSRows is the row-block cap of the weight-staged multi-row
// streaming kernel. It bounds one prefill submission, not a 16-row group.
const MaxLMHeadWSRows = 512

// MMQDirectAlign is the address alignment the direct int8 tile requires for
// its weight and activation spans: it reads them with 16-byte vector loads.
// Device allocations are 16-byte aligned, so a byte offset that is not a
// multiple of 16 rules the route out.
const MMQDirectAlign = 16

// MMQDirectDecision is the fully resolved direct-route decision for one int8
// MMQ GEMM. The Go planner writes the concrete values into the plan op
// (n[3]=Direct, u[2]=TileJ, u[3]=Swizzle); the native bridge executes them
// without consulting a measured-shape table.
type MMQDirectDecision struct {
	Direct  bool
	TileJ   uint32
	Swizzle bool
}
