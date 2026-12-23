//go:build hip && linux

package hip

/*
#include "yuuka_hip.h"
*/
import "C"

// Op codes from the yuuka_op_code enum. They are re-declared so non-cgo Go code
// and tests can name an operation instead of using a number.
const (
	OpGemv                 uint32 = uint32(C.YUUKA_OP_GEMV)
	OpRMSNorm              uint32 = uint32(C.YUUKA_OP_RMSNORM)
	OpL2Norm               uint32 = uint32(C.YUUKA_OP_L2NORM)
	OpGatedRMSNorm         uint32 = uint32(C.YUUKA_OP_GATED_RMSNORM)
	OpRoPE                 uint32 = uint32(C.YUUKA_OP_ROPE)
	OpAttention            uint32 = uint32(C.YUUKA_OP_ATTENTION)
	OpConv1D               uint32 = uint32(C.YUUKA_OP_CONV1D)
	OpGDN                  uint32 = uint32(C.YUUKA_OP_GDN)
	OpSiluMul              uint32 = uint32(C.YUUKA_OP_SILU_MUL)
	OpAdd                  uint32 = uint32(C.YUUKA_OP_ADD)
	OpCopy                 uint32 = uint32(C.YUUKA_OP_COPY)
	OpScale                uint32 = uint32(C.YUUKA_OP_SCALE)
	OpEmbedding            uint32 = uint32(C.YUUKA_OP_EMBEDDING)
	OpKVWrite              uint32 = uint32(C.YUUKA_OP_KV_WRITE)
	OpRMSNormHeads         uint32 = uint32(C.YUUKA_OP_RMSNORM_HEADS)
	OpGemm                 uint32 = uint32(C.YUUKA_OP_GEMM)
	OpAttentionPrefill     uint32 = uint32(C.YUUKA_OP_ATTENTION_PREFILL)
	OpRecurrentChunk       uint32 = uint32(C.YUUKA_OP_RECURRENT_CHUNK)
	OpCastF16              uint32 = uint32(C.YUUKA_OP_CAST_F16)
	OpMoERoute             uint32 = uint32(C.YUUKA_OP_MOE_ROUTE)
	OpMoEGateUp            uint32 = uint32(C.YUUKA_OP_MOE_GATE_UP)
	OpMoEDown              uint32 = uint32(C.YUUKA_OP_MOE_DOWN)
	OpMoEReduceAdd         uint32 = uint32(C.YUUKA_OP_MOE_REDUCE_ADD)
	OpGemmSwiglu           uint32 = uint32(C.YUUKA_OP_GEMM_SWIGLU)
	OpDequantF16           uint32 = uint32(C.YUUKA_OP_DEQUANT_F16)
	OpQuantQ8_1            uint32 = uint32(C.YUUKA_OP_QUANT_Q8_1)
	OpLMHead               uint32 = uint32(C.YUUKA_OP_LM_HEAD)
	OpGemvQ8_1             uint32 = uint32(C.YUUKA_OP_GEMV_Q8_1)
	OpRecurrentToken       uint32 = uint32(C.YUUKA_OP_RECURRENT_TOKEN)
	OpConvL2Norm           uint32 = uint32(C.YUUKA_OP_CONV_L2NORM)
	OpGemvResidual         uint32 = uint32(C.YUUKA_OP_GEMV_RESIDUAL)
	OpGemvPair             uint32 = uint32(C.YUUKA_OP_GEMV_PAIR)
	OpSiluMulQuantQ8_1     uint32 = uint32(C.YUUKA_OP_SILU_MUL_QUANT_Q8_1)
	OpMoESharedAdd         uint32 = uint32(C.YUUKA_OP_MOE_SHARED_ADD)
	OpPrefillQ8Pair        uint32 = uint32(C.YUUKA_OP_PREFILL_Q8_0_PAIR)
	OpHCReplicate          uint32 = uint32(C.YUUKA_OP_HC_REPLICATE)
	OpHCNorm               uint32 = uint32(C.YUUKA_OP_HC_NORM)
	OpHCScaleSiLU          uint32 = uint32(C.YUUKA_OP_HC_SCALE_SILU)
	OpHCReadMix            uint32 = uint32(C.YUUKA_OP_HC_READ_MIX)
	OpHCWriteCombine       uint32 = uint32(C.YUUKA_OP_HC_WRITE_COMBINE)
	OpHCWriteNorm          uint32 = uint32(C.YUUKA_OP_HC_WRITE_NORM)
	OpHCUpReadMix          uint32 = uint32(C.YUUKA_OP_HC_UP_READ_MIX)
	OpPLEDequant           uint32 = uint32(C.YUUKA_OP_PLE_DEQUANT)
	OpPLEGateMul           uint32 = uint32(C.YUUKA_OP_PLE_GATE_MUL)
	OpPLEConvAdd           uint32 = uint32(C.YUUKA_OP_PLE_CONV_ADD)
	OpQSAIndexerWrite      uint32 = uint32(C.YUUKA_OP_QSA_INDEXER_WRITE)
	OpQSASelect            uint32 = uint32(C.YUUKA_OP_QSA_SELECT)
	OpQSAAttention         uint32 = uint32(C.YUUKA_OP_QSA_ATTENTION)
	OpCastBF16             uint32 = uint32(C.YUUKA_OP_CAST_BF16)
	OpArgmax               uint32 = uint32(C.YUUKA_OP_ARGMAX)
	OpHCUpReadMixQ8        uint32 = uint32(C.YUUKA_OP_HC_UP_READ_MIX_Q8)
	OpHCNormQuantQ8        uint32 = uint32(C.YUUKA_OP_HC_NORM_QUANT_Q8)
	OpMoEReduceHCCombineQ8 uint32 = uint32(C.YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8)
	OpHCConcat             uint32 = uint32(C.YUUKA_OP_HC_CONCAT)
	OpDynamicAdvance       uint32 = uint32(C.YUUKA_OP_DYNAMIC_ADVANCE)
	OpHCWriteNormQuantQ8   uint32 = uint32(C.YUUKA_OP_HC_WRITE_NORM_QUANT_Q8)
	OpGemmSwigluQ8Tiled    uint32 = uint32(C.YUUKA_OP_GEMM_SWIGLU_Q8_TILED)
)

// opFlagTail mirrors YUUKA_OP_FLAG_TAIL.
const opFlagTail = 0x1

// MaxOpCode is the highest op code the bound ABI declares. Codes retired in
// ABI 51 are numeric holes and map to "unknown" with zero opRoles.
const MaxOpCode = OpGemmSwigluQ8Tiled

// Route selectors from yuuka_route. A route is meaningful only on the opcode
// that documents it; zero is always that opcode's generic route.
const (
	RouteMoEGrouped   uint32 = 0
	RouteMoEGroupedWS uint32 = 1
	RouteMoEQ8        uint32 = 2
	RouteMoEMMQ       uint32 = 3
	RouteMoEF16       uint32 = 4
	RouteMoESelected  uint32 = 5
	RouteLMHeadWide   uint32 = 1

	RouteGemvBatch             uint32 = 1
	RouteRMSNormBatch          uint32 = 1
	RouteRMSNormHeadsBatch     uint32 = 1
	RouteRoPEBatch             uint32 = 1
	RouteEmbeddingBatch        uint32 = 1
	RouteKVWriteBatch          uint32 = 1
	RouteKVWritePaged          uint32 = 2
	RouteKVWritePagedBatch     uint32 = 3
	RouteAttentionPaged        uint32 = 1
	RouteAttentionPrefillPaged uint32 = 1
	RouteMoERouteSelected      uint32 = 1
	RouteGemmF16Legacy         uint32 = 1
	// RouteHCMixLegacy keeps the pre-P5.2 lane-shuffle HC up/read-mix
	// epilogue; route 0 runs the staged vectorized epilogue.
	RouteHCMixLegacy uint32 = 1
	// RouteQSALegacy keeps the pre-P5.3 dense WMMA and four-query sparse QSA
	// routes; route 0 runs the software-pipelined packed tiles with the
	// pre-budget dense split.
	RouteQSALegacy uint32 = 1
	// RouteQSAPipeUnsplit keeps the P5.3 software-pipelined packed tiles but
	// runs a window crossing the selection budget through one whole-window
	// dense or sparse choice. A/B measurement only.
	RouteQSAPipeUnsplit uint32 = 2
	// RouteGDNRowSplit selects the fused per-value-head row-split recurrent
	// chunk kernel; route 0 keeps the existing chunk/prepared/split-register
	// selection.
	RouteGDNRowSplit uint32 = 1
	// RoutePrefillPairWide selects the 64-output paired prefill kernel that
	// computes 32 channels of both matrices per wave, shares one activation
	// operand, and packs generic decoded spans directly into the WMMA operand
	// layout; route 0 keeps the 16-channel-per-matrix kernel. Both routes are
	// bit-identical.
	RoutePrefillPairWide uint32 = 1
)

// OpRole names what a plan operation holds in one of its buffer slots. The role
// is a property of the ABI opcode, so it is recorded once per code in opRoles
// instead of at every Add* call site.
type OpRole string

const (
	// RoleUnused marks a slot the operation does not read or write.
	RoleUnused OpRole = ""
	// RoleWeight is a packed matrix or a per-channel scale the kernel reads.
	RoleWeight OpRole = "weight"
	// RoleActivation is an FP32 input the kernel reads without writing it.
	RoleActivation OpRole = "activation"
	// RoleAccumulator is an FP32 input the kernel reads and writes in place.
	RoleAccumulator OpRole = "accumulator"
	// RoleOutput is the destination the kernel writes.
	RoleOutput OpRole = "output"
	// RoleState is persistent per-request state such as the gated delta-net
	// matrix or the conv1d history.
	RoleState OpRole = "state"
	// RolePool is paged KV pool storage.
	RolePool OpRole = "pool"
	// RoleTable is an index list: a block table or a token id buffer.
	RoleTable OpRole = "table"
	// RoleScratch is a staging buffer whose contents are not an output.
	RoleScratch OpRole = "scratch"
	// RoleControl is routing data such as per-expert counts or slot lists.
	RoleControl OpRole = "control"
)

// OpInfo is the Go-side shadow of one planned device operation. The plan keeps
// it next to the opaque C plan so diagnostic tooling can name an operation and
// the buffers it touches without a C ABI change. It carries the fields the
// attribution needs, not a copy of the whole yuuka_op.
type OpInfo struct {
	// Index is the submission index of the operation in the plan.
	Index int
	// Code is the yuuka_op_code of the operation.
	Code uint32
	// Flags is the yuuka_op flags word, including YUUKA_OP_FLAG_TAIL.
	Flags uint32
	// Route is the yuuka_route selector of the operation.
	Route uint32
	// N is the dimension block the ABI passes to the kernel.
	N [6]int64
	// U is the selector block: dtype, GEMM path, capacity, or block size
	// depending on the operation.
	U [4]uint32
	// Bufs identifies buf[0..2] with Buffer.ID so a caller can map a slot back
	// to the tensor it reads. Zero means the slot is unused. The values are
	// diagnostics-only identities and must not be dereferenced.
	Bufs [3]uintptr
	// Slots is the full buf[0..15] block, including the fused slots past the
	// first three. It exists so a differential check can compare every buffer
	// slot an operation carries.
	Slots [16]uintptr
	// Offsets is the byte offset of every buffer slot, matching Slots.
	Offsets [16]uint64
	// Roles names the semantics of buf[0..2].
	Roles [3]OpRole
}

// Name returns the ABI name of the operation, including the variant name of a
// non-default route.
func (o OpInfo) Name() string { return OpRouteName(o.Code, o.Route) }

// Tail reports whether the operation belongs to the output tail, which an
// Execute call can skip.
func (o OpInfo) Tail() bool { return o.Flags&opFlagTail != 0 }

// OpName returns the short ABI name of an op code without a route. The names
// match the columns of the attribution tables in docs/benchmarks/qwen3.5_4b.md.
func OpName(code uint32) string { return OpRouteName(code, 0) }

// OpRouteName returns the short ABI name of an op code under a route. A
// non-default route keeps the name the variant opcode had before ABI 34 folded
// it into the base opcode, so the attribution tables stay stable.
func OpRouteName(code, route uint32) string {
	switch code {
	case OpGemv:
		if route == RouteGemvBatch {
			return "gemv_batch"
		}
	case OpRMSNorm:
		if route == RouteRMSNormBatch {
			return "rmsnorm_batch"
		}
	case OpRMSNormHeads:
		if route == RouteRMSNormHeadsBatch {
			return "rmsnorm_heads_batch"
		}
	case OpRoPE:
		if route == RouteRoPEBatch {
			return "rope_batch"
		}
	case OpEmbedding:
		if route == RouteEmbeddingBatch {
			return "embedding_batch"
		}
	case OpKVWrite:
		switch route {
		case RouteKVWriteBatch:
			return "kv_write_batch"
		case RouteKVWritePaged:
			return "kv_write_paged"
		case RouteKVWritePagedBatch:
			return "kv_write_batch_paged"
		}
	case OpAttention:
		if route == RouteAttentionPaged {
			return "attention_paged"
		}
	case OpAttentionPrefill:
		if route == RouteAttentionPrefillPaged {
			return "attention_prefill_paged"
		}
	case OpMoERoute:
		if route == RouteMoERouteSelected {
			return "moe_route_selected"
		}
	case OpMoEGateUp:
		switch route {
		case RouteMoEGroupedWS:
			return "moe_gate_up_grouped_ws"
		case RouteMoEQ8:
			return "moe_gate_up_q8"
		case RouteMoEMMQ:
			return "moe_gate_up_mmq"
		case RouteMoEF16:
			return "moe_gate_up_f16"
		case RouteMoESelected:
			return "moe_gate_up_selected"
		}
	case OpMoEDown:
		switch route {
		case RouteMoEGroupedWS:
			return "moe_down_grouped_ws"
		case RouteMoEQ8:
			return "moe_down_q8"
		case RouteMoEMMQ:
			return "moe_down_mmq"
		case RouteMoEF16:
			return "moe_down_f16"
		case RouteMoESelected:
			return "moe_down_selected"
		}
	case OpLMHead:
		if route == RouteLMHeadWide {
			return "lm_head_ws"
		}
	}
	return baseOpName(code)
}

// baseOpName returns the short ABI name of an op code without a route.
func baseOpName(code uint32) string {
	switch code {
	case OpGemv:
		return "gemv"
	case OpRMSNorm:
		return "rmsnorm"
	case OpL2Norm:
		return "l2norm"
	case OpGatedRMSNorm:
		return "gated_rmsnorm"
	case OpRoPE:
		return "rope"
	case OpAttention:
		return "attention"
	case OpConv1D:
		return "conv1d"
	case OpGDN:
		return "gdn"
	case OpSiluMul:
		return "silu_mul"
	case OpAdd:
		return "add"
	case OpCopy:
		return "copy"
	case OpScale:
		return "scale"
	case OpEmbedding:
		return "embedding"
	case OpKVWrite:
		return "kv_write"
	case OpRMSNormHeads:
		return "rmsnorm_heads"
	case OpGemm:
		return "gemm"
	case OpAttentionPrefill:
		return "attention_prefill"
	case OpRecurrentChunk:
		return "recurrent_chunk"
	case OpCastF16:
		return "cast_f16"
	case OpCastBF16:
		return "cast_bf16"
	case OpMoERoute:
		return "moe_route"
	case OpMoEGateUp:
		return "moe_gate_up"
	case OpMoEDown:
		return "moe_down"
	case OpMoEReduceAdd:
		return "moe_reduce_add"
	case OpGemmSwiglu:
		return "gemm_swiglu"
	case OpDequantF16:
		return "dequant_f16"
	case OpQuantQ8_1:
		return "quant_q8_1"
	case OpLMHead:
		return "lm_head"
	case OpArgmax:
		return "argmax"
	case OpGemvQ8_1:
		return "gemv_q8_1"
	case OpRecurrentToken:
		return "recurrent_token"
	case OpConvL2Norm:
		return "conv_l2norm"
	case OpGemvResidual:
		return "gemv_residual"
	case OpGemvPair:
		return "gemv_pair"
	case OpSiluMulQuantQ8_1:
		return "silu_mul_quant_q8_1"
	case OpMoESharedAdd:
		return "moe_shared_add"
	case OpPLEDequant:
		return "ple_dequant"
	case OpPLEGateMul:
		return "ple_gate_mul"
	case OpPLEConvAdd:
		return "ple_conv_add"
	case OpQSAIndexerWrite:
		return "qsa_indexer_write"
	case OpQSASelect:
		return "qsa_select"
	case OpQSAAttention:
		return "qsa_attention"
	case OpHCReplicate:
		return "hc_replicate"
	case OpHCNorm:
		return "hc_norm"
	case OpHCScaleSiLU:
		return "hc_scale_silu"
	case OpHCReadMix:
		return "hc_read_mix"
	case OpHCWriteCombine:
		return "hc_write_combine"
	case OpHCWriteNorm:
		return "hc_write_norm"
	case OpHCUpReadMix:
		return "hc_up_read_mix"
	case OpHCUpReadMixQ8:
		return "hc_up_read_mix_q8"
	case OpHCNormQuantQ8:
		return "hc_norm_quant_q8"
	case OpHCWriteNormQuantQ8:
		return "hc_write_norm_quant_q8"
	case OpMoEReduceHCCombineQ8:
		return "moe_reduce_hc_combine_q8"
	case OpHCConcat:
		return "hc_concat"
	case OpDynamicAdvance:
		return "dynamic_advance"
	case OpPrefillQ8Pair:
		return "prefill_q8_0_pair"
	case OpGemmSwigluQ8Tiled:
		return "gemm_swiglu_q8_tiled"
	default:
		return "unknown"
	}
}

// opRoles returns the buffer roles of an op code under a route. The order
// follows the buffer indices each launcher reads in backend/hip/bridge/*.cpp.
// Base opcodes resolve route-specific roles when their buffers differ by route.
func opRoles(code, route uint32) [3]OpRole {
	switch code {
	case OpGemv, OpLMHead, OpGemvResidual:
		return [3]OpRole{RoleWeight, RoleActivation, RoleOutput}
	case OpGemvPair, OpPrefillQ8Pair:
		// Two weight matrices and their shared input; the outputs are buf[3]
		// and buf[4].
		return [3]OpRole{RoleWeight, RoleWeight, RoleActivation}
	case OpGemvQ8_1:
		// Weights, Q8_1 digits, and their block scales; the output is buf[3].
		return [3]OpRole{RoleWeight, RoleActivation, RoleScratch}
	case OpRMSNorm, OpRMSNormHeads:
		return [3]OpRole{RoleActivation, RoleWeight, RoleOutput}
	case OpL2Norm:
		return [3]OpRole{RoleActivation, RoleUnused, RoleOutput}
	case OpGatedRMSNorm:
		return [3]OpRole{RoleActivation, RoleWeight, RoleActivation}
	case OpRoPE, OpScale:
		return [3]OpRole{RoleAccumulator, RoleUnused, RoleUnused}
	case OpAttention:
		if route == RouteAttentionPaged {
			// q, k pool, v pool, out, scores, table.
			return [3]OpRole{RoleActivation, RolePool, RolePool}
		}
		// q, k, v, out, scores: the first three slots are all activation rows
		// and the scores buffer is scratch.
		return [3]OpRole{RoleActivation, RoleActivation, RoleActivation}
	case OpConv1D:
		return [3]OpRole{RoleState, RoleWeight, RoleActivation}
	case OpGDN:
		// state, q, k, v, alpha, beta, dt, a, out.
		return [3]OpRole{RoleState, RoleActivation, RoleActivation}
	case OpRecurrentToken:
		// state, q, k, v, alpha, beta, dt, a, out, norm weight, gate.
		return [3]OpRole{RoleState, RoleActivation, RoleActivation}
	case OpConvL2Norm:
		// conv state, conv weights, qkv, out.
		return [3]OpRole{RoleState, RoleWeight, RoleActivation}
	case OpSiluMul, OpSiluMulQuantQ8_1:
		return [3]OpRole{RoleActivation, RoleActivation, RoleOutput}
	case OpAdd:
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleUnused}
	case OpCopy:
		return [3]OpRole{RoleOutput, RoleActivation, RoleUnused}
	case OpEmbedding:
		if route == RouteEmbeddingBatch {
			// weight table, out, token ids.
			return [3]OpRole{RoleWeight, RoleOutput, RoleTable}
		}
		return [3]OpRole{RoleWeight, RoleOutput, RoleUnused}
	case OpKVWrite:
		// k, v, k cache, v cache.
		return [3]OpRole{RoleActivation, RoleActivation, RolePool}
	case OpGemm:
		// weights, x, out, fp16 scratch.
		return [3]OpRole{RoleWeight, RoleActivation, RoleOutput}
	case OpAttentionPrefill:
		return [3]OpRole{RoleActivation, RolePool, RolePool}
	case OpRecurrentChunk:
		// The exact slot list is in AddRecurrentChunkAt: state in, state out,
		// then the per-token inputs.
		return [3]OpRole{RoleState, RoleState, RoleActivation}
	case OpCastF16, OpCastBF16, OpDequantF16:
		return [3]OpRole{RoleActivation, RoleOutput, RoleUnused}
	case OpMoERoute:
		if route == RouteMoERouteSelected {
			// logits, then the selected ids and normalized weights.
			return [3]OpRole{RoleActivation, RoleControl, RoleOutput}
		}
		// activation first, then the expert weights.
		return [3]OpRole{RoleActivation, RoleWeight, RoleWeight}
	case OpMoEGateUp:
		if route == RouteMoESelected {
			// norm, ids, gate weights, up weights.
			return [3]OpRole{RoleActivation, RoleControl, RoleWeight}
		}
		// activation first, then the expert weights.
		return [3]OpRole{RoleActivation, RoleWeight, RoleWeight}
	case OpPLEDequant:
		return [3]OpRole{RoleWeight, RoleOutput, RoleUnused}
	case OpPLEGateMul:
		return [3]OpRole{RoleActivation, RoleActivation, RoleActivation}
	case OpPLEConvAdd:
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleActivation}
	case OpQSAIndexerWrite:
		return [3]OpRole{RoleActivation, RoleWeight, RoleState}
	case OpQSASelect:
		return [3]OpRole{RoleActivation, RolePool, RoleTable}
	case OpQSAAttention:
		return [3]OpRole{RoleActivation, RolePool, RolePool}
	case OpHCReplicate:
		return [3]OpRole{RoleActivation, RoleOutput, RoleUnused}
	case OpHCNorm:
		return [3]OpRole{RoleActivation, RoleWeight, RoleOutput}
	case OpHCScaleSiLU:
		return [3]OpRole{RoleAccumulator, RoleUnused, RoleUnused}
	case OpHCReadMix:
		return [3]OpRole{RoleActivation, RoleActivation, RoleOutput}
	case OpHCWriteCombine, OpHCWriteNorm:
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleActivation}
	case OpHCUpReadMix:
		return [3]OpRole{RoleWeight, RoleActivation, RoleActivation}
	case OpHCUpReadMixQ8:
		// out, low-rank input, packed up weights.
		return [3]OpRole{RoleOutput, RoleActivation, RoleWeight}
	case OpHCNormQuantQ8:
		// residual, norm weights, packed injection weights; scales and the
		// Q8_1 digits follow.
		return [3]OpRole{RoleActivation, RoleWeight, RoleWeight}
	case OpHCWriteNormQuantQ8:
		// residual in place, sublayer output, and the sublayer injection gates.
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleActivation}
	case OpHCConcat:
		return [3]OpRole{RoleActivation, RoleActivation, RoleOutput}
	case OpMoEReduceHCCombineQ8:
		// residual in place, expert rows, routing weights; the shared expert,
		// the sublayer gate, and the next mixer's norm/quant outputs follow.
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleControl}
	case OpMoEDown:
		if route == RouteMoESelected {
			// act, ids, down weights, out.
			return [3]OpRole{RoleActivation, RoleControl, RoleWeight}
		}
		// activation, weights, counts, assignment, out.
		return [3]OpRole{RoleActivation, RoleWeight, RoleControl}
	case OpMoEReduceAdd:
		return [3]OpRole{RoleAccumulator, RoleOutput, RoleWeight}
	case OpMoESharedAdd:
		// x, shared-expert output, gate vector.
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleWeight}
	case OpGemmSwiglu, OpGemmSwigluQ8Tiled:
		// gate weights, up weights, x (or Q8_1 digits), out.
		return [3]OpRole{RoleWeight, RoleWeight, RoleActivation}
	case OpQuantQ8_1:
		return [3]OpRole{RoleActivation, RoleOutput, RoleOutput}
	case OpArgmax:
		// logits, token output, optional maximum-value output.
		return [3]OpRole{RoleActivation, RoleOutput, RoleOutput}
	case OpDynamicAdvance:
		// Graph-only device position update; the op has no buffer slots.
		return [3]OpRole{}
	default:
		return [3]OpRole{}
	}
}
