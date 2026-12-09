//go:build hip && linux

package hip

/*
#include "yuuka_hip.h"
*/
import "C"

// Op codes from the yuuka_op_code enum. They are re-declared so non-cgo Go code
// and tests can name an operation instead of using a number.
const (
	OpGemv                  uint32 = uint32(C.YUUKA_OP_GEMV)
	OpRMSNorm               uint32 = uint32(C.YUUKA_OP_RMSNORM)
	OpL2Norm                uint32 = uint32(C.YUUKA_OP_L2NORM)
	OpGatedRMSNorm          uint32 = uint32(C.YUUKA_OP_GATED_RMSNORM)
	OpRoPE                  uint32 = uint32(C.YUUKA_OP_ROPE)
	OpAttention             uint32 = uint32(C.YUUKA_OP_ATTENTION)
	OpConv1D                uint32 = uint32(C.YUUKA_OP_CONV1D)
	OpGDN                   uint32 = uint32(C.YUUKA_OP_GDN)
	OpSiluMul               uint32 = uint32(C.YUUKA_OP_SILU_MUL)
	OpAdd                   uint32 = uint32(C.YUUKA_OP_ADD)
	OpCopy                  uint32 = uint32(C.YUUKA_OP_COPY)
	OpScale                 uint32 = uint32(C.YUUKA_OP_SCALE)
	OpEmbedding             uint32 = uint32(C.YUUKA_OP_EMBEDDING)
	OpKVWrite               uint32 = uint32(C.YUUKA_OP_KV_WRITE)
	OpRMSNormHeads          uint32 = uint32(C.YUUKA_OP_RMSNORM_HEADS)
	OpGemm                  uint32 = uint32(C.YUUKA_OP_GEMM)
	OpGemvBatch             uint32 = uint32(C.YUUKA_OP_GEMV_BATCH)
	OpRMSNormBatch          uint32 = uint32(C.YUUKA_OP_RMSNORM_BATCH)
	OpRMSNormHeadsBatch     uint32 = uint32(C.YUUKA_OP_RMSNORM_HEADS_BATCH)
	OpRoPEBatch             uint32 = uint32(C.YUUKA_OP_ROPE_BATCH)
	OpKVWriteBatch          uint32 = uint32(C.YUUKA_OP_KV_WRITE_BATCH)
	OpAttentionPrefill      uint32 = uint32(C.YUUKA_OP_ATTENTION_PREFILL)
	OpRecurrentChunk        uint32 = uint32(C.YUUKA_OP_RECURRENT_CHUNK)
	OpEmbeddingBatch        uint32 = uint32(C.YUUKA_OP_EMBEDDING_BATCH)
	OpCastF16               uint32 = uint32(C.YUUKA_OP_CAST_F16)
	OpKVWritePaged          uint32 = uint32(C.YUUKA_OP_KV_WRITE_PAGED)
	OpAttentionPaged        uint32 = uint32(C.YUUKA_OP_ATTENTION_PAGED)
	OpKVWriteBatchPaged     uint32 = uint32(C.YUUKA_OP_KV_WRITE_BATCH_PAGED)
	OpAttentionPrefillPaged uint32 = uint32(C.YUUKA_OP_ATTENTION_PREFILL_PAGED)
	OpMoERoute              uint32 = uint32(C.YUUKA_OP_MOE_ROUTE)
	OpMoEGateUp             uint32 = uint32(C.YUUKA_OP_MOE_GATE_UP)
	OpMoEDown               uint32 = uint32(C.YUUKA_OP_MOE_DOWN)
	OpMoEReduceAdd          uint32 = uint32(C.YUUKA_OP_MOE_REDUCE_ADD)
	OpGemmSwiglu            uint32 = uint32(C.YUUKA_OP_GEMM_SWIGLU)
	OpDequantF16            uint32 = uint32(C.YUUKA_OP_DEQUANT_F16)
	OpQuantQ8_1             uint32 = uint32(C.YUUKA_OP_QUANT_Q8_1)
	OpLMHead                uint32 = uint32(C.YUUKA_OP_LM_HEAD)
	OpGemvQ8_1              uint32 = uint32(C.YUUKA_OP_GEMV_Q8_1)
	OpRecurrentToken        uint32 = uint32(C.YUUKA_OP_RECURRENT_TOKEN)
	OpConvL2Norm            uint32 = uint32(C.YUUKA_OP_CONV_L2NORM)
	OpGemvResidual          uint32 = uint32(C.YUUKA_OP_GEMV_RESIDUAL)
	OpGemvPair              uint32 = uint32(C.YUUKA_OP_GEMV_PAIR)
	OpSiluMulQuantQ8_1      uint32 = uint32(C.YUUKA_OP_SILU_MUL_QUANT_Q8_1)
	OpMoEGateUpSelected     uint32 = uint32(C.YUUKA_OP_MOE_GATE_UP_SELECTED)
	OpMoEDownSelected       uint32 = uint32(C.YUUKA_OP_MOE_DOWN_SELECTED)
	OpMoESharedAdd          uint32 = uint32(C.YUUKA_OP_MOE_SHARED_ADD)
	OpMoEGateUpQ8           uint32 = uint32(C.YUUKA_OP_MOE_GATE_UP_Q8)
	OpMoEDownQ8             uint32 = uint32(C.YUUKA_OP_MOE_DOWN_Q8)
	OpMoEGateUpMMQ          uint32 = uint32(C.YUUKA_OP_MOE_GATE_UP_MMQ)
	OpMoEDownMMQ            uint32 = uint32(C.YUUKA_OP_MOE_DOWN_MMQ)
	OpMoERouteSelected      uint32 = uint32(C.YUUKA_OP_MOE_ROUTE_SELECTED)
	OpPrefillQ8Pair         uint32 = uint32(C.YUUKA_OP_PREFILL_Q8_0_PAIR)
	OpHCReplicate           uint32 = uint32(C.YUUKA_OP_HC_REPLICATE)
	OpHCNorm                uint32 = uint32(C.YUUKA_OP_HC_NORM)
	OpHCScaleSiLU           uint32 = uint32(C.YUUKA_OP_HC_SCALE_SILU)
	OpHCReadMix             uint32 = uint32(C.YUUKA_OP_HC_READ_MIX)
	OpHCWriteCombine        uint32 = uint32(C.YUUKA_OP_HC_WRITE_COMBINE)
	OpHCWriteNorm           uint32 = uint32(C.YUUKA_OP_HC_WRITE_NORM)
	OpHCUpReadMix           uint32 = uint32(C.YUUKA_OP_HC_UP_READ_MIX)
	OpPLEDequant            uint32 = uint32(C.YUUKA_OP_PLE_DEQUANT)
	OpPLEGateMul            uint32 = uint32(C.YUUKA_OP_PLE_GATE_MUL)
	OpPLEConvAdd            uint32 = uint32(C.YUUKA_OP_PLE_CONV_ADD)
	OpQSAIndexerWrite       uint32 = uint32(C.YUUKA_OP_QSA_INDEXER_WRITE)
	OpQSASelect             uint32 = uint32(C.YUUKA_OP_QSA_SELECT)
	OpQSAAttention          uint32 = uint32(C.YUUKA_OP_QSA_ATTENTION)
	OpCastBF16              uint32 = uint32(C.YUUKA_OP_CAST_BF16)
	OpLMHeadWS              uint32 = uint32(C.YUUKA_OP_LM_HEAD_WS)
	OpMoEGateUpGroupedWS    uint32 = uint32(C.YUUKA_OP_MOE_GATE_UP_GROUPED_WS)
	OpMoEDownGroupedWS      uint32 = uint32(C.YUUKA_OP_MOE_DOWN_GROUPED_WS)
	OpArgmax                uint32 = uint32(C.YUUKA_OP_ARGMAX)
	OpMoEGateUpF16          uint32 = uint32(C.YUUKA_OP_MOE_GATE_UP_F16)
	OpMoEDownF16            uint32 = uint32(C.YUUKA_OP_MOE_DOWN_F16)
	OpHCUpReadMixQ8         uint32 = uint32(C.YUUKA_OP_HC_UP_READ_MIX_Q8)
	OpHCNormQuantQ8         uint32 = uint32(C.YUUKA_OP_HC_NORM_QUANT_Q8)
	OpMoEReduceHCCombineQ8  uint32 = uint32(C.YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8)
)

// opFlagTail mirrors YUUKA_OP_FLAG_TAIL.
const opFlagTail = 0x1

// MaxOpCode is the highest op code the bound ABI declares. The shadow covers
// every code in 1..MaxOpCode, and opinfo_test.go fails when one of them has no
// name or role.
const MaxOpCode = OpMoEReduceHCCombineQ8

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

// Name returns the ABI name of the operation code.
func (o OpInfo) Name() string { return OpName(o.Code) }

// Tail reports whether the operation belongs to the output tail, which an
// Execute call can skip.
func (o OpInfo) Tail() bool { return o.Flags&opFlagTail != 0 }

// OpName returns the short ABI name of an op code. The names match the columns
// of the attribution tables in docs/benchmarks/qwen3.5_4b.md.
func OpName(code uint32) string {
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
	case OpGemvBatch:
		return "gemv_batch"
	case OpRMSNormBatch:
		return "rmsnorm_batch"
	case OpRMSNormHeadsBatch:
		return "rmsnorm_heads_batch"
	case OpRoPEBatch:
		return "rope_batch"
	case OpKVWriteBatch:
		return "kv_write_batch"
	case OpAttentionPrefill:
		return "attention_prefill"
	case OpRecurrentChunk:
		return "recurrent_chunk"
	case OpEmbeddingBatch:
		return "embedding_batch"
	case OpCastF16:
		return "cast_f16"
	case OpCastBF16:
		return "cast_bf16"
	case OpKVWritePaged:
		return "kv_write_paged"
	case OpAttentionPaged:
		return "attention_paged"
	case OpKVWriteBatchPaged:
		return "kv_write_batch_paged"
	case OpAttentionPrefillPaged:
		return "attention_prefill_paged"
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
	case OpLMHeadWS:
		return "lm_head_ws"
	case OpMoEGateUpGroupedWS:
		return "moe_gate_up_grouped_ws"
	case OpMoEDownGroupedWS:
		return "moe_down_grouped_ws"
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
	case OpMoEGateUpSelected:
		return "moe_gate_up_selected"
	case OpMoEDownSelected:
		return "moe_down_selected"
	case OpMoESharedAdd:
		return "moe_shared_add"
	case OpMoEGateUpQ8:
		return "moe_gate_up_q8"
	case OpMoEDownQ8:
		return "moe_down_q8"
	case OpMoEGateUpMMQ:
		return "moe_gate_up_mmq"
	case OpMoEDownMMQ:
		return "moe_down_mmq"
	case OpMoEGateUpF16:
		return "moe_gate_up_f16"
	case OpMoEDownF16:
		return "moe_down_f16"
	case OpMoERouteSelected:
		return "moe_route_selected"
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
	case OpMoEReduceHCCombineQ8:
		return "moe_reduce_hc_combine_q8"
	case OpPrefillQ8Pair:
		return "prefill_q8_0_pair"
	default:
		return "unknown"
	}
}

// opRoles returns the buffer roles of an op code. The order follows the buffer
// indices each launcher reads in backend/hip/bridge/bridge.cpp.
func opRoles(code uint32) [3]OpRole {
	switch code {
	case OpGemv, OpGemvBatch, OpLMHead, OpLMHeadWS, OpGemvResidual:
		return [3]OpRole{RoleWeight, RoleActivation, RoleOutput}
	case OpGemvPair, OpPrefillQ8Pair:
		// Two weight matrices and their shared input; the outputs are buf[3]
		// and buf[4].
		return [3]OpRole{RoleWeight, RoleWeight, RoleActivation}
	case OpGemvQ8_1:
		// Weights, Q8_1 digits, and their block scales; the output is buf[3].
		return [3]OpRole{RoleWeight, RoleActivation, RoleScratch}
	case OpRMSNorm, OpRMSNormHeads, OpRMSNormBatch, OpRMSNormHeadsBatch:
		return [3]OpRole{RoleActivation, RoleWeight, RoleOutput}
	case OpL2Norm:
		return [3]OpRole{RoleActivation, RoleUnused, RoleOutput}
	case OpGatedRMSNorm:
		return [3]OpRole{RoleActivation, RoleWeight, RoleActivation}
	case OpRoPE, OpRoPEBatch, OpScale:
		return [3]OpRole{RoleAccumulator, RoleUnused, RoleUnused}
	case OpAttention:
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
		return [3]OpRole{RoleWeight, RoleOutput, RoleUnused}
	case OpKVWrite, OpKVWriteBatch:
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
	case OpEmbeddingBatch:
		return [3]OpRole{RoleWeight, RoleOutput, RoleTable}
	case OpCastF16, OpCastBF16, OpDequantF16:
		return [3]OpRole{RoleActivation, RoleOutput, RoleUnused}
	case OpKVWritePaged, OpKVWriteBatchPaged:
		// k, v, k pool, v pool, table.
		return [3]OpRole{RoleActivation, RoleActivation, RolePool}
	case OpAttentionPaged, OpAttentionPrefillPaged:
		// q, k pool, v pool, out, scores, table.
		return [3]OpRole{RoleActivation, RolePool, RolePool}
	case OpMoERoute, OpMoEGateUp, OpMoEGateUpGroupedWS:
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
	case OpMoEReduceHCCombineQ8:
		// residual in place, expert rows, routing weights; the shared expert,
		// the sublayer gate, and the next mixer's norm/quant outputs follow.
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleControl}
	case OpMoERouteSelected:
		// logits, then the selected ids and normalized weights.
		return [3]OpRole{RoleActivation, RoleControl, RoleOutput}
	case OpMoEDown, OpMoEDownGroupedWS:
		// activation, weights, counts, assignment, out.
		return [3]OpRole{RoleActivation, RoleWeight, RoleControl}
	case OpMoEReduceAdd:
		return [3]OpRole{RoleAccumulator, RoleOutput, RoleWeight}
	case OpMoEGateUpSelected:
		// norm, ids, gate weights; the id list is routing control data.
		return [3]OpRole{RoleActivation, RoleControl, RoleWeight}
	case OpMoEDownSelected:
		// act, ids, down weights.
		return [3]OpRole{RoleActivation, RoleControl, RoleWeight}
	case OpMoESharedAdd:
		// x, shared-expert output, gate vector.
		return [3]OpRole{RoleAccumulator, RoleActivation, RoleWeight}
	case OpMoEGateUpQ8:
		// int8 norm tile, its block scales, gate weights; up weights follow.
		return [3]OpRole{RoleActivation, RoleScratch, RoleWeight}
	case OpMoEDownQ8:
		// int8 SwiGLU tile, its block scales, down weights.
		return [3]OpRole{RoleActivation, RoleScratch, RoleWeight}
	case OpMoEGateUpMMQ:
		// The int8 WMMA route reads the same slots as the dp4a route.
		return [3]OpRole{RoleActivation, RoleScratch, RoleWeight}
	case OpMoEDownMMQ:
		return [3]OpRole{RoleActivation, RoleScratch, RoleWeight}
	case OpMoEGateUpF16:
		// F16 norm tile, gate weights, up weights; counts and assignments follow.
		return [3]OpRole{RoleActivation, RoleWeight, RoleWeight}
	case OpMoEDownF16:
		// F16 SwiGLU tile, down weights, counts.
		return [3]OpRole{RoleActivation, RoleWeight, RoleControl}
	case OpGemmSwiglu:
		// gate weights, up weights, x, out.
		return [3]OpRole{RoleWeight, RoleWeight, RoleActivation}
	case OpQuantQ8_1:
		return [3]OpRole{RoleActivation, RoleOutput, RoleOutput}
	case OpArgmax:
		// logits, token output, optional maximum-value output.
		return [3]OpRole{RoleActivation, RoleOutput, RoleOutput}
	default:
		return [3]OpRole{}
	}
}
