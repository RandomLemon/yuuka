//go:build hip && linux

package hip

import "github.com/yuuka-ai/yuuka/backend/hip/opinfo"

// Temporary migration aliases and forwards for the opinfo extraction. Callers
// switch to the opinfo package directly and this file is removed in the
// follow-up commit.

// OpRole aliases opinfo.OpRole.
type OpRole = opinfo.OpRole

// OpInfo aliases opinfo.OpInfo.
type OpInfo = opinfo.OpInfo

// OpFieldType aliases opinfo.OpFieldType.
type OpFieldType = opinfo.OpFieldType

// OpField aliases opinfo.OpField.
type OpField = opinfo.OpField

// OpParamSchema aliases opinfo.OpParamSchema.
type OpParamSchema = opinfo.OpParamSchema

// OpFieldSlot aliases opinfo.OpFieldSlot.
type OpFieldSlot = opinfo.OpFieldSlot

const (
	RoleUnused       = opinfo.RoleUnused
	RoleWeight       = opinfo.RoleWeight
	RoleActivation   = opinfo.RoleActivation
	RoleAccumulator  = opinfo.RoleAccumulator
	RoleOutput       = opinfo.RoleOutput
	RoleState        = opinfo.RoleState
	RolePool         = opinfo.RolePool
	RoleTable        = opinfo.RoleTable
	RoleScratch      = opinfo.RoleScratch
	RoleControl      = opinfo.RoleControl
	OpFieldTypeU64   = opinfo.OpFieldTypeU64
	OpFieldTypeU32   = opinfo.OpFieldTypeU32
	OpFieldTypeF32   = opinfo.OpFieldTypeF32
	OpFieldTypeDType = opinfo.OpFieldTypeDType
	OpFieldTypeBool  = opinfo.OpFieldTypeBool
	OpFieldSlotN     = opinfo.OpFieldSlotN
	OpFieldSlotU     = opinfo.OpFieldSlotU
	OpFieldSlotF     = opinfo.OpFieldSlotF
)

const (
	OpGemv                                = opinfo.OpGemv
	OpRMSNorm                             = opinfo.OpRMSNorm
	OpL2Norm                              = opinfo.OpL2Norm
	OpGatedRMSNorm                        = opinfo.OpGatedRMSNorm
	OpRoPE                                = opinfo.OpRoPE
	OpAttention                           = opinfo.OpAttention
	OpConv1D                              = opinfo.OpConv1D
	OpGDN                                 = opinfo.OpGDN
	OpSiluMul                             = opinfo.OpSiluMul
	OpAdd                                 = opinfo.OpAdd
	OpCopy                                = opinfo.OpCopy
	OpScale                               = opinfo.OpScale
	OpEmbedding                           = opinfo.OpEmbedding
	OpKVWrite                             = opinfo.OpKVWrite
	OpRMSNormHeads                        = opinfo.OpRMSNormHeads
	OpGemm                                = opinfo.OpGemm
	OpAttentionPrefill                    = opinfo.OpAttentionPrefill
	OpRecurrentChunk                      = opinfo.OpRecurrentChunk
	OpCastF16                             = opinfo.OpCastF16
	OpMoERoute                            = opinfo.OpMoERoute
	OpMoEGateUp                           = opinfo.OpMoEGateUp
	OpMoEDown                             = opinfo.OpMoEDown
	OpMoEReduceAdd                        = opinfo.OpMoEReduceAdd
	OpGemmSwiglu                          = opinfo.OpGemmSwiglu
	OpDequantF16                          = opinfo.OpDequantF16
	OpQuantQ8_1                           = opinfo.OpQuantQ8_1
	OpLMHead                              = opinfo.OpLMHead
	OpGemvQ8_1                            = opinfo.OpGemvQ8_1
	OpRecurrentToken                      = opinfo.OpRecurrentToken
	OpConvL2Norm                          = opinfo.OpConvL2Norm
	OpGemvResidual                        = opinfo.OpGemvResidual
	OpGemvPair                            = opinfo.OpGemvPair
	OpSiluMulQuantQ8_1                    = opinfo.OpSiluMulQuantQ8_1
	OpMoESharedAdd                        = opinfo.OpMoESharedAdd
	OpPrefillQ8Pair                       = opinfo.OpPrefillQ8Pair
	OpHCReplicate                         = opinfo.OpHCReplicate
	OpHCNorm                              = opinfo.OpHCNorm
	OpHCScaleSiLU                         = opinfo.OpHCScaleSiLU
	OpHCReadMix                           = opinfo.OpHCReadMix
	OpHCWriteCombine                      = opinfo.OpHCWriteCombine
	OpPLEDequant                          = opinfo.OpPLEDequant
	OpPLEGateMul                          = opinfo.OpPLEGateMul
	OpPLEConvAdd                          = opinfo.OpPLEConvAdd
	OpQSAIndexerWrite                     = opinfo.OpQSAIndexerWrite
	OpQSASelect                           = opinfo.OpQSASelect
	OpQSAAttention                        = opinfo.OpQSAAttention
	OpCastBF16                            = opinfo.OpCastBF16
	OpHCWriteNorm                         = opinfo.OpHCWriteNorm
	OpHCUpReadMix                         = opinfo.OpHCUpReadMix
	OpArgmax                              = opinfo.OpArgmax
	OpHCUpReadMixQ8                       = opinfo.OpHCUpReadMixQ8
	OpHCNormQuantQ8                       = opinfo.OpHCNormQuantQ8
	OpMoEReduceHCCombineQ8                = opinfo.OpMoEReduceHCCombineQ8
	OpHCConcat                            = opinfo.OpHCConcat
	OpDynamicAdvance                      = opinfo.OpDynamicAdvance
	OpHCWriteNormQuantQ8                  = opinfo.OpHCWriteNormQuantQ8
	OpGemmSwigluQ8Tiled                   = opinfo.OpGemmSwigluQ8Tiled
	MaxOpCode                             = opinfo.MaxOpCode
	RouteMoEGrouped                       = opinfo.RouteMoEGrouped
	RouteMoEGroupedWS                     = opinfo.RouteMoEGroupedWS
	RouteMoEQ8                            = opinfo.RouteMoEQ8
	RouteMoEMMQ                           = opinfo.RouteMoEMMQ
	RouteMoEF16                           = opinfo.RouteMoEF16
	RouteMoESelected                      = opinfo.RouteMoESelected
	RouteLMHeadWide                       = opinfo.RouteLMHeadWide
	RouteGemvBatch                        = opinfo.RouteGemvBatch
	RouteRMSNormBatch                     = opinfo.RouteRMSNormBatch
	RouteRMSNormHeadsBatch                = opinfo.RouteRMSNormHeadsBatch
	RouteRoPEBatch                        = opinfo.RouteRoPEBatch
	RouteEmbeddingBatch                   = opinfo.RouteEmbeddingBatch
	RouteKVWriteBatch                     = opinfo.RouteKVWriteBatch
	RouteKVWritePaged                     = opinfo.RouteKVWritePaged
	RouteKVWritePagedBatch                = opinfo.RouteKVWritePagedBatch
	RouteAttentionPaged                   = opinfo.RouteAttentionPaged
	RouteAttentionPrefillPaged            = opinfo.RouteAttentionPrefillPaged
	RouteMoERouteSelected                 = opinfo.RouteMoERouteSelected
	RouteGemmF16Legacy                    = opinfo.RouteGemmF16Legacy
	RouteHCMixLegacy                      = opinfo.RouteHCMixLegacy
	RouteQSALegacy                        = opinfo.RouteQSALegacy
	RouteQSAPipeUnsplit                   = opinfo.RouteQSAPipeUnsplit
	RouteGDNRowSplit                      = opinfo.RouteGDNRowSplit
	RoutePrefillPairWide                  = opinfo.RoutePrefillPairWide
	OpGemvNIn                             = opinfo.OpGemvNIn
	OpGemvNOut                            = opinfo.OpGemvNOut
	OpGemvDtype                           = opinfo.OpGemvDtype
	OpRMSNormCols                         = opinfo.OpRMSNormCols
	OpRMSNormEps                          = opinfo.OpRMSNormEps
	OpL2NormHeads                         = opinfo.OpL2NormHeads
	OpL2NormSize                          = opinfo.OpL2NormSize
	OpL2NormStride                        = opinfo.OpL2NormStride
	OpL2NormEps                           = opinfo.OpL2NormEps
	OpL2NormExtraScale                    = opinfo.OpL2NormExtraScale
	OpGatedRMSNormSize                    = opinfo.OpGatedRMSNormSize
	OpGatedRMSNormHeads                   = opinfo.OpGatedRMSNormHeads
	OpGatedRMSNormStride                  = opinfo.OpGatedRMSNormStride
	OpGatedRMSNormGateMode                = opinfo.OpGatedRMSNormGateMode
	OpGatedRMSNormEps                     = opinfo.OpGatedRMSNormEps
	OpRoPEHeads                           = opinfo.OpRoPEHeads
	OpRoPEStride                          = opinfo.OpRoPEStride
	OpRoPEHeadDim                         = opinfo.OpRoPEHeadDim
	OpRoPERotDim                          = opinfo.OpRoPERotDim
	OpRoPERopeBase                        = opinfo.OpRoPERopeBase
	OpAttentionKvHeads                    = opinfo.OpAttentionKvHeads
	OpAttentionHeads                      = opinfo.OpAttentionHeads
	OpAttentionHeadDim                    = opinfo.OpAttentionHeadDim
	OpAttentionKvDim                      = opinfo.OpAttentionKvDim
	OpAttentionCapacity                   = opinfo.OpAttentionCapacity
	OpAttentionScale                      = opinfo.OpAttentionScale
	OpConv1DChannels                      = opinfo.OpConv1DChannels
	OpConv1DKernel                        = opinfo.OpConv1DKernel
	OpGDNGroups                           = opinfo.OpGDNGroups
	OpGDNHeads                            = opinfo.OpGDNHeads
	OpGDNStateSize                        = opinfo.OpGDNStateSize
	OpSiluMulElements                     = opinfo.OpSiluMulElements
	OpAddElements                         = opinfo.OpAddElements
	OpCopyElements                        = opinfo.OpCopyElements
	OpScaleElements                       = opinfo.OpScaleElements
	OpScaleScale                          = opinfo.OpScaleScale
	OpEmbeddingCols                       = opinfo.OpEmbeddingCols
	OpEmbeddingRowBytes                   = opinfo.OpEmbeddingRowBytes
	OpEmbeddingDtype                      = opinfo.OpEmbeddingDtype
	OpKVWriteKvDim                        = opinfo.OpKVWriteKvDim
	OpRMSNormHeadsSize                    = opinfo.OpRMSNormHeadsSize
	OpRMSNormHeadsHeads                   = opinfo.OpRMSNormHeadsHeads
	OpRMSNormHeadsStride                  = opinfo.OpRMSNormHeadsStride
	OpRMSNormHeadsEps                     = opinfo.OpRMSNormHeadsEps
	OpGemmNIn                             = opinfo.OpGemmNIn
	OpGemmNOut                            = opinfo.OpGemmNOut
	OpGemmRows                            = opinfo.OpGemmRows
	OpGemmLayoutOrScratch                 = opinfo.OpGemmLayoutOrScratch
	OpGemmHeadStride                      = opinfo.OpGemmHeadStride
	OpGemmRotDimOrBlock                   = opinfo.OpGemmRotDimOrBlock
	OpGemmDtype                           = opinfo.OpGemmDtype
	OpGemmPath                            = opinfo.OpGemmPath
	OpGemmTileOrSchedule                  = opinfo.OpGemmTileOrSchedule
	OpGemmThreadsOrPool                   = opinfo.OpGemmThreadsOrPool
	OpGemmScaleOrEps                      = opinfo.OpGemmScaleOrEps
	OpGemmRopeBase                        = opinfo.OpGemmRopeBase
	OpGemmTokenDisplacement               = opinfo.OpGemmTokenDisplacement
	OpAttentionPrefillKvHeads             = opinfo.OpAttentionPrefillKvHeads
	OpAttentionPrefillHeads               = opinfo.OpAttentionPrefillHeads
	OpAttentionPrefillHeadDim             = opinfo.OpAttentionPrefillHeadDim
	OpAttentionPrefillKvDim               = opinfo.OpAttentionPrefillKvDim
	OpAttentionPrefillRows                = opinfo.OpAttentionPrefillRows
	OpAttentionPrefillCapacity            = opinfo.OpAttentionPrefillCapacity
	OpAttentionPrefillScale               = opinfo.OpAttentionPrefillScale
	OpRecurrentChunkRows                  = opinfo.OpRecurrentChunkRows
	OpRecurrentChunkGroups                = opinfo.OpRecurrentChunkGroups
	OpRecurrentChunkHeads                 = opinfo.OpRecurrentChunkHeads
	OpRecurrentChunkStateSize             = opinfo.OpRecurrentChunkStateSize
	OpRecurrentChunkConvDim               = opinfo.OpRecurrentChunkConvDim
	OpRecurrentChunkInner                 = opinfo.OpRecurrentChunkInner
	OpRecurrentChunkKernelSize            = opinfo.OpRecurrentChunkKernelSize
	OpRecurrentChunkGateMode              = opinfo.OpRecurrentChunkGateMode
	OpRecurrentChunkDisableRowPair        = opinfo.OpRecurrentChunkDisableRowPair
	OpRecurrentChunkReserved              = opinfo.OpRecurrentChunkReserved
	OpRecurrentChunkEps                   = opinfo.OpRecurrentChunkEps
	OpRecurrentChunkQScale                = opinfo.OpRecurrentChunkQScale
	OpCastF16Elements                     = opinfo.OpCastF16Elements
	OpMoERouteRows                        = opinfo.OpMoERouteRows
	OpMoERouteExperts                     = opinfo.OpMoERouteExperts
	OpMoERouteUsed                        = opinfo.OpMoERouteUsed
	OpMoEGateUpHidden                     = opinfo.OpMoEGateUpHidden
	OpMoEGateUpFfn                        = opinfo.OpMoEGateUpFfn
	OpMoEGateUpRows                       = opinfo.OpMoEGateUpRows
	OpMoEGateUpExperts                    = opinfo.OpMoEGateUpExperts
	OpMoEGateUpUsed                       = opinfo.OpMoEGateUpUsed
	OpMoEGateUpDtype                      = opinfo.OpMoEGateUpDtype
	OpMoEDownFfn                          = opinfo.OpMoEDownFfn
	OpMoEDownHidden                       = opinfo.OpMoEDownHidden
	OpMoEDownRows                         = opinfo.OpMoEDownRows
	OpMoEDownExperts                      = opinfo.OpMoEDownExperts
	OpMoEDownUsed                         = opinfo.OpMoEDownUsed
	OpMoEDownDtype                        = opinfo.OpMoEDownDtype
	OpMoEReduceAddHidden                  = opinfo.OpMoEReduceAddHidden
	OpMoEReduceAddRows                    = opinfo.OpMoEReduceAddRows
	OpMoEReduceAddUsed                    = opinfo.OpMoEReduceAddUsed
	OpMoEReduceAddMode                    = opinfo.OpMoEReduceAddMode
	OpMoEReduceAddSharedGateDtype         = opinfo.OpMoEReduceAddSharedGateDtype
	OpGemmSwigluNIn                       = opinfo.OpGemmSwigluNIn
	OpGemmSwigluNOut                      = opinfo.OpGemmSwigluNOut
	OpGemmSwigluRows                      = opinfo.OpGemmSwigluRows
	OpGemmSwigluDtype                     = opinfo.OpGemmSwigluDtype
	OpDequantF16NIn                       = opinfo.OpDequantF16NIn
	OpDequantF16NOut                      = opinfo.OpDequantF16NOut
	OpDequantF16Dtype                     = opinfo.OpDequantF16Dtype
	OpQuantQ8_1Width                      = opinfo.OpQuantQ8_1Width
	OpQuantQ8_1Rows                       = opinfo.OpQuantQ8_1Rows
	OpLMHeadNIn                           = opinfo.OpLMHeadNIn
	OpLMHeadNOut                          = opinfo.OpLMHeadNOut
	OpLMHeadRows                          = opinfo.OpLMHeadRows
	OpLMHeadDtype                         = opinfo.OpLMHeadDtype
	OpGemvQ8_1NIn                         = opinfo.OpGemvQ8_1NIn
	OpGemvQ8_1NOut                        = opinfo.OpGemvQ8_1NOut
	OpGemvQ8_1Dtype                       = opinfo.OpGemvQ8_1Dtype
	OpGemvQ8_1ActivationSource            = opinfo.OpGemvQ8_1ActivationSource
	OpRecurrentTokenGroups                = opinfo.OpRecurrentTokenGroups
	OpRecurrentTokenHeads                 = opinfo.OpRecurrentTokenHeads
	OpRecurrentTokenStateSize             = opinfo.OpRecurrentTokenStateSize
	OpRecurrentTokenGateMode              = opinfo.OpRecurrentTokenGateMode
	OpRecurrentTokenEps                   = opinfo.OpRecurrentTokenEps
	OpConvL2NormChannels                  = opinfo.OpConvL2NormChannels
	OpConvL2NormKernel                    = opinfo.OpConvL2NormKernel
	OpConvL2NormQkChannels                = opinfo.OpConvL2NormQkChannels
	OpConvL2NormQChannels                 = opinfo.OpConvL2NormQChannels
	OpConvL2NormStateSize                 = opinfo.OpConvL2NormStateSize
	OpConvL2NormEps                       = opinfo.OpConvL2NormEps
	OpConvL2NormQScale                    = opinfo.OpConvL2NormQScale
	OpGemvResidualNIn                     = opinfo.OpGemvResidualNIn
	OpGemvResidualNOut                    = opinfo.OpGemvResidualNOut
	OpGemvResidualRows                    = opinfo.OpGemvResidualRows
	OpGemvResidualDtype                   = opinfo.OpGemvResidualDtype
	OpGemvPairNIn                         = opinfo.OpGemvPairNIn
	OpGemvPairNOutA                       = opinfo.OpGemvPairNOutA
	OpGemvPairNOutB                       = opinfo.OpGemvPairNOutB
	OpGemvPairRows                        = opinfo.OpGemvPairRows
	OpGemvPairDtype                       = opinfo.OpGemvPairDtype
	OpGemvPairDtypeB                      = opinfo.OpGemvPairDtypeB
	OpGemvPairEpilogue                    = opinfo.OpGemvPairEpilogue
	OpSiluMulQuantQ8_1Width               = opinfo.OpSiluMulQuantQ8_1Width
	OpSiluMulQuantQ8_1Rows                = opinfo.OpSiluMulQuantQ8_1Rows
	OpMoESharedAddHidden                  = opinfo.OpMoESharedAddHidden
	OpMoESharedAddRows                    = opinfo.OpMoESharedAddRows
	OpMoESharedAddGateDtype               = opinfo.OpMoESharedAddGateDtype
	OpPrefillQ8PairNIn                    = opinfo.OpPrefillQ8PairNIn
	OpPrefillQ8PairNOut                   = opinfo.OpPrefillQ8PairNOut
	OpPrefillQ8PairRows                   = opinfo.OpPrefillQ8PairRows
	OpPrefillQ8PairDtypeA                 = opinfo.OpPrefillQ8PairDtypeA
	OpPrefillQ8PairDtypeB                 = opinfo.OpPrefillQ8PairDtypeB
	OpHCReplicateHidden                   = opinfo.OpHCReplicateHidden
	OpHCReplicateStreams                  = opinfo.OpHCReplicateStreams
	OpHCReplicateRows                     = opinfo.OpHCReplicateRows
	OpHCNormHidden                        = opinfo.OpHCNormHidden
	OpHCNormStreams                       = opinfo.OpHCNormStreams
	OpHCNormRows                          = opinfo.OpHCNormRows
	OpHCNormEps                           = opinfo.OpHCNormEps
	OpHCScaleSiLUHidden                   = opinfo.OpHCScaleSiLUHidden
	OpHCScaleSiLUStreams                  = opinfo.OpHCScaleSiLUStreams
	OpHCScaleSiLURows                     = opinfo.OpHCScaleSiLURows
	OpHCScaleSiLUScale                    = opinfo.OpHCScaleSiLUScale
	OpHCReadMixHidden                     = opinfo.OpHCReadMixHidden
	OpHCReadMixStreams                    = opinfo.OpHCReadMixStreams
	OpHCReadMixRows                       = opinfo.OpHCReadMixRows
	OpHCWriteCombineHidden                = opinfo.OpHCWriteCombineHidden
	OpHCWriteCombineStreams               = opinfo.OpHCWriteCombineStreams
	OpHCWriteCombineRows                  = opinfo.OpHCWriteCombineRows
	OpPLEDequantCols                      = opinfo.OpPLEDequantCols
	OpPLEDequantRows                      = opinfo.OpPLEDequantRows
	OpPLEDequantDtype                     = opinfo.OpPLEDequantDtype
	OpPLEGateMulHidden                    = opinfo.OpPLEGateMulHidden
	OpPLEGateMulStreams                   = opinfo.OpPLEGateMulStreams
	OpPLEGateMulRows                      = opinfo.OpPLEGateMulRows
	OpPLEConvAddWidth                     = opinfo.OpPLEConvAddWidth
	OpPLEConvAddRows                      = opinfo.OpPLEConvAddRows
	OpPLEConvAddKernel                    = opinfo.OpPLEConvAddKernel
	OpPLEConvAddDilation                  = opinfo.OpPLEConvAddDilation
	OpPLEConvAddWeightDtype               = opinfo.OpPLEConvAddWeightDtype
	OpQSAIndexerWriteIdxDim               = opinfo.OpQSAIndexerWriteIdxDim
	OpQSAIndexerWriteRotDim               = opinfo.OpQSAIndexerWriteRotDim
	OpQSAIndexerWriteRatio                = opinfo.OpQSAIndexerWriteRatio
	OpQSAIndexerWriteRows                 = opinfo.OpQSAIndexerWriteRows
	OpQSAIndexerWriteDisplacement         = opinfo.OpQSAIndexerWriteDisplacement
	OpQSAIndexerWriteBlockSize            = opinfo.OpQSAIndexerWriteBlockSize
	OpQSAIndexerWriteCapacity             = opinfo.OpQSAIndexerWriteCapacity
	OpQSAIndexerWritePoolDtype            = opinfo.OpQSAIndexerWritePoolDtype
	OpQSAIndexerWriteEps                  = opinfo.OpQSAIndexerWriteEps
	OpQSAIndexerWriteRopeBase             = opinfo.OpQSAIndexerWriteRopeBase
	OpQSASelectIdxHeads                   = opinfo.OpQSASelectIdxHeads
	OpQSASelectIdxDim                     = opinfo.OpQSASelectIdxDim
	OpQSASelectRatio                      = opinfo.OpQSASelectRatio
	OpQSASelectBudget                     = opinfo.OpQSASelectBudget
	OpQSASelectRows                       = opinfo.OpQSASelectRows
	OpQSASelectDisplacement               = opinfo.OpQSASelectDisplacement
	OpQSASelectBlockSize                  = opinfo.OpQSASelectBlockSize
	OpQSASelectCapacity                   = opinfo.OpQSASelectCapacity
	OpQSASelectPoolDtype                  = opinfo.OpQSASelectPoolDtype
	OpQSASelectStripRows                  = opinfo.OpQSASelectStripRows
	OpQSAAttentionKvHeads                 = opinfo.OpQSAAttentionKvHeads
	OpQSAAttentionHeads                   = opinfo.OpQSAAttentionHeads
	OpQSAAttentionHeadDim                 = opinfo.OpQSAAttentionHeadDim
	OpQSAAttentionRatio                   = opinfo.OpQSAAttentionRatio
	OpQSAAttentionBudget                  = opinfo.OpQSAAttentionBudget
	OpQSAAttentionRows                    = opinfo.OpQSAAttentionRows
	OpQSAAttentionBlockSize               = opinfo.OpQSAAttentionBlockSize
	OpQSAAttentionCapacity                = opinfo.OpQSAAttentionCapacity
	OpQSAAttentionPoolDtype               = opinfo.OpQSAAttentionPoolDtype
	OpQSAAttentionDisplacement            = opinfo.OpQSAAttentionDisplacement
	OpQSAAttentionScale                   = opinfo.OpQSAAttentionScale
	OpQSAAttentionFastFlag                = opinfo.OpQSAAttentionFastFlag
	OpCastBF16Elements                    = opinfo.OpCastBF16Elements
	OpHCWriteNormHidden                   = opinfo.OpHCWriteNormHidden
	OpHCWriteNormStreams                  = opinfo.OpHCWriteNormStreams
	OpHCWriteNormRows                     = opinfo.OpHCWriteNormRows
	OpHCWriteNormEps                      = opinfo.OpHCWriteNormEps
	OpHCUpReadMixRank                     = opinfo.OpHCUpReadMixRank
	OpHCUpReadMixWidth                    = opinfo.OpHCUpReadMixWidth
	OpHCUpReadMixMixes                    = opinfo.OpHCUpReadMixMixes
	OpHCUpReadMixRows                     = opinfo.OpHCUpReadMixRows
	OpArgmaxRows                          = opinfo.OpArgmaxRows
	OpArgmaxVocab                         = opinfo.OpArgmaxVocab
	OpHCUpReadMixQ8Rank                   = opinfo.OpHCUpReadMixQ8Rank
	OpHCUpReadMixQ8Width                  = opinfo.OpHCUpReadMixQ8Width
	OpHCUpReadMixQ8Mixes                  = opinfo.OpHCUpReadMixQ8Mixes
	OpHCUpReadMixQ8Rows                   = opinfo.OpHCUpReadMixQ8Rows
	OpHCUpReadMixQ8WeightDtype            = opinfo.OpHCUpReadMixQ8WeightDtype
	OpHCUpReadMixQ8InputMode              = opinfo.OpHCUpReadMixQ8InputMode
	OpHCUpReadMixQ8Scale                  = opinfo.OpHCUpReadMixQ8Scale
	OpHCNormQuantQ8Hidden                 = opinfo.OpHCNormQuantQ8Hidden
	OpHCNormQuantQ8Streams                = opinfo.OpHCNormQuantQ8Streams
	OpHCNormQuantQ8Rows                   = opinfo.OpHCNormQuantQ8Rows
	OpHCNormQuantQ8InjectDtype            = opinfo.OpHCNormQuantQ8InjectDtype
	OpHCNormQuantQ8Eps                    = opinfo.OpHCNormQuantQ8Eps
	OpMoEReduceHCCombineQ8Hidden          = opinfo.OpMoEReduceHCCombineQ8Hidden
	OpMoEReduceHCCombineQ8Streams         = opinfo.OpMoEReduceHCCombineQ8Streams
	OpMoEReduceHCCombineQ8Rows            = opinfo.OpMoEReduceHCCombineQ8Rows
	OpMoEReduceHCCombineQ8Used            = opinfo.OpMoEReduceHCCombineQ8Used
	OpMoEReduceHCCombineQ8SharedGateDtype = opinfo.OpMoEReduceHCCombineQ8SharedGateDtype
	OpMoEReduceHCCombineQ8RestageMode     = opinfo.OpMoEReduceHCCombineQ8RestageMode
	OpMoEReduceHCCombineQ8InjectDtype     = opinfo.OpMoEReduceHCCombineQ8InjectDtype
	OpMoEReduceHCCombineQ8Eps             = opinfo.OpMoEReduceHCCombineQ8Eps
	OpHCConcatHidden                      = opinfo.OpHCConcatHidden
	OpHCConcatStreams                     = opinfo.OpHCConcatStreams
	OpHCConcatRows                        = opinfo.OpHCConcatRows
	OpDynamicAdvanceDelta                 = opinfo.OpDynamicAdvanceDelta
	OpHCWriteNormQuantQ8Hidden            = opinfo.OpHCWriteNormQuantQ8Hidden
	OpHCWriteNormQuantQ8Streams           = opinfo.OpHCWriteNormQuantQ8Streams
	OpHCWriteNormQuantQ8Rows              = opinfo.OpHCWriteNormQuantQ8Rows
	OpHCWriteNormQuantQ8InjectDtype       = opinfo.OpHCWriteNormQuantQ8InjectDtype
	OpHCWriteNormQuantQ8RestageMode       = opinfo.OpHCWriteNormQuantQ8RestageMode
	OpHCWriteNormQuantQ8Eps               = opinfo.OpHCWriteNormQuantQ8Eps
	OpGemmSwigluQ8TiledNIn                = opinfo.OpGemmSwigluQ8TiledNIn
	OpGemmSwigluQ8TiledNOut               = opinfo.OpGemmSwigluQ8TiledNOut
	OpGemmSwigluQ8TiledRows               = opinfo.OpGemmSwigluQ8TiledRows
	OpGemmSwigluQ8TiledDtype              = opinfo.OpGemmSwigluQ8TiledDtype
)

func OpName(code uint32) string                       { return opinfo.OpName(code) }
func OpRouteName(code, route uint32) string           { return opinfo.OpRouteName(code, route) }
func OpSlotAccess(code, route uint32) (ro, rw uint32) { return opinfo.OpSlotAccess(code, route) }
func OpSlotCount(code, route uint32) int              { return opinfo.OpSlotCount(code, route) }
func OpFlagMask(code, route uint32) uint32            { return opinfo.OpFlagMask(code, route) }
func OpParamSchemaFor(code, route uint32) (OpParamSchema, bool) {
	return opinfo.OpParamSchemaFor(code, route)
}
func OpFieldIndex(code, route uint32, slot OpFieldSlot, name string) (int, bool) {
	return opinfo.OpFieldIndex(code, route, slot, name)
}
func opRoles(code, route uint32) [3]OpRole { return opinfo.OpRoles(code, route) }
