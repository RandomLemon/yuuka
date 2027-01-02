// Package tensorname defines the shared GGUF tensor-name vocabulary used by
// the model loaders and GPU planners.
package tensorname

import "fmt"

// Root/prefix and shared tensor names.
const (
	TokenEmbedding = "token_embd.weight"
	Output         = "output.weight"
	OutputNorm     = "output_norm.weight"
	PLETable       = "per_layer_token_embd.weight"

	LayerRoot         = "blk."
	HCAttnPrefix      = "hc_attn_"
	HCFFNPrefix       = "hc_ffn_"
	OutputHCPrefix    = "output_hc_"
	HCHeadPrefix      = "hc_head_"
	NextNHCHeadPrefix = "nextn.hc_head_"

	NormWeight   = "norm.weight"
	DownWeight   = "down.weight"
	UpWeight     = "up.weight"
	InjectWeight = "inject.weight"

	AttnNorm          = "attn_norm.weight"
	PostAttentionNorm = "post_attention_norm.weight"
	AttnQ             = "attn_q.weight"
	AttnK             = "attn_k.weight"
	AttnV             = "attn_v.weight"
	AttnOutput        = "attn_output.weight"
	AttnQNorm         = "attn_q_norm.weight"
	AttnKNorm         = "attn_k_norm.weight"
	AttnQKV           = "attn_qkv.weight"
	AttnGate          = "attn_gate.weight"
	AttnQKVGate       = "attn_qkv_gate.weight"

	IndexerQProj = "indexer.q_proj.weight"
	IndexerKProj = "indexer.k_proj.weight"
	IndexerQNorm = "indexer.q_norm.weight"
	IndexerKNorm = "indexer.k_norm.weight"

	SSMOut          = "ssm_out.weight"
	SSMBeta         = "ssm_beta.weight"
	SSMAlpha        = "ssm_alpha.weight"
	SSMBetaAlpha    = "ssm_beta_alpha.weight"
	SSMConv1D       = "ssm_conv1d.weight"
	SSMNorm         = "ssm_norm.weight"
	SSMTimeStepBias = "ssm_dt.bias"
	SSMA            = "ssm_a"

	FFNGate          = "ffn_gate.weight"
	FFNUp            = "ffn_up.weight"
	FFNDown          = "ffn_down.weight"
	FFNGateInpPrefix = "ffn_gate_inp"
	FFNGateInp       = "ffn_gate_inp.weight"
	FFNGateInpSHEXP  = "ffn_gate_inp_shexp.weight"
	FFNGateSHEXP     = "ffn_gate_shexp.weight"
	FFNUpSHEXP       = "ffn_up_shexp.weight"
	FFNDownSHEXP     = "ffn_down_shexp.weight"
	FFNGateExps      = "ffn_gate_exps.weight"
	FFNUpExps        = "ffn_up_exps.weight"
	FFNDownExps      = "ffn_down_exps.weight"

	PLEKey       = "ple_key.weight"
	PLEValue     = "ple_value.weight"
	PLENormKey   = "ple_norm_key.weight"
	PLENormQuery = "ple_norm_query.weight"
	PLENormConv  = "ple_norm_conv.weight"
	PLEConv1D    = "ple_conv1d.weight"

	NextNEHProj = "nextn.eh_proj.weight"
	NextNENorm  = "nextn.enorm.weight"
	NextNHNorm  = "nextn.hnorm.weight"
)

// LayerPrefix returns the layer name prefix "blk.<layer>.".
func LayerPrefix(layer int) string { return fmt.Sprintf("blk.%d.", layer) }

// Layer returns the tensor name "blk.<layer>.<suffix>".
func Layer(layer int, suffix string) string { return fmt.Sprintf("blk.%d.%s", layer, suffix) }
