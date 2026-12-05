package fixture

import (
	"encoding/binary"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/yuuka-ai/yuuka/tensor"
)

// WriteTinyQwen4Exp writes the two-layer inspection and loader fixture.
// Named tensors can be omitted to check load errors or output tying.
func WriteTinyQwen4Exp(path string, omit ...string) error {
	return writeTinyQwen4Exp(path, false, omit)
}

// WriteTinyQwen4Exp4Layer writes a deterministic mixed-dtype CPU fixture with
// three recurrent layers, one sparse-attention layer, and PLE in layer 1.
func WriteTinyQwen4Exp4Layer(path string, omit ...string) error {
	return writeTinyQwen4Exp(path, true, omit)
}

// WriteTinyQwen4ExpFusedMTP writes a deterministic three-layer text trunk
// followed by one MTP draft block. The trunk stores its hyper-connection,
// query/gate, and beta/alpha projections as single fused tensors, and every
// blk.3 tensor belongs to the unbound draft block.
func WriteTinyQwen4ExpFusedMTP(path string) error {
	b := newBuilder()
	const (
		h, hc, lr, layers, total, ctx              = 256, 4, 4, 3, 4, 4096
		pleLayer, ngram, pleK, topK, idxHeads      = 1, 3, 4, 2048, 4
		groups, rank                               = 2, 4
		dim, heads, kvHeads, convK, experts, state = 8, 2, 1, 2, 2, 8
		interval                                   = 3
	)
	wide, inner, headDim := h*hc, rank*state, h/(ngram-1)
	convDim := 2*groups*state + inner
	ratios := make([]int64, total)
	ratios[total-1] = 4 // The MTP block reuses the trunk's sparse ratio.
	ratios[interval-1] = 4
	b.addMetadata("general.architecture", stringValue("qwen4exp"))
	intFields := map[string]int{
		"block_count": total, "context_length": ctx, "embedding_length": h,
		"attention.head_count": heads, "attention.head_count_kv": kvHeads,
		"attention.key_length": dim, "attention.value_length": dim,
		"full_attention_interval": interval, "rope.dimension_count": dim,
		"ssm.conv_kernel": convK, "ssm.state_size": state, "ssm.group_count": groups,
		"ssm.time_step_rank": rank, "ssm.inner_size": inner,
		"expert_count": experts, "expert_used_count": 1,
		"hyper_connection.count": hc, "hyper_connection.low_rank": lr,
		"attention.indexer.head_count": idxHeads, "attention.indexer.key_length": dim,
		"attention.indexer.top_k": topK, "nextn_predict_layers": 1,
		"ple.ngram_size": ngram, "ple.heads_per_ngram": 1, "ple.conv_kernel": pleK,
		"ple.eos_token_id": 256, "embedding_length_per_layer_input": headDim,
	}
	for _, key := range slices.Sorted(maps.Keys(intFields)) {
		b.addMetadata("qwen4exp."+key, uintValue(uint64(intFields[key])))
	}
	b.addMetadata("qwen4exp.attention.layer_norm_rms_epsilon", floatValue(1e-6))
	b.addMetadata("qwen4exp.rope.freq_base", floatValue(10000))
	b.addMetadata("qwen4exp.rope.dimension_sections", intArrayValue([]int64{2, 2, 0, 0}))
	expertWidths := make([]int64, total)
	for i := range expertWidths {
		expertWidths[i] = int64(h)
	}
	b.addMetadata("qwen4exp.expert_feed_forward_length", intArrayValue(expertWidths))
	b.addMetadata("qwen4exp.attention.compress_ratios", intArrayValue(ratios))
	b.addMetadata("qwen4exp.ple.layers", intArrayValue([]int64{pleLayer}))
	uintArrays := map[string][]uint64{
		"layer_multipliers": {23703573157769, 20109073645365, 8052911324071},
		"head_offsets":      {0, 31},
		"head_vocab_sizes":  {31, 37},
	}
	for _, key := range slices.Sorted(maps.Keys(uintArrays)) {
		values := uintArrays[key]
		items := make([]metadataValue, len(values))
		for i, value := range values {
			items[i] = metadataValue{typ: 10, uint: value}
		}
		b.addMetadata("qwen4exp.ple."+key, metadataValue{typ: 9, elem: 10, array: items})
	}

	tokens := append(byteTokens(), "<|endoftext|>", "<|im_start|>", "<|im_end|>")
	b.addMetadata("tokenizer.ggml.model", stringValue("gpt2"))
	b.addMetadata("tokenizer.ggml.pre", stringValue("qwen4"))
	b.addMetadata("tokenizer.ggml.tokens", stringArrayValue(tokens))
	b.addMetadata("tokenizer.ggml.merges", stringArrayValue(nil))
	b.addMetadata("tokenizer.ggml.eos_token_id", uintValue(uint64(len(tokens)-1)))
	b.addMetadata("tokenizer.chat_template", stringValue("<|im_start|> Reasoning effort is set to "))

	rng := rand.New(rand.NewPCG(37, 211))
	add := func(name string, dtype tensor.DType, dims ...int) {
		layout, err := dtype.BlockLayout()
		if err != nil || int64(dims[0])%layout.Elements != 0 {
			panic(fmt.Sprintf("invalid fixture tensor %s: %s %v", name, dtype, dims))
		}
		shape := make([]uint64, len(dims))
		size := dims[0] / int(layout.Elements) * int(layout.Bytes)
		for i, dim := range dims {
			shape[i] = uint64(dim)
			if i > 0 {
				size *= dim
			}
		}
		data := make([]byte, size)
		fillQwen4Weight(rng, data, int(layout.Bytes), name, dtype)
		b.addTensor(tensorSpec{name: name, dims: shape, dtype: dtype, data: data})
	}

	add("token_embd.weight", tensor.IQ4XS, h, len(tokens))
	add("output.weight", tensor.Q6_K, h, len(tokens))
	add("output_hc_norm.weight", tensor.F32, wide)
	add("output_hc_down.weight", tensor.BF16, wide, lr)
	add("output_hc_up.weight", tensor.BF16, lr, wide)
	add("per_layer_token_embd.weight", tensor.IQ4NL, headDim, 68)
	for i := range total {
		p := fmt.Sprintf("blk.%d.", i)
		for _, hcName := range []string{"hc_attn_", "hc_ffn_"} {
			add(p+hcName+"norm.weight", tensor.F32, wide)
			add(p+hcName+"down_inject.weight", tensor.Q8_0, wide, lr+hc)
			add(p+hcName+"up.weight", tensor.BF16, lr, wide)
		}
		add(p+"ffn_gate_inp.weight", tensor.BF16, h, experts)
		add(p+"ffn_gate_inp_shexp.weight", tensor.BF16, h)
		add(p+"ffn_gate_shexp.weight", tensor.F32, h, h)
		add(p+"ffn_up_shexp.weight", tensor.F32, h, h)
		add(p+"ffn_down_shexp.weight", tensor.IQ4NL, h, h)
		gateType := [...]tensor.DType{tensor.IQ3XXS, tensor.IQ2S, tensor.IQ3S, tensor.IQ4XS}[i]
		add(p+"ffn_gate_exps.weight", gateType, h, h, experts)
		add(p+"ffn_up_exps.weight", gateType, h, h, experts)
		add(p+"ffn_down_exps.weight", tensor.IQ4XS, h, h, experts)
		if i == pleLayer {
			add(p+"ple_key.weight", tensor.BF16, h, wide)
			add(p+"ple_value.weight", tensor.BF16, h, h)
			add(p+"ple_norm_key.weight", tensor.F32, wide)
			add(p+"ple_norm_query.weight", tensor.F32, wide)
			add(p+"ple_norm_conv.weight", tensor.F32, wide)
			add(p+"ple_conv1d.weight", tensor.F16, pleK, wide)
		}
		if ratios[i] == 0 {
			add(p+"attn_qkv_gate.weight", tensor.Q4_K, h, convDim+inner)
			add(p+"ssm_out.weight", tensor.Q8_0, inner, h)
			add(p+"ssm_beta_alpha.weight", tensor.BF16, h, 2*rank)
			add(p+"ssm_conv1d.weight", tensor.F32, convK, convDim)
			add(p+"ssm_dt.bias", tensor.F32, rank)
			add(p+"ssm_a", tensor.F32, rank)
			add(p+"ssm_norm.weight", tensor.F32, state)
		} else {
			add(p+"attn_q.weight", tensor.F32, h, 2*heads*dim)
			add(p+"attn_k.weight", tensor.F32, h, kvHeads*dim)
			add(p+"attn_v.weight", tensor.F32, h, kvHeads*dim)
			add(p+"attn_output.weight", tensor.F32, heads*dim, h)
			add(p+"attn_q_norm.weight", tensor.F32, dim)
			add(p+"attn_k_norm.weight", tensor.F32, dim)
			add(p+"indexer.q_proj.weight", tensor.BF16, h, idxHeads*dim)
			add(p+"indexer.k_proj.weight", tensor.BF16, h, dim)
			add(p+"indexer.q_norm.weight", tensor.F32, dim)
			add(p+"indexer.k_norm.weight", tensor.F32, dim)
		}
		if i >= layers {
			add(p+"nextn.eh_proj.weight", tensor.Q8_0, 2*wide, h)
			add(p+"nextn.enorm.weight", tensor.F32, h)
			add(p+"nextn.hnorm.weight", tensor.F32, wide)
			add(p+"nextn.hc_head_norm.weight", tensor.F32, wide)
			add(p+"nextn.hc_head_down.weight", tensor.Q8_0, wide, lr)
			add(p+"nextn.hc_head_up.weight", tensor.BF16, lr, wide)
		}
	}
	return b.write(path)
}

func writeTinyQwen4Exp(path string, fourLayers bool, omit []string) error {
	b := newBuilder()
	h, hc, lr, layers, ctx := 32, 2, 4, 2, 64
	pleLayer, ngram, pleK, topK, idxHeads := 0, 2, 2, 8, 2
	groups, rank := 1, 2
	if fourLayers {
		h, hc, lr, layers, ctx = 256, 4, 4, 4, 4096
		pleLayer, ngram, pleK, topK, idxHeads = 1, 3, 4, 2048, 4
		groups, rank = 2, 4
	}
	const dim, heads, kvHeads, convK, experts, state = 8, 2, 1, 2, 2, 8
	wide, inner, headDim := h*hc, rank*state, h/(ngram-1)
	convDim := 2*groups*state + inner
	b.addMetadata("general.architecture", stringValue("qwen4exp"))
	intFields := map[string]int{
		"block_count": layers, "context_length": ctx, "embedding_length": h,
		"attention.head_count": heads, "attention.head_count_kv": kvHeads,
		"attention.key_length": dim, "attention.value_length": dim,
		"full_attention_interval": layers, "rope.dimension_count": dim,
		"ssm.conv_kernel": convK, "ssm.state_size": state, "ssm.group_count": groups,
		"ssm.time_step_rank": rank, "ssm.inner_size": inner,
		"expert_count": experts, "expert_used_count": 1,
		"hyper_connection.count": hc, "hyper_connection.low_rank": lr,
		"attention.indexer.head_count": idxHeads, "attention.indexer.key_length": dim,
		"attention.indexer.top_k": topK,
		"ple.ngram_size":          ngram, "ple.heads_per_ngram": 1, "ple.conv_kernel": pleK,
		"ple.eos_token_id": 256, "embedding_length_per_layer_input": headDim,
	}
	for _, key := range slices.Sorted(maps.Keys(intFields)) {
		b.addMetadata("qwen4exp."+key, uintValue(uint64(intFields[key])))
	}
	b.addMetadata("qwen4exp.attention.layer_norm_rms_epsilon", floatValue(1e-6))
	b.addMetadata("qwen4exp.rope.freq_base", floatValue(10000))
	b.addMetadata("qwen4exp.rope.dimension_sections", intArrayValue([]int64{2, 2, 0, 0}))
	ratios, expertWidths := make([]int64, layers), make([]int64, layers)
	ratios[layers-1] = 4
	for i := range expertWidths {
		expertWidths[i] = int64(h)
	}
	b.addMetadata("qwen4exp.expert_feed_forward_length", intArrayValue(expertWidths))
	b.addMetadata("qwen4exp.attention.compress_ratios", intArrayValue(ratios))
	b.addMetadata("qwen4exp.ple.layers", intArrayValue([]int64{int64(pleLayer)}))
	offsets, vocabs, pleRows := []uint64{1}, []uint64{4}, 5
	if fourLayers {
		offsets, vocabs, pleRows = []uint64{0, 31}, []uint64{31, 37}, 68
	}
	uintArrays := map[string][]uint64{
		"layer_multipliers": {23703573157769, 20109073645365, 8052911324071},
		"head_offsets":      offsets, "head_vocab_sizes": vocabs,
	}
	uintArrays["layer_multipliers"] = uintArrays["layer_multipliers"][:ngram]
	for _, key := range slices.Sorted(maps.Keys(uintArrays)) {
		values := uintArrays[key]
		items := make([]metadataValue, len(values))
		for i, value := range values {
			items[i] = metadataValue{typ: 10, uint: value}
		}
		b.addMetadata("qwen4exp.ple."+key, metadataValue{typ: 9, elem: 10, array: items})
	}

	tokens := append(byteTokens(), "<|endoftext|>")
	if fourLayers {
		tokens = append(tokens, "<|im_start|>", "<|im_end|>")
	}
	b.addMetadata("tokenizer.ggml.model", stringValue("gpt2"))
	b.addMetadata("tokenizer.ggml.pre", stringValue("qwen35"))
	b.addMetadata("tokenizer.ggml.tokens", stringArrayValue(tokens))
	b.addMetadata("tokenizer.ggml.merges", stringArrayValue(nil))
	b.addMetadata("tokenizer.ggml.eos_token_id", uintValue(uint64(len(tokens)-1)))
	if fourLayers {
		b.addMetadata("tokenizer.chat_template", stringValue("<|im_start|> preserve_thinking reasoning_effort"))
	}

	rng := rand.New(rand.NewPCG(37, 211))
	add := func(name string, dtype tensor.DType, dims ...int) {
		if slices.Contains(omit, name) {
			return
		}
		layout, err := dtype.BlockLayout()
		if err != nil || int64(dims[0])%layout.Elements != 0 {
			panic(fmt.Sprintf("invalid fixture tensor %s: %s %v", name, dtype, dims))
		}
		shape := make([]uint64, len(dims))
		size := dims[0] / int(layout.Elements) * int(layout.Bytes)
		for i, dim := range dims {
			shape[i] = uint64(dim)
			if i > 0 {
				size *= dim
			}
		}
		data := make([]byte, size)
		if fourLayers {
			fillQwen4Weight(rng, data, int(layout.Bytes), name, dtype)
		} else {
			switch dtype {
			case tensor.BF16:
				binary.LittleEndian.PutUint16(data, 0x3fc0)
			case tensor.F16:
				binary.LittleEndian.PutUint16(data, tensor.Float32ToFloat16(-0.75))
			case tensor.F32:
				binary.LittleEndian.PutUint32(data, math.Float32bits(1))
			}
		}
		b.addTensor(tensorSpec{name: name, dims: shape, dtype: dtype, data: data})
	}

	emb, output := tensor.BF16, tensor.F32
	qkv, gate, recOut := tensor.F32, tensor.F32, tensor.F32
	if fourLayers {
		emb, output = tensor.IQ4XS, tensor.Q6_K
		qkv, gate, recOut = tensor.Q4_K, tensor.Q5_K, tensor.Q8_0
	}
	add("token_embd.weight", emb, h, len(tokens))
	add("output.weight", output, h, len(tokens))
	add("output_hc_norm.weight", tensor.F32, wide)
	add("output_hc_down.weight", tensor.BF16, wide, lr)
	add("output_hc_up.weight", tensor.BF16, lr, wide)
	add("per_layer_token_embd.weight", tensor.IQ4NL, headDim, pleRows)
	for i := range layers {
		p := fmt.Sprintf("blk.%d.", i)
		for _, hcName := range []string{"hc_attn_", "hc_ffn_"} {
			add(p+hcName+"norm.weight", tensor.F32, wide)
			add(p+hcName+"down.weight", tensor.BF16, wide, lr)
			add(p+hcName+"up.weight", tensor.BF16, lr, wide)
			add(p+hcName+"inject.weight", tensor.BF16, wide, hc)
		}
		add(p+"ffn_gate_inp.weight", tensor.BF16, h, experts)
		add(p+"ffn_gate_inp_shexp.weight", tensor.BF16, h)
		add(p+"ffn_gate_shexp.weight", tensor.F32, h, h)
		add(p+"ffn_up_shexp.weight", tensor.F32, h, h)
		add(p+"ffn_down_shexp.weight", tensor.IQ4NL, h, h)
		gateType, downType := tensor.BF16, tensor.IQ4NL
		if fourLayers {
			gateType = [...]tensor.DType{tensor.IQ3XXS, tensor.IQ2S, tensor.IQ3S, tensor.IQ4XS}[i]
			if i == 1 {
				downType = tensor.Q2_0
			}
		}
		add(p+"ffn_gate_exps.weight", gateType, h, h, experts)
		add(p+"ffn_up_exps.weight", gateType, h, h, experts)
		add(p+"ffn_down_exps.weight", downType, h, h, experts)

		if i == pleLayer {
			add(p+"ple_key.weight", tensor.BF16, h, wide)
			add(p+"ple_value.weight", tensor.BF16, h, h)
			add(p+"ple_norm_key.weight", tensor.F32, wide)
			add(p+"ple_norm_query.weight", tensor.F32, wide)
			add(p+"ple_norm_conv.weight", tensor.F32, wide)
			add(p+"ple_conv1d.weight", tensor.F16, pleK, wide)
		}
		if ratios[i] == 0 {
			add(p+"attn_qkv.weight", qkv, h, convDim)
			add(p+"attn_gate.weight", gate, h, inner)
			add(p+"ssm_out.weight", recOut, inner, h)
			add(p+"ssm_alpha.weight", tensor.BF16, h, rank)
			add(p+"ssm_beta.weight", tensor.BF16, h, rank)
			add(p+"ssm_conv1d.weight", tensor.F32, convK, convDim)
			add(p+"ssm_dt.bias", tensor.F32, rank)
			add(p+"ssm_a", tensor.F32, rank)
			add(p+"ssm_norm.weight", tensor.F32, state)
		} else {
			add(p+"attn_q.weight", tensor.F32, h, 2*heads*dim)
			add(p+"attn_k.weight", tensor.F32, h, kvHeads*dim)
			add(p+"attn_v.weight", tensor.F32, h, kvHeads*dim)
			add(p+"attn_output.weight", tensor.F32, heads*dim, h)
			add(p+"attn_q_norm.weight", tensor.F32, dim)
			add(p+"attn_k_norm.weight", tensor.F32, dim)
			add(p+"indexer.q_proj.weight", tensor.BF16, h, idxHeads*dim)
			add(p+"indexer.k_proj.weight", tensor.BF16, h, dim)
			add(p+"indexer.q_norm.weight", tensor.F32, dim)
			add(p+"indexer.k_norm.weight", tensor.F32, dim)
		}
	}
	return b.write(path)
}

func fillQwen4Weight(rng *rand.Rand, data []byte, size int, name string, dtype tensor.DType) {
	for off := 0; off < len(data); off += size {
		block := data[off : off+size]
		switch dtype {
		case tensor.F32, tensor.F16, tensor.BF16:
			v := (rng.Float32() - 0.5) / 8
			if strings.Contains(name, "norm") {
				v += 1
			} else if strings.HasSuffix(name, ".ssm_a") {
				v -= 0.5
			}
			switch dtype {
			case tensor.F32:
				binary.LittleEndian.PutUint32(block, math.Float32bits(v))
			case tensor.F16:
				binary.LittleEndian.PutUint16(block, tensor.Float32ToFloat16(v))
			case tensor.BF16:
				binary.LittleEndian.PutUint16(block, uint16(math.Float32bits(v)>>16))
			}
		default:
			for i := range block {
				block[i] = byte(rng.Uint32())
			}
			putScale := func(at int, scale float32) {
				binary.LittleEndian.PutUint16(block[at:], tensor.Float32ToFloat16(scale))
			}
			switch dtype {
			case tensor.Q2_0:
				putScale(0, 1.0/64)
			case tensor.Q4_K, tensor.Q5_K:
				putScale(0, 1.0/32768)
				putScale(2, 1.0/32768)
			case tensor.Q6_K:
				putScale(208, 1.0/131072)
			case tensor.Q8_0, tensor.IQ4NL:
				putScale(0, 1.0/4096)
			case tensor.IQ2S, tensor.IQ3S, tensor.IQ4XS, tensor.IQ3XXS:
				putScale(0, 1.0/65536)
			default:
				panic("unexpected qwen4exp fixture dtype")
			}
		}
	}
}
