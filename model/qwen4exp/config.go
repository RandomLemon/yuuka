// Package qwen4exp validates and loads the Qwen3.8-Flash-Next GGUF architecture.
package qwen4exp

import (
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/gguf"
)

// Architecture is the GGUF architecture identifier for Qwen3.8-Flash-Next.
const Architecture = "qwen4exp"

const metadataPrefix = Architecture + "."

// Config describes the validated dimensions and topology of a qwen4exp model.
// BlockCount counts the executed text-trunk layers only; a trailing MTP draft
// block is validated from metadata and bound as a separate draft head, not as
// a trunk layer.
type Config struct {
	BlockCount, ContextLength, HiddenSize, VocabSize int64
	HeadCount, KVHeadCount, HeadDim                  int64
	RoPEDim                                          int64
	RoPESections                                     []int64
	RoPEFreqBase, RMSNormEps                         float64
	FullAttentionInterval                            int64
	CompressRatios                                   []int64
	IndexerHeadCount, IndexerHeadDim, IndexerTopK    int64
	SSMConvKernel, SSMStateSize, SSMGroupCount       int64
	SSMTimeStepRank, SSMInnerSize                    int64
	ExpertCount, ExpertUsedCount                     int64
	ExpertFFNSize, SharedFFNSize                     int64
	HCCount, HCLowRank                               int64
	PLE                                              PLEConfig
	// TotalBlockCount is the GGUF block_count, which may include the MTP draft
	// block. NextNPredictLayers is its nextn_predict_layers value, and
	// MTPCompressRatio is the sparse compression ratio of the first MTP block,
	// or zero when the file has none. LoadConfig leaves TotalBlockCount at zero
	// for manually constructed configurations.
	TotalBlockCount    int64
	NextNPredictLayers int64
	MTPCompressRatio   int64

	hcWidth, queryWidth, kvWidth, indexerWidth, convWidth int64
}

// PLEConfig describes the layers, hash parameters, and head geometry used by
// the per-layer n-gram embedding table.
type PLEConfig struct {
	Layers                                        []int64
	NGramSize, HeadsPerNGram, HeadCount           int64
	HeadDim, ConvKernel, EOSTokenID               int64
	ImageTokenID                                  *int64 // nil when absent
	LayerMultipliers, HeadOffsets, HeadVocabSizes []uint64

	minRows uint64
}

// allRatios returns the compression ratios of the text-trunk layers followed
// by the MTP draft block's ratio when the file carries one. The draft block is
// not a trunk layer, but it owns one sparse-attention KV track.
func (c *Config) allRatios() []int64 {
	if c.MTPCompressRatio == 0 {
		return c.CompressRatios
	}
	out := make([]int64, len(c.CompressRatios)+1)
	copy(out, c.CompressRatios)
	out[len(c.CompressRatios)] = c.MTPCompressRatio
	return out
}

// LoadConfig parses the qwen4exp metadata and validates dependent dimensions
// before any tensors are bound.
func LoadConfig(r *gguf.Reader) (*Config, error) {
	return loadConfig(r.Metadata())
}

func loadConfig(md map[string]gguf.Value) (*Config, error) {
	arch, err := readMetadata(md, "general.architecture", gguf.Value.AsString)
	if err != nil {
		return nil, err
	}
	if arch != Architecture {
		return nil, fmt.Errorf("%w: general.architecture is %q, want %q", gguf.ErrInvalidModel, arch, Architecture)
	}
	c := &Config{}
	for _, field := range []struct {
		key string
		dst *int64
		min int64
	}{
		{"block_count", &c.TotalBlockCount, 1},
		{"context_length", &c.ContextLength, 1},
		{"embedding_length", &c.HiddenSize, 1},
		{"attention.head_count", &c.HeadCount, 1},
		{"attention.head_count_kv", &c.KVHeadCount, 1},
		{"attention.key_length", &c.HeadDim, 1},
		{"full_attention_interval", &c.FullAttentionInterval, 1},
		{"rope.dimension_count", &c.RoPEDim, 0},
		{"ssm.conv_kernel", &c.SSMConvKernel, 2},
		{"ssm.state_size", &c.SSMStateSize, 1},
		{"ssm.group_count", &c.SSMGroupCount, 1},
		{"ssm.time_step_rank", &c.SSMTimeStepRank, 1},
		{"ssm.inner_size", &c.SSMInnerSize, 1},
		{"expert_count", &c.ExpertCount, 1},
		{"expert_used_count", &c.ExpertUsedCount, 1},
		{"hyper_connection.count", &c.HCCount, 2},
		{"hyper_connection.low_rank", &c.HCLowRank, 1},
		{"attention.indexer.head_count", &c.IndexerHeadCount, 1},
		{"attention.indexer.key_length", &c.IndexerHeadDim, 1},
		{"attention.indexer.top_k", &c.IndexerTopK, 1},
		{"ple.ngram_size", &c.PLE.NGramSize, 2},
		{"ple.heads_per_ngram", &c.PLE.HeadsPerNGram, 1},
		{"ple.conv_kernel", &c.PLE.ConvKernel, 2},
		{"ple.eos_token_id", &c.PLE.EOSTokenID, 0},
		{"embedding_length_per_layer_input", &c.PLE.HeadDim, 1},
	} {
		key := metadataPrefix + field.key
		n, err := readMetadata(md, key, gguf.Value.AsInt)
		if err != nil {
			return nil, err
		}
		if n < field.min {
			return nil, fmt.Errorf("%w: %s is %d, want >= %d", gguf.ErrInvalidModel, key, n, field.min)
		}
		*field.dst = n
	}
	if key := metadataPrefix + "nextn_predict_layers"; hasMetadata(md, key) {
		n, err := readMetadata(md, key, gguf.Value.AsInt)
		if err != nil {
			return nil, err
		}
		if n < 0 || n > 1 {
			return nil, fmt.Errorf("%w: %s is %d, want 0 or 1", gguf.ErrInvalidModel, key, n)
		}
		c.NextNPredictLayers = n
	}
	if c.BlockCount = c.TotalBlockCount - c.NextNPredictLayers; c.BlockCount <= 0 {
		return nil, fmt.Errorf("%w: %s is %d with %d MTP layers, want at least one decoder layer",
			gguf.ErrInvalidModel, metadataPrefix+"block_count", c.TotalBlockCount, c.NextNPredictLayers)
	}
	for _, field := range []struct {
		key string
		dst *float64
	}{
		{"attention.layer_norm_rms_epsilon", &c.RMSNormEps},
		{"rope.freq_base", &c.RoPEFreqBase},
	} {
		key := metadataPrefix + field.key
		f, err := readMetadata(md, key, gguf.Value.AsFloat)
		if err != nil {
			return nil, err
		}
		if !(f > 0) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("%w: %s must be positive and finite", gguf.ErrInvalidModel, key)
		}
		*field.dst = f
	}
	valueDim, err := readMetadata(md, metadataPrefix+"attention.value_length", gguf.Value.AsInt)
	if err != nil {
		return nil, err
	}
	if valueDim != c.HeadDim {
		return nil, fmt.Errorf("%w: attention.value_length %d differs from attention.key_length %d", gguf.ErrInvalidModel, valueDim, c.HeadDim)
	}
	allRatios, err := readMetadata(md, metadataPrefix+"attention.compress_ratios", gguf.Value.AsInts)
	if err != nil {
		return nil, err
	}
	if int64(len(allRatios)) != c.TotalBlockCount {
		return nil, fmt.Errorf("%w: %s has %d entries, want %d",
			gguf.ErrInvalidModel, metadataPrefix+"attention.compress_ratios", len(allRatios), c.TotalBlockCount)
	}
	c.CompressRatios = allRatios[:c.BlockCount]
	if c.NextNPredictLayers == 1 {
		if c.MTPCompressRatio = allRatios[c.BlockCount]; c.MTPCompressRatio <= 0 || c.IndexerTopK%c.MTPCompressRatio != 0 {
			return nil, fmt.Errorf("%w: %s[%d] = %d conflicts with the indexer top_k",
				gguf.ErrInvalidModel, metadataPrefix+"attention.compress_ratios", c.BlockCount, c.MTPCompressRatio)
		}
	}
	if key := metadataPrefix + "rope.dimension_sections"; hasMetadata(md, key) {
		if c.RoPESections, err = readMetadata(md, key, gguf.Value.AsInts); err != nil {
			return nil, err
		}
		if len(c.RoPESections) != 4 {
			return nil, fmt.Errorf("%w: %s has %d entries, want 4", gguf.ErrInvalidModel, key, len(c.RoPESections))
		}
	}
	if key := metadataPrefix + "rope.scaling.type"; hasMetadata(md, key) {
		scaling, err := readMetadata(md, key, gguf.Value.AsString)
		if err != nil {
			return nil, err
		}
		switch scaling {
		case "", "none", "default":
		default:
			return nil, fmt.Errorf("%w: %s %q is unsupported", gguf.ErrInvalidModel, key, scaling)
		}
	}
	if c.PLE.Layers, err = readMetadata(md, metadataPrefix+"ple.layers", gguf.Value.AsInts); err != nil {
		return nil, err
	}
	if key := metadataPrefix + "ple.image_token_id"; hasMetadata(md, key) {
		id, err := readMetadata(md, key, gguf.Value.AsInt)
		if err != nil {
			return nil, err
		}
		c.PLE.ImageTokenID = &id
	}
	for _, field := range []struct {
		key string
		dst *[]uint64
	}{
		{"ple.layer_multipliers", &c.PLE.LayerMultipliers},
		{"ple.head_offsets", &c.PLE.HeadOffsets},
		{"ple.head_vocab_sizes", &c.PLE.HeadVocabSizes},
	} {
		if *field.dst, err = readMetadata(md, metadataPrefix+field.key, gguf.Value.AsUints); err != nil {
			return nil, err
		}
	}
	if c.ExpertFFNSize, err = readMetadata(md, metadataPrefix+"expert_feed_forward_length", uniformExpertWidth); err != nil {
		return nil, err
	}
	c.SharedFFNSize = c.ExpertFFNSize
	if key := metadataPrefix + "expert_shared_feed_forward_length"; hasMetadata(md, key) {
		if c.SharedFFNSize, err = readMetadata(md, key, gguf.Value.AsInt); err != nil {
			return nil, err
		}
		if c.SharedFFNSize <= 0 {
			return nil, fmt.Errorf("%w: %s must be positive", gguf.ErrInvalidModel, key)
		}
	}
	if hasMetadata(md, "tokenizer.ggml.tokens") {
		tokens, err := readMetadata(md, "tokenizer.ggml.tokens", gguf.Value.AsStrings)
		if err != nil {
			return nil, err
		}
		c.VocabSize = int64(len(tokens))
	} else if c.VocabSize, err = readMetadata(md, metadataPrefix+"vocab_size", gguf.Value.AsInt); err != nil {
		return nil, err
	}
	if c.VocabSize <= 0 {
		return nil, fmt.Errorf("%w: vocabulary must be nonempty", gguf.ErrInvalidModel)
	}
	if err := c.validate(); err != nil {
		return nil, fmt.Errorf("%w: %w", gguf.ErrInvalidModel, err)
	}
	return c, nil
}

func hasMetadata(md map[string]gguf.Value, key string) bool {
	_, ok := md[key]
	return ok
}

func readMetadata[T any](md map[string]gguf.Value, key string, convert func(gguf.Value) (T, error)) (T, error) {
	var zero T
	v, ok := md[key]
	if !ok {
		return zero, fmt.Errorf("%w: missing metadata %s", gguf.ErrInvalidModel, key)
	}
	value, err := convert(v)
	if err != nil {
		return zero, fmt.Errorf("%w: %s: %v", gguf.ErrInvalidModel, key, err)
	}
	return value, nil
}

func uniformExpertWidth(v gguf.Value) (int64, error) {
	if v.Type != gguf.MetaArray {
		n, err := v.AsInt()
		if err == nil && n <= 0 {
			err = fmt.Errorf("expert width must be positive")
		}
		return n, err
	}
	widths, err := v.AsInts()
	if err != nil {
		return 0, err
	}
	if len(widths) == 0 || widths[0] <= 0 {
		return 0, fmt.Errorf("expert widths must be nonempty and positive")
	}
	for i, width := range widths {
		if width != widths[0] {
			return 0, fmt.Errorf("expert width differs at layer %d", i)
		}
	}
	return widths[0], nil
}

func (c *Config) validate() error {
	if c.HeadCount%c.KVHeadCount != 0 {
		return fmt.Errorf("attention.head_count must be divisible by attention.head_count_kv")
	}
	if c.RoPEDim%2 != 0 || c.RoPEDim > min(c.HeadDim, c.IndexerHeadDim) {
		return fmt.Errorf("rope.dimension_count %d must be even and fit both attention and indexer head widths", c.RoPEDim)
	}
	if c.RoPESections != nil {
		remaining := c.RoPEDim / 2
		for _, section := range c.RoPESections {
			if section < 0 || section > remaining {
				return fmt.Errorf("rope.dimension_sections must sum to %d pairs", c.RoPEDim/2)
			}
			remaining -= section
		}
		if remaining != 0 {
			return fmt.Errorf("rope.dimension_sections must sum to %d pairs", c.RoPEDim/2)
		}
	}
	if c.SSMTimeStepRank%c.SSMGroupCount != 0 || c.SSMInnerSize%c.SSMStateSize != 0 || c.SSMInnerSize/c.SSMStateSize != c.SSMTimeStepRank {
		return fmt.Errorf("ssm.inner_size must equal ssm.time_step_rank * ssm.state_size, with rank divisible by ssm.group_count")
	}
	if c.ExpertUsedCount > c.ExpertCount {
		return fmt.Errorf("expert_used_count exceeds expert_count")
	}
	if int64(len(c.CompressRatios)) != c.BlockCount {
		return fmt.Errorf("attention.compress_ratios has %d entries, want %d", len(c.CompressRatios), c.BlockCount)
	}
	for i, ratio := range c.CompressRatios {
		qsa := (int64(i)+1)%c.FullAttentionInterval == 0
		if (!qsa && ratio != 0) || (qsa && (ratio <= 0 || c.IndexerTopK%ratio != 0)) {
			return fmt.Errorf("attention.compress_ratios[%d] = %d conflicts with layer type or indexer top_k", i, ratio)
		}
	}
	for _, size := range []struct {
		name string
		a, b int64
		dst  *int64
	}{
		{"hyper-connection width", c.HCCount, c.HiddenSize, &c.hcWidth},
		{"attention query width", c.HeadCount, c.HeadDim, &c.queryWidth},
		{"attention KV width", c.KVHeadCount, c.HeadDim, &c.kvWidth},
		{"indexer query width", c.IndexerHeadCount, c.IndexerHeadDim, &c.indexerWidth},
		{"SSM group width", c.SSMGroupCount, c.SSMStateSize, &c.convWidth},
		{"PLE head count", c.PLE.NGramSize - 1, c.PLE.HeadsPerNGram, &c.PLE.HeadCount},
	} {
		if size.a > math.MaxInt64/size.b {
			return fmt.Errorf("%s overflows", size.name)
		}
		*size.dst = size.a * size.b
	}
	if c.queryWidth > math.MaxInt64/2 || c.convWidth > (math.MaxInt64-c.SSMInnerSize)/2 {
		return fmt.Errorf("gated query or SSM convolution width overflows")
	}
	c.convWidth = 2*c.convWidth + c.SSMInnerSize
	if c.convWidth > math.MaxInt64-c.SSMInnerSize || c.SSMTimeStepRank > math.MaxInt64/2 {
		return fmt.Errorf("fused query/gate or beta/alpha width overflows")
	}
	return c.PLE.validate(c.BlockCount, c.HiddenSize)
}

func (p *PLEConfig) validate(layers, hidden int64) error {
	if hidden%p.HeadDim != 0 || hidden/p.HeadDim != p.HeadCount {
		return fmt.Errorf("PLE head count * embedding_length_per_layer_input must equal embedding_length")
	}
	seen := make(map[int64]bool, len(p.Layers))
	for _, index := range p.Layers {
		if index < 0 || index >= layers || seen[index] {
			return fmt.Errorf("invalid or repeated layer %d in ple.layers", index)
		}
		seen[index] = true
	}
	if int64(len(p.LayerMultipliers)) != p.NGramSize {
		return fmt.Errorf("ple.layer_multipliers must contain %d entries", p.NGramSize)
	}
	if int64(len(p.HeadOffsets)) != p.HeadCount || int64(len(p.HeadVocabSizes)) != p.HeadCount {
		return fmt.Errorf("ple.head_offsets and ple.head_vocab_sizes must contain %d entries each", p.HeadCount)
	}
	for head, size := range p.HeadVocabSizes {
		offset := p.HeadOffsets[head]
		if size == 0 || offset > math.MaxUint64-size {
			return fmt.Errorf("invalid PLE row range for head %d", head)
		}
		p.minRows = max(p.minRows, offset+size)
	}
	return nil
}
