// Package modelload provides shared GGUF model loading and explicit CPU/HIP
// runtime and serving backend assembly for the CLI and server. Factory
// selection uses plain functions and explicit switches (no init registries).
package modelload

import (
	"errors"
	"fmt"
	"strings"

	"github.com/yuuka-ai/yuuka/engine"
	enginecpu "github.com/yuuka-ai/yuuka/engine/cpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/serving"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// Loaded is one loaded GGUF model with its tokenizer. Exactly one of Qwen35
// or Qwen4 is non-nil according to general.architecture. The Reader mapping
// backs weight views and must stay open until the Loaded model is closed.
type Loaded struct {
	Reader    *gguf.Reader
	Tokenizer *tokenizer.Tokenizer
	Arch      string
	Qwen35    *qwen35.Model
	Qwen4     *qwen4exp.Model
}

// Load validates architecture and loads the tokenizer and model from an open
// GGUF reader. It does not close r; the caller retains reader ownership.
func Load(r *gguf.Reader) (*Loaded, error) {
	if r == nil {
		return nil, fmt.Errorf("modelload: nil reader")
	}
	tok, err := tokenizer.NewFromGGUF(r)
	if err != nil {
		return nil, err
	}
	arch, err := r.String("general.architecture")
	if err != nil {
		return nil, err
	}
	l := &Loaded{Reader: r, Tokenizer: tok, Arch: arch}
	switch arch {
	case qwen35.Architecture, qwen35.MoEArchitecture:
		l.Qwen35, err = qwen35.Load(r)
	case qwen4exp.Architecture:
		l.Qwen4, err = qwen4exp.Load(r)
	default:
		err = fmt.Errorf("modelload: model architecture %q is not supported", arch)
	}
	if err != nil {
		return nil, err
	}
	return l, nil
}

// Open opens path with optional extra shard files and loads a Loaded model.
// It closes the reader on failure; on success the caller owns Loaded.Close.
func Open(path string, shards []string) (*Loaded, error) {
	if path == "" {
		return nil, fmt.Errorf("modelload: model path is required")
	}
	r, err := gguf.OpenWithShards(path, shards)
	if err != nil {
		return nil, err
	}
	l, err := Load(r)
	if err != nil {
		return nil, errors.Join(err, r.Close())
	}
	return l, nil
}

// Close closes the underlying GGUF reader. Nil-safe.
func (l *Loaded) Close() error {
	if l == nil || l.Reader == nil {
		return nil
	}
	return l.Reader.Close()
}

// ContextLength returns the model context length.
func (l *Loaded) ContextLength() int {
	if l.Qwen4 != nil {
		return int(l.Qwen4.Config.ContextLength)
	}
	return l.Qwen35.Config.ContextLength
}

// VocabSize returns the model vocabulary size.
func (l *Loaded) VocabSize() int {
	if l.Qwen4 != nil {
		return int(l.Qwen4.Config.VocabSize)
	}
	return l.Qwen35.Config.VocabSize
}

// DefaultStopTokens returns model-specific stop tokens beyond tokenizer EOS.
func (l *Loaded) DefaultStopTokens() []int32 {
	if l.Qwen4 != nil && l.Qwen4.Config != nil {
		return l.Qwen4.Config.DefaultStopTokens()
	}
	return nil
}

// QuantizationLabel returns the GGUF general.file_type label used by chunk
// heuristics.
func (l *Loaded) QuantizationLabel() string { return QuantizationLabel(l.Reader) }

// Qwen35Config returns the qwen35 config (nil for qwen4exp models).
func (l *Loaded) Qwen35Config() *qwen35.Config {
	if l.Qwen35 == nil {
		return nil
	}
	return l.Qwen35.Config
}

// ParseKVFormat parses a KV cache format name using memory.ParseKVFormat.
func (l *Loaded) ParseKVFormat(name string) (memory.KVFormat, error) {
	return memory.ParseKVFormat(strings.TrimSpace(name))
}

// NewCPUEngine builds a CPU reference engine over this model with explicit KV
// format.
func (l *Loaded) NewCPUEngine(capacity int, sampler *engine.Sampler, format memory.KVFormat) (*engine.Engine, error) {
	if l.Qwen4 != nil {
		return enginecpu.NewQwen4ExpEngineWithKVFormat(l.Qwen4, l.Tokenizer, capacity, sampler, format)
	}
	return enginecpu.NewEngineWithKVFormat(l.Qwen35, l.Tokenizer, capacity, sampler, format)
}

// HIPRuntimeConfig holds HIP runtime assembly parameters independent of HIP
// build tags so both hip and non-hip builds share one signature.
type HIPRuntimeConfig struct {
	KVType            tensor.DType
	Format            memory.KVFormat
	KVTypeSet         bool
	PrefillChunkRows  int
	ChunkPromptTokens int
	ChunkExplicit     bool
	Graph             bool
	NoPackedHCDown    bool
	PrefillExact      bool
	ReencodePrefillQ8 bool
}

// ServingBackendConfig holds serving backend assembly parameters shared by
// CPU and HIP builds.
type ServingBackendConfig struct {
	Backend           string
	Blocks            int
	BlockSize         int
	PrefillChunk      int
	PrefillExact      bool
	NoPackedHCDown    bool
	ReencodePrefillQ8 bool
	Graph             bool
	ModelKey          string
	KVFormat          memory.KVFormat
}

// NewServingBackend builds the requested ("cpu" or "hip") serving backend.
func NewServingBackend(l *Loaded, cfg ServingBackendConfig) (serving.Backend, error) {
	switch cfg.Backend {
	case "cpu":
		if l.Qwen4 != nil {
			return servicpu.NewQwen4ExpBackendWithFormat(l.Qwen4, cfg.ModelKey, cfg.Blocks, cfg.BlockSize, cfg.KVFormat)
		}
		return servicpu.NewQwen35BackendWithFormat(l.Qwen35, cfg.ModelKey, cfg.Blocks, cfg.BlockSize, cfg.KVFormat)
	case "hip":
		return newHIPServingBackend(l, cfg)
	default:
		return nil, fmt.Errorf("unknown backend %q", cfg.Backend)
	}
}
