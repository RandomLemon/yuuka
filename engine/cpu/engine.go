package cpu

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// Compile-time checks that CPU reference runtimes satisfy engine interfaces.
var (
	_ engine.Runtime                  = (*Runtime)(nil)
	_ engine.SpeculativeRuntime       = (*Runtime)(nil)
	_ engine.Runtime                  = (*Qwen4Runtime)(nil)
	_ engine.SpeculativeRuntime       = (*Qwen4Runtime)(nil)
	_ engine.DefaultStopTokenProvider = (*Qwen4Runtime)(nil)
)

// NewEngine creates a CPU reference engine with a KV cache in DefaultKVFormat.
// capacity must not exceed the model context length.
func NewEngine(model *qwen35.Model, tok *tokenizer.Tokenizer, capacity int, sampler *engine.Sampler) (*engine.Engine, error) {
	return NewEngineWithKVFormat(model, tok, capacity, sampler, qwen35.DefaultKVFormat)
}

// NewEngineWithKVFormat creates a CPU reference engine with an explicit KV
// cache format.
func NewEngineWithKVFormat(model *qwen35.Model, tok *tokenizer.Tokenizer, capacity int, sampler *engine.Sampler, format qwen35.KVFormat) (*engine.Engine, error) {
	runtime, err := NewRuntime(model, capacity, format)
	if err != nil {
		return nil, err
	}
	return engine.NewWithRuntime(runtime, tok, sampler)
}

// NewQwen4ExpEngine creates a Flash-Next CPU reference engine with F16 KV.
// The model's GGUF reader must remain open while the engine is in use.
func NewQwen4ExpEngine(model *qwen4exp.Model, tok *tokenizer.Tokenizer, capacity int, sampler *engine.Sampler) (*engine.Engine, error) {
	return NewQwen4ExpEngineWithKVFormat(model, tok, capacity, sampler, memory.DefaultKVFormat)
}

// NewQwen4ExpEngineWithKVFormat creates a Flash-Next CPU engine with packed KV
// in the requested format and validates capacity against the model context.
func NewQwen4ExpEngineWithKVFormat(model *qwen4exp.Model, tok *tokenizer.Tokenizer, capacity int, sampler *engine.Sampler, format memory.KVFormat) (*engine.Engine, error) {
	if model == nil || tok == nil {
		return nil, fmt.Errorf("model and tokenizer are required")
	}
	runtime, err := NewQwen4Runtime(model, capacity, format)
	if err != nil {
		return nil, err
	}
	return engine.NewWithRuntime(runtime, tok, sampler)
}
