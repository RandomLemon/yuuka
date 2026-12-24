// Package engine drives single-request prefill, decode, sampling, and stop
// handling for a loaded model.
package engine

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/yuuka-ai/yuuka/engine/cpu"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
	"github.com/yuuka-ai/yuuka/tokenizer/stream"
)

// ErrStop is returned by an OnToken callback to terminate generation cleanly.
var ErrStop = errors.New("generation stopped by callback")

// GenerateOptions controls one generation request.
type GenerateOptions struct {
	MaxTokens int
	// StopTokens are checked before a token is emitted. EOS is always a stop
	// token when the tokenizer defines one.
	StopTokens []int32
	// IgnoreEOS continues generation past the tokenizer EOS token. It is used
	// by benchmarks that need a fixed decode count.
	IgnoreEOS bool
	// OnToken receives each decoded text delta. It must not retain the slice
	// beyond the call.
	OnToken func(token int32, delta string) error
	// Speculative enables exact greedy speculative decoding. It requires a
	// runtime implementing SpeculativeRuntime and a greedy sampler.
	Speculative *SpeculativeOptions
}

// StopSet builds the token set that terminates generation: every explicit stop
// token, plus the tokenizer end-of-sequence token when eos is non-negative and
// ignoreEOS is false.
func StopSet(stopTokens []int32, eos int32, ignoreEOS bool) map[int32]struct{} {
	stops := make(map[int32]struct{}, len(stopTokens)+1)
	for _, id := range stopTokens {
		stops[id] = struct{}{}
	}
	if eos >= 0 && !ignoreEOS {
		stops[eos] = struct{}{}
	}
	return stops
}

// GenerateResult reports emitted tokens, text, timings, and the stop reason.
type GenerateResult struct {
	Tokens         []int32
	Text           string
	PromptTokens   int
	OutputTokens   int
	FinishReason   string
	PrefillTime    time.Duration
	DecodeTime     time.Duration
	TimeToFirst    time.Duration
	PromptTokensPS float64
	DecodeTokensPS float64
	// DraftTokens and AcceptedDraft report speculative verification results.
	DraftTokens   int
	AcceptedDraft int
}

// MTPRuntime is the additional execution surface for exact greedy speculative
// decoding with a runtime's built-in multi-token-prediction draft block.
// Generate prefers this surface when the runtime has an MTP block and the
// caller did not set SpeculativeOptions.DisableMTP; runtimes without one keep
// the prompt-lookup draft path through SpeculativeRuntime.
type MTPRuntime interface {
	Runtime
	// HasMTP reports whether this runtime loaded a usable draft block.
	HasMTP() bool
	// GenerateMTP resets the runtime, prefills prompt, and runs exact greedy
	// MTP speculative decoding for at most maxTokens emitted tokens. emit is
	// called for each accepted token in order; stop=true ends generation after
	// that token and a non-nil error aborts. It returns the proposed and
	// accepted draft counts and the prefill duration. State after an early stop,
	// cancellation, or error is unspecified until Reset.
	GenerateMTP(ctx context.Context, prompt []int32, maxTokens, maxDraft int,
		emit func(token int32) (stop bool, err error)) (drafted, accepted int, prefill time.Duration, err error)
}

// SpeculativeRuntime is the additional execution surface required for exact
// greedy speculative decoding. It exposes per-position logits and a rollback
// point for partially accepted draft blocks.
type SpeculativeRuntime interface {
	Runtime
	// PrefillLogits processes tokens and returns logits for every position.
	PrefillLogits(tokens []int32) ([][]float32, error)
	// SnapshotState captures model state and the current absolute position.
	SnapshotState() ([]byte, int, error)
	// RestoreState restores a snapshot and rewinds to position.
	RestoreState(data []byte, position int) error
}

// Runtime is the execution surface used by the generation loop. The CPU
// reference backend and the HIP backend both implement it. Reset rewinds the
// request to position zero and returns an error on a closed runtime or when
// device state could not be reset; callers must handle its error before
// submitting more work.
type Runtime interface {
	Reset() error
	Forward(tokens []int32) ([]float32, error)
	Step(token int32) ([]float32, error)
	Capacity() int
	VocabSize() int
	Close() error
}

var (
	_ Runtime            = (*cpu.Runtime)(nil)
	_ SpeculativeRuntime = (*cpu.Runtime)(nil)
	_ Runtime            = (*cpu.Qwen4Runtime)(nil)
	_ SpeculativeRuntime = (*cpu.Qwen4Runtime)(nil)
)

// Engine owns a runtime, tokenizer, and sampler.
type Engine struct {
	Runtime   Runtime
	Tokenizer *tokenizer.Tokenizer
	Sampler   *Sampler
}

// New creates a CPU reference engine with a KV cache in DefaultKVFormat.
// capacity must not exceed the model context length.
func New(model *qwen35.Model, tok *tokenizer.Tokenizer, capacity int, sampler *Sampler) (*Engine, error) {
	return NewWithKVFormat(model, tok, capacity, sampler, qwen35.DefaultKVFormat)
}

// NewWithKVFormat creates a CPU reference engine with an explicit KV cache
// format.
func NewWithKVFormat(model *qwen35.Model, tok *tokenizer.Tokenizer, capacity int, sampler *Sampler, format qwen35.KVFormat) (*Engine, error) {
	runtime, err := cpu.NewRuntime(model, capacity, format)
	if err != nil {
		return nil, err
	}
	return NewWithRuntime(runtime, tok, sampler)
}

// NewQwen4Exp creates a Flash-Next CPU reference engine with F16 KV.
// The model's GGUF reader must remain open while the engine is in use.
func NewQwen4Exp(model *qwen4exp.Model, tok *tokenizer.Tokenizer, capacity int, sampler *Sampler) (*Engine, error) {
	return NewQwen4ExpWithKVFormat(model, tok, capacity, sampler, memory.DefaultKVFormat)
}

// NewQwen4ExpWithKVFormat creates a Flash-Next CPU engine with packed KV in
// the requested format and validates capacity against the model context.
func NewQwen4ExpWithKVFormat(model *qwen4exp.Model, tok *tokenizer.Tokenizer, capacity int, sampler *Sampler, format memory.KVFormat) (*Engine, error) {
	if model == nil || tok == nil {
		return nil, fmt.Errorf("model and tokenizer are required")
	}
	runtime, err := cpu.NewQwen4Runtime(model, capacity, format)
	if err != nil {
		return nil, err
	}
	return NewWithRuntime(runtime, tok, sampler)
}

// Close releases the runtime. It is idempotent.
func (e *Engine) Close() error {
	if e == nil || e.Runtime == nil {
		return nil
	}
	return e.Runtime.Close()
}

// NewWithRuntime creates an engine over an explicit runtime.
func NewWithRuntime(runtime Runtime, tok *tokenizer.Tokenizer, sampler *Sampler) (*Engine, error) {
	if runtime == nil || tok == nil {
		return nil, fmt.Errorf("runtime and tokenizer are required")
	}
	if sampler == nil {
		var err error
		sampler, err = NewSampler(SamplerConfig{}, runtime.VocabSize())
		if err != nil {
			return nil, err
		}
	}
	return &Engine{Runtime: runtime, Tokenizer: tok, Sampler: sampler}, nil
}

// Generate runs one prompt through the model and returns the generated tokens.
// If ctx is cancelled before or during generation, Generate returns an error
// matching context.Canceled or context.DeadlineExceeded (never nil). When
// tokens were already produced, the partial result (FinishReason "cancelled"
// with Text/OutputTokens/timings) is returned alongside ctx.Err(); otherwise
// the result is nil.
func (e *Engine) Generate(ctx context.Context, prompt []int32, opts GenerateOptions) (*GenerateResult, error) {
	if opts.Speculative != nil {
		return e.generateSpeculative(ctx, prompt, opts)
	}
	if len(prompt) == 0 {
		return nil, fmt.Errorf("prompt is empty")
	}
	if opts.MaxTokens <= 0 {
		return nil, fmt.Errorf("max tokens must be positive")
	}
	if len(prompt) > e.Runtime.Capacity() {
		return nil, fmt.Errorf("prompt length %d exceeds context capacity %d",
			len(prompt), e.Runtime.Capacity())
	}
	remaining := e.Runtime.Capacity() - len(prompt)
	if opts.MaxTokens > remaining {
		opts.MaxTokens = remaining
	}
	if opts.MaxTokens <= 0 {
		return nil, fmt.Errorf("no context space remains for generated tokens")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if err := e.Runtime.Reset(); err != nil {
		return nil, fmt.Errorf("reset runtime: %w", err)
	}
	result := &GenerateResult{PromptTokens: len(prompt)}
	started := time.Now()
	logits, err := e.Runtime.Forward(prompt)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("prefill: %w", err)
	}
	result.PrefillTime = time.Since(started)
	if len(prompt) > 0 {
		result.PromptTokensPS = float64(len(prompt)) / result.PrefillTime.Seconds()
	}

	stops := StopSet(opts.StopTokens, e.Tokenizer.EOSToken(), opts.IgnoreEOS)

	text := &stream.Decoder{}
	result.Tokens = make([]int32, 0, opts.MaxTokens)
	firstTokenAt := time.Time{}
	result.FinishReason = "length"
	for i := 0; i < opts.MaxTokens; i++ {
		if err := ctx.Err(); err != nil {
			result.FinishReason = "cancelled"
			break
		}
		token, err := e.Sampler.Sample(logits)
		if err != nil {
			return nil, err
		}
		if _, stop := stops[token]; stop {
			result.FinishReason = "stop"
			break
		}
		piece, err := e.Tokenizer.DecodeToken(token)
		if err != nil {
			return nil, err
		}
		delta := text.Feed(piece)
		if firstTokenAt.IsZero() {
			firstTokenAt = time.Now()
			result.TimeToFirst = firstTokenAt.Sub(started)
		}
		result.Tokens = append(result.Tokens, token)
		if delta != "" && opts.OnToken != nil {
			if err := opts.OnToken(token, delta); err != nil {
				if ctx.Err() != nil {
					result.FinishReason = "cancelled"
					result.Text = text.Text()
					result.OutputTokens = len(result.Tokens)
					return result, ctx.Err()
				}
				if errors.Is(err, ErrStop) {
					result.FinishReason = "stop"
					result.Text = text.Text()
					result.OutputTokens = len(result.Tokens)
					return result, nil
				}
				return nil, err
			}
		}
		if i+1 == opts.MaxTokens {
			break
		}
		logits, err = e.Runtime.Step(token)
		if err != nil {
			if ctx.Err() != nil {
				result.FinishReason = "cancelled"
				result.Text = text.Text()
				result.OutputTokens = len(result.Tokens)
				return result, ctx.Err()
			}
			return nil, fmt.Errorf("decode: %w", err)
		}
	}
	if delta := text.Flush(); delta != "" && opts.OnToken != nil {
		if err := opts.OnToken(-1, delta); err != nil {
			if ctx.Err() != nil {
				result.FinishReason = "cancelled"
				result.Text = text.Text()
				result.OutputTokens = len(result.Tokens)
				return result, ctx.Err()
			}
			if errors.Is(err, ErrStop) {
				result.FinishReason = "stop"
				result.Text = text.Text()
				result.OutputTokens = len(result.Tokens)
				return result, nil
			}
			return nil, err
		}
	}
	result.Text = text.Text()
	result.OutputTokens = len(result.Tokens)
	if result.OutputTokens > 1 && !firstTokenAt.IsZero() {
		result.DecodeTime = time.Since(firstTokenAt)
		if result.DecodeTime > 0 {
			result.DecodeTokensPS = float64(result.OutputTokens-1) / result.DecodeTime.Seconds()
		}
	}
	if ctx.Err() != nil {
		result.FinishReason = "cancelled"
		return result, ctx.Err()
	}
	return result, nil
}
