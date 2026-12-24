package engine

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// scriptedSpecRuntime forces a draft block whose first token matches the greedy
// prediction and whose second token does not. It lets the speculative loop test
// partial acceptance, rollback, and replay without depending on model weights.
type scriptedSpecRuntime struct {
	tokens []int32
	logits [16]float32
}

func (r *scriptedSpecRuntime) Reset() error { r.tokens = nil; return nil }

func (r *scriptedSpecRuntime) nextLogits() []float32 {
	logits := r.logits[:]
	clear(logits)
	token := int32(7)
	switch len(r.tokens) {
	case 5:
		token = 3
	case 6:
		token = 4
	case 7:
		token = 5
	case 8:
		token = 6
	}
	logits[token] = 1
	return logits
}

func (r *scriptedSpecRuntime) appendToken(token int32) ([]float32, error) {
	if len(r.tokens) >= r.Capacity() {
		return nil, fmt.Errorf("scripted runtime capacity exhausted")
	}
	r.tokens = append(r.tokens, token)
	return r.nextLogits(), nil
}

func (r *scriptedSpecRuntime) Forward(tokens []int32) ([]float32, error) {
	var logits []float32
	for _, token := range tokens {
		var err error
		logits, err = r.appendToken(token)
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

func (r *scriptedSpecRuntime) Step(token int32) ([]float32, error) {
	return r.appendToken(token)
}

func (r *scriptedSpecRuntime) PrefillLogits(tokens []int32) ([][]float32, error) {
	out := make([][]float32, 0, len(tokens))
	for _, token := range tokens {
		logits, err := r.appendToken(token)
		if err != nil {
			return nil, err
		}
		out = append(out, append([]float32(nil), logits...))
	}
	return out, nil
}

func (r *scriptedSpecRuntime) SnapshotState() ([]byte, int, error) {
	data := make([]byte, len(r.tokens)*4)
	for i, token := range r.tokens {
		binary.LittleEndian.PutUint32(data[i*4:], uint32(token))
	}
	return data, len(r.tokens), nil
}

func (r *scriptedSpecRuntime) RestoreState(data []byte, position int) error {
	if len(data)%4 != 0 || len(data)/4 != position {
		return fmt.Errorf("scripted snapshot has %d bytes for position %d", len(data), position)
	}
	tokens := make([]int32, len(data)/4)
	for i := range tokens {
		tokens[i] = int32(binary.LittleEndian.Uint32(data[i*4:]))
	}
	r.tokens = tokens
	return nil
}

func (r *scriptedSpecRuntime) Capacity() int  { return 32 }
func (r *scriptedSpecRuntime) VocabSize() int { return 16 }
func (r *scriptedSpecRuntime) Close() error   { return nil }

// scriptedMTPRuntime is an MTPRuntime stub that emits a fixed token sequence so
// the engine's MTP path, stop handling, cancellation, and callback errors are
// tested without model weights.
type scriptedMTPRuntime struct {
	hasMTP   bool
	tokens   []int32
	drafted  int
	accepted int
	mtpCalls int
	calls    int
	after    func()
	emitErr  error
}

func (r *scriptedMTPRuntime) Reset() error { return nil }
func (r *scriptedMTPRuntime) Forward([]int32) ([]float32, error) {
	return nil, fmt.Errorf("scripted MTP runtime has no plain prefill")
}
func (r *scriptedMTPRuntime) Step(int32) ([]float32, error) {
	return nil, fmt.Errorf("scripted MTP runtime has no plain decode")
}
func (r *scriptedMTPRuntime) Capacity() int  { return 32 }
func (r *scriptedMTPRuntime) VocabSize() int { return 16 }
func (r *scriptedMTPRuntime) Close() error   { return nil }
func (r *scriptedMTPRuntime) HasMTP() bool   { return r.hasMTP }
func (r *scriptedMTPRuntime) GenerateMTP(ctx context.Context, prompt []int32, maxTokens, maxDraft int,
	emit func(int32) (bool, error)) (int, int, time.Duration, error) {
	r.mtpCalls++
	for _, token := range r.tokens {
		if r.calls >= maxTokens {
			break
		}
		if err := ctx.Err(); err != nil {
			return r.drafted, r.accepted, time.Millisecond, err
		}
		stop, err := emit(token)
		r.calls++
		if err != nil {
			return r.drafted, r.accepted, time.Millisecond, err
		}
		if stop {
			break
		}
		if r.after != nil {
			r.after()
		}
	}
	return r.drafted, r.accepted, time.Millisecond, r.emitErr
}

// scriptedDualRuntime implements both draft surfaces so the DisableMTP fallback
// can be tested against the scripted lookup runtime.
type scriptedDualRuntime struct {
	*scriptedSpecRuntime
	mtpCalls int
}

func (r *scriptedDualRuntime) HasMTP() bool { return true }
func (r *scriptedDualRuntime) GenerateMTP(ctx context.Context, prompt []int32, maxTokens, maxDraft int,
	emit func(int32) (bool, error)) (int, int, time.Duration, error) {
	r.mtpCalls++
	return 0, 0, 0, fmt.Errorf("scripted MTP path must be disabled")
}

func TestSpeculativePartialAcceptanceMatchesGreedy(t *testing.T) {
	base := tinySpecEngine(t)
	defer base.Close()
	runner, err := NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer runner.Close()
	prompt := []int32{1, 2, 3, 1, 2}
	baseline, err := runner.Generate(context.Background(), prompt, GenerateOptions{
		MaxTokens: 4,
		IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	speculative, err := runner.Generate(context.Background(), prompt, GenerateOptions{
		MaxTokens: 4,
		IgnoreEOS: true,
		Speculative: &SpeculativeOptions{
			MaxDraft: 2,
			MinMatch: 2,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(speculative.Tokens, baseline.Tokens) {
		t.Fatalf("speculative tokens %v, want %v", speculative.Tokens, baseline.Tokens)
	}
	if speculative.DraftTokens != 2 || speculative.AcceptedDraft != 1 {
		t.Fatalf("draft/accepted = %d/%d, want 2/1",
			speculative.DraftTokens, speculative.AcceptedDraft)
	}
}

func TestSpeculativeMTPEmitsAndStops(t *testing.T) {
	base := tinySpecEngine(t)
	defer base.Close()
	prompt := []int32{1, 2, 3}
	tokens := []int32{3, 4, 5, 6, 7}

	t.Run("length", func(t *testing.T) {
		rt := &scriptedMTPRuntime{hasMTP: true, tokens: tokens, drafted: 6, accepted: 4}
		runner, err := NewWithRuntime(rt, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		var streamed []int32
		result, err := runner.Generate(context.Background(), prompt, GenerateOptions{
			MaxTokens:   3,
			IgnoreEOS:   true,
			Speculative: &SpeculativeOptions{MaxDraft: 4, MinMatch: 2},
			OnToken: func(token int32, _ string) error {
				streamed = append(streamed, token)
				return nil
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(result.Tokens, tokens[:3]) {
			t.Fatalf("tokens %v, want %v", result.Tokens, tokens[:3])
		}
		if !reflect.DeepEqual(streamed, result.Tokens) {
			t.Fatalf("streamed %v, want %v", streamed, result.Tokens)
		}
		if result.OutputTokens != 3 || result.FinishReason != "length" {
			t.Fatalf("output=%d finish=%q, want 3/length", result.OutputTokens, result.FinishReason)
		}
		if result.DraftTokens != 6 || result.AcceptedDraft != 4 {
			t.Fatalf("draft/accepted = %d/%d, want 6/4", result.DraftTokens, result.AcceptedDraft)
		}
		if result.PrefillTime != time.Millisecond {
			t.Fatalf("prefill = %v, want %v", result.PrefillTime, time.Millisecond)
		}
		if rt.mtpCalls != 1 {
			t.Fatalf("MTP calls = %d, want 1", rt.mtpCalls)
		}
	})

	t.Run("stop token", func(t *testing.T) {
		rt := &scriptedMTPRuntime{hasMTP: true, tokens: tokens}
		runner, err := NewWithRuntime(rt, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		result, err := runner.Generate(context.Background(), prompt, GenerateOptions{
			MaxTokens:   5,
			IgnoreEOS:   true,
			StopTokens:  []int32{5},
			Speculative: &SpeculativeOptions{MaxDraft: 4},
		})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(result.Tokens, []int32{3, 4}) {
			t.Fatalf("tokens %v, want [3 4]", result.Tokens)
		}
		if result.FinishReason != "stop" || result.OutputTokens != 2 {
			t.Fatalf("finish=%q output=%d, want stop/2", result.FinishReason, result.OutputTokens)
		}
	})

	t.Run("callback stop", func(t *testing.T) {
		rt := &scriptedMTPRuntime{hasMTP: true, tokens: tokens}
		runner, err := NewWithRuntime(rt, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		result, err := runner.Generate(context.Background(), prompt, GenerateOptions{
			MaxTokens:   5,
			IgnoreEOS:   true,
			Speculative: &SpeculativeOptions{MaxDraft: 4},
			OnToken: func(token int32, _ string) error {
				if token == 4 {
					return ErrStop
				}
				return nil
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(result.Tokens, []int32{3, 4}) || result.FinishReason != "stop" {
			t.Fatalf("tokens=%v finish=%q, want [3 4]/stop", result.Tokens, result.FinishReason)
		}
	})

	t.Run("cancel after first token", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		rt := &scriptedMTPRuntime{hasMTP: true, tokens: tokens, after: cancel}
		runner, err := NewWithRuntime(rt, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		result, err := runner.Generate(ctx, prompt, GenerateOptions{
			MaxTokens:   5,
			IgnoreEOS:   true,
			Speculative: &SpeculativeOptions{MaxDraft: 4},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled MTP error = %v, want context.Canceled", err)
		}
		if !reflect.DeepEqual(result.Tokens, []int32{3}) || result.FinishReason != "cancelled" {
			t.Fatalf("tokens=%v finish=%q, want [3]/cancelled", result.Tokens, result.FinishReason)
		}
	})

	t.Run("callback error", func(t *testing.T) {
		rt := &scriptedMTPRuntime{hasMTP: true, tokens: tokens}
		runner, err := NewWithRuntime(rt, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		boom := fmt.Errorf("sink failed")
		_, err = runner.Generate(context.Background(), prompt, GenerateOptions{
			MaxTokens:   5,
			IgnoreEOS:   true,
			Speculative: &SpeculativeOptions{MaxDraft: 4},
			OnToken: func(int32, string) error {
				return boom
			},
		})
		if err != boom {
			t.Fatalf("error = %v, want %v", err, boom)
		}
	})
}

func TestSpeculativeMTPCapacityLimits(t *testing.T) {
	base := tinySpecEngine(t)
	defer base.Close()
	tokens := []int32{3, 4, 5}
	run := func(t *testing.T, prompt []int32, maxTokens int, ctx context.Context) (*GenerateResult, *scriptedMTPRuntime, error) {
		t.Helper()
		rt := &scriptedMTPRuntime{hasMTP: true, tokens: tokens}
		runner, err := NewWithRuntime(rt, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		if ctx == nil {
			ctx = context.Background()
		}
		result, err := runner.Generate(ctx, prompt, GenerateOptions{
			MaxTokens:   maxTokens,
			IgnoreEOS:   true,
			Speculative: &SpeculativeOptions{MaxDraft: 4},
		})
		return result, rt, err
	}

	t.Run("prompt exceeds context", func(t *testing.T) {
		prompt := make([]int32, 33)
		for i := range prompt {
			prompt[i] = 1
		}
		_, rt, err := run(t, prompt, 4, nil)
		if err == nil || !strings.Contains(err.Error(), "exceeds context capacity") {
			t.Fatalf("error = %v, want context capacity error", err)
		}
		if rt.mtpCalls != 0 {
			t.Fatalf("MTP calls = %d, want 0 after capacity rejection", rt.mtpCalls)
		}
	})

	t.Run("prompt fills context", func(t *testing.T) {
		prompt := make([]int32, 32)
		for i := range prompt {
			prompt[i] = 1
		}
		_, rt, err := run(t, prompt, 4, nil)
		if err == nil || !strings.Contains(err.Error(), "no context space remains") {
			t.Fatalf("error = %v, want no-context-space error", err)
		}
		if rt.mtpCalls != 0 {
			t.Fatalf("MTP calls = %d, want 0 after full-capacity rejection", rt.mtpCalls)
		}
	})

	t.Run("output budget clipped to context", func(t *testing.T) {
		prompt := make([]int32, 30)
		for i := range prompt {
			prompt[i] = 1
		}
		result, rt, err := run(t, prompt, 10, nil)
		if err != nil {
			t.Fatal(err)
		}
		if result.OutputTokens != 2 || !reflect.DeepEqual(result.Tokens, tokens[:2]) {
			t.Fatalf("output=%d tokens=%v, want 2/%v", result.OutputTokens, result.Tokens, tokens[:2])
		}
		if result.FinishReason != "length" {
			t.Fatalf("finish=%q, want length", result.FinishReason)
		}
		if rt.mtpCalls != 1 {
			t.Fatalf("MTP calls = %d, want 1", rt.mtpCalls)
		}
	})

	t.Run("cancelled before prefill", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, rt, err := run(t, []int32{1, 2}, 4, ctx)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("error = %v, want context.Canceled", err)
		}
		if rt.mtpCalls != 0 {
			t.Fatalf("MTP calls = %d, want 0 for a cancelled request", rt.mtpCalls)
		}
	})

	t.Run("empty prompt rejected", func(t *testing.T) {
		_, rt, err := run(t, nil, 4, nil)
		if err == nil || !strings.Contains(err.Error(), "prompt is empty") {
			t.Fatalf("error = %v, want empty-prompt error", err)
		}
		if rt.mtpCalls != 0 {
			t.Fatalf("MTP calls = %d, want 0 for an empty prompt", rt.mtpCalls)
		}
	})
}

func TestSpeculativeDisableMTPFallsBackToLookup(t *testing.T) {
	base := tinySpecEngine(t)
	defer base.Close()
	rt := &scriptedDualRuntime{scriptedSpecRuntime: &scriptedSpecRuntime{}}
	runner, err := NewWithRuntime(rt, base.Tokenizer, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer runner.Close()
	result, err := runner.Generate(context.Background(), []int32{1, 2, 3, 1, 2}, GenerateOptions{
		MaxTokens: 4,
		IgnoreEOS: true,
		Speculative: &SpeculativeOptions{
			MaxDraft:   2,
			MinMatch:   2,
			DisableMTP: true,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if rt.mtpCalls != 0 {
		t.Fatalf("MTP calls = %d, want 0 with DisableMTP", rt.mtpCalls)
	}
	if result.DraftTokens != 2 || result.AcceptedDraft != 1 {
		t.Fatalf("draft/accepted = %d/%d, want 2/1", result.DraftTokens, result.AcceptedDraft)
	}
}

func TestLookupDraft(t *testing.T) {
	history := []int32{1, 2, 3, 4, 1, 2, 3}
	draft := lookupDraft(history, 4, 2)
	if want := []int32{4, 1, 2, 3}; !reflect.DeepEqual(draft, want) {
		t.Fatalf("draft %v, want %v", draft, want)
	}
	if got := lookupDraft([]int32{1, 2, 3}, 4, 2); got != nil {
		t.Fatalf("draft without an earlier match = %v", got)
	}
	if got := lookupDraft([]int32{5, 5, 5, 5}, 3, 2); !reflect.DeepEqual(got, []int32{5}) {
		t.Fatalf("overlapping draft = %v", got)
	}
}

func tinySpecEngine(t *testing.T) *Engine {
	t.Helper()
	path := filepath.Join(t.TempDir(), "spec-qwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	model, err := qwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	runner, err := New(model, tok, 64, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = runner.Close() })
	return runner
}

func TestSpeculativeMatchesGreedy(t *testing.T) {
	runner := tinySpecEngine(t)
	prompt, err := runner.Tokenizer.Encode("aaaaaaaaaaaaaaaa")
	if err != nil {
		t.Fatal(err)
	}
	baseline, err := runner.Generate(context.Background(), prompt, GenerateOptions{
		MaxTokens: 16,
		IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	speculative, err := runner.Generate(context.Background(), prompt, GenerateOptions{
		MaxTokens: 16,
		IgnoreEOS: true,
		Speculative: &SpeculativeOptions{
			MaxDraft: 4,
			MinMatch: 2,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(speculative.Tokens, baseline.Tokens) {
		t.Fatalf("speculative tokens %v, want %v", speculative.Tokens, baseline.Tokens)
	}
	if speculative.OutputTokens != baseline.OutputTokens {
		t.Fatalf("output tokens %d, want %d", speculative.OutputTokens, baseline.OutputTokens)
	}
	if speculative.DraftTokens == 0 || speculative.AcceptedDraft == 0 {
		t.Fatalf("speculative verification did not accept draft tokens: draft=%d accepted=%d",
			speculative.DraftTokens, speculative.AcceptedDraft)
	}
	t.Logf("draft=%d accepted=%d", speculative.DraftTokens, speculative.AcceptedDraft)
}

func TestSpeculativeRequiresGreedy(t *testing.T) {
	runner := tinySpecEngine(t)
	prompt, err := runner.Tokenizer.Encode("Hello")
	if err != nil {
		t.Fatal(err)
	}
	sampler, err := NewSampler(SamplerConfig{Temperature: 0.8, TopK: 40, TopP: 0.9}, runner.Runtime.VocabSize())
	if err != nil {
		t.Fatal(err)
	}
	runner.Sampler = sampler
	_, err = runner.Generate(context.Background(), prompt, GenerateOptions{
		MaxTokens:   4,
		Speculative: &SpeculativeOptions{MaxDraft: 4, MinMatch: 2},
	})
	if err == nil {
		t.Fatal("speculative decoding accepted a non-greedy sampler")
	}
}
