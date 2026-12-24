package engine_test

import (
	"github.com/yuuka-ai/yuuka/engine"
)

import (
	"context"
	"errors"
	"testing"
)

func TestGenerateCancellationReturnsContextError(t *testing.T) {
	base := tinySpecEngine(t)
	defer base.Close()
	prompt := []int32{1, 2, 3}

	t.Run("before prefill plain", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = runner.Generate(ctx, prompt, engine.GenerateOptions{MaxTokens: 4, IgnoreEOS: true})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
	})

	t.Run("during decode plain", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		result, err := runner.Generate(ctx, prompt, engine.GenerateOptions{
			MaxTokens: 8, IgnoreEOS: true,
			OnToken: func(int32, string) error {
				cancel()
				return nil
			},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if result == nil || result.FinishReason != "cancelled" {
			t.Fatalf("result = %+v, want FinishReason cancelled with partial stats", result)
		}
	})

	t.Run("during decode speculative lookup", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		result, err := runner.Generate(ctx, []int32{1, 2, 3, 1, 2}, engine.GenerateOptions{
			MaxTokens: 10, IgnoreEOS: true,
			Speculative: &engine.SpeculativeOptions{MaxDraft: 3, MinMatch: 1},
			OnToken: func(int32, string) error {
				cancel()
				return nil
			},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("speculative err = %v, want context.Canceled", err)
		}
		if result == nil || result.FinishReason != "cancelled" {
			t.Fatalf("speculative result = %+v, want cancelled finish with partial stats", result)
		}
	})

	t.Run("during speculative emit callback error with cancelled ctx", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		ctx, cancel := context.WithCancel(context.Background())
		result, err := runner.Generate(ctx, prompt, engine.GenerateOptions{
			MaxTokens: 10, IgnoreEOS: true,
			OnToken: func(int32, string) error {
				cancel()
				return ctx.Err()
			},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("OnToken ctx error = %v, want context.Canceled (got result=%+v)", err, result)
		}
	})

	t.Run("during MTP runtime", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		rt := &scriptedMTPRuntime{hasMTP: true, tokens: []int32{3, 4, 5, 6}, after: cancel}
		runner, err := engine.NewWithRuntime(rt, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		result, err := runner.Generate(ctx, prompt, engine.GenerateOptions{
			MaxTokens: 5, IgnoreEOS: true,
			Speculative: &engine.SpeculativeOptions{MaxDraft: 4},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("MTP err = %v, want context.Canceled", err)
		}
		if result == nil || result.FinishReason != "cancelled" || len(result.Tokens) == 0 {
			t.Fatalf("MTP result = %+v, want cancelled with emitted prefix", result)
		}
	})
}
