package engine_test

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/yuuka-ai/yuuka/engine"
)

func TestGeneratePlainStopAndCallbackContracts(t *testing.T) {
	base := tinySpecEngine(t)
	defer base.Close()
	prompt := []int32{1, 2, 3, 1, 2}

	t.Run("stop token stops before emit", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		result, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
			MaxTokens:  5,
			IgnoreEOS:  true,
			StopTokens: []int32{4},
		})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(result.Tokens, []int32{3}) {
			t.Fatalf("tokens = %v, want [3]", result.Tokens)
		}
		if result.FinishReason != "stop" || result.OutputTokens != 1 {
			t.Fatalf("finish=%q output=%d, want stop/1", result.FinishReason, result.OutputTokens)
		}
	})

	t.Run("stop token on first token", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		result, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
			MaxTokens:  5,
			IgnoreEOS:  true,
			StopTokens: []int32{3},
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Tokens) != 0 || result.OutputTokens != 0 || result.FinishReason != "stop" {
			t.Fatalf("result = %+v, want empty stop", result)
		}
	})

	t.Run("callback ErrStop is a clean stop", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		result, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
			MaxTokens: 5,
			IgnoreEOS: true,
			OnToken: func(token int32, _ string) error {
				if token == 3 {
					return engine.ErrStop
				}
				return nil
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(result.Tokens, []int32{3}) || result.FinishReason != "stop" {
			t.Fatalf("tokens=%v finish=%q, want [3]/stop", result.Tokens, result.FinishReason)
		}
	})

	t.Run("callback error aborts", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		boom := errors.New("sink failed")
		result, err := runner.Generate(context.Background(), prompt, engine.GenerateOptions{
			MaxTokens: 5,
			IgnoreEOS: true,
			OnToken: func(int32, string) error {
				return boom
			},
		})
		if !errors.Is(err, boom) {
			t.Fatalf("err = %v, want %v", err, boom)
		}
		if result != nil {
			t.Fatalf("result = %+v, want nil on callback error", result)
		}
	})

	t.Run("cancellation wins over callback ErrStop", func(t *testing.T) {
		runner, err := engine.NewWithRuntime(&scriptedSpecRuntime{}, base.Tokenizer, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer runner.Close()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		result, err := runner.Generate(ctx, prompt, engine.GenerateOptions{
			MaxTokens: 5,
			IgnoreEOS: true,
			OnToken: func(int32, string) error {
				cancel()
				return engine.ErrStop
			},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if result == nil || result.FinishReason != "cancelled" || len(result.Tokens) != 1 {
			t.Fatalf("result = %+v, want cancelled partial with one token", result)
		}
	})
}
