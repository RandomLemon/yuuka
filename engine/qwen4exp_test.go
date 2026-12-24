package engine_test

import (
	"github.com/yuuka-ai/yuuka/engine"
	enginecpu "github.com/yuuka-ai/yuuka/engine/cpu"
)

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func TestQwen4SpeculationMatchesGreedy(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-qwen4exp.gguf")
	if err := fixture.WriteTinyQwen4Exp4Layer(path); err != nil {
		t.Fatal(err)
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	m, err := qwen4exp.Load(r)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(r)
	if err != nil {
		t.Fatal(err)
	}
	e, err := enginecpu.NewQwen4ExpEngine(m, tok, 32, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := e.Close(); err != nil {
			t.Error(err)
		}
	})
	prompt := []int32{3, 13, 7, 3, 13}
	opts := engine.GenerateOptions{MaxTokens: 4, IgnoreEOS: true}
	want, err := e.Generate(t.Context(), prompt, opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.Speculative = &engine.SpeculativeOptions{MaxDraft: 1, MinMatch: 2}
	got, err := e.Generate(t.Context(), prompt, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Tokens, want.Tokens) || got.DraftTokens == 0 {
		t.Fatalf("speculative tokens %v (draft %d / accepted %d), greedy %v",
			got.Tokens, got.DraftTokens, got.AcceptedDraft, want.Tokens)
	}
}
