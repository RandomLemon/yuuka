package engine

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

type defaultStopsRuntime struct {
	*eosRuntime
	stops []int32
}

func (r *defaultStopsRuntime) DefaultStopTokens() []int32 { return r.stops }

func TestEngineMergesRuntimeDefaultStopTokens(t *testing.T) {
	path := filepath.Join(t.TempDir(), "spm.gguf")
	if err := fixture.WriteTinySPMVocab(path); err != nil {
		t.Fatal(err)
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	tok, err := tokenizer.NewFromGGUF(r)
	if err != nil {
		t.Fatal(err)
	}
	eot := tok.EOSToken() + 3
	rt := &defaultStopsRuntime{eosRuntime: &eosRuntime{vocab: tok.VocabSize(), eos: eot}, stops: []int32{eot}}
	runner, err := NewWithRuntime(rt, tok, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer runner.Close()

	res, err := runner.Generate(context.Background(), []int32{263}, GenerateOptions{MaxTokens: 4})
	if err != nil {
		t.Fatal(err)
	}
	if res.FinishReason != "stop" || len(res.Tokens) != 0 {
		t.Fatalf("runtime default stop not applied: reason=%q tokens=%v", res.FinishReason, res.Tokens)
	}

	resIgnore, err := runner.Generate(context.Background(), []int32{263}, GenerateOptions{MaxTokens: 3, IgnoreEOS: true})
	if err != nil {
		t.Fatal(err)
	}
	if resIgnore.FinishReason != "length" || len(resIgnore.Tokens) != 3 {
		t.Fatalf("IgnoreEOS should continue past default stop tokens: %+v", resIgnore)
	}
}
