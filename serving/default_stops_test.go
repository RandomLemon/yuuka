package serving

import (
	"context"
	"testing"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
	"path/filepath"
)

type defaultStopsBackend struct {
	BaseBackend
	eot   int32
	vocab int
}

func (b *defaultStopsBackend) DefaultStopTokens() []int32   { return []int32{b.eot} }
func (b *defaultStopsBackend) CopyBlock(dst, src int) error { return nil }
func (b *defaultStopsBackend) Close() error                 { return nil }
func (b *defaultStopsBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	return &defaultStopsSeq{eot: b.eot, vocab: b.vocab}, nil
}

type defaultStopsSeq struct {
	eot   int32
	vocab int
}

func (s *defaultStopsSeq) logits() []float32 {
	out := make([]float32, s.vocab)
	out[s.eot] = 1
	return out
}
func (s *defaultStopsSeq) Prefill([]int32, bool) ([]float32, error) { return s.logits(), nil }
func (s *defaultStopsSeq) Decode(int32) ([]float32, error)          { return s.logits(), nil }
func (s *defaultStopsSeq) Snapshot() ([]byte, error)                { return nil, nil }
func (s *defaultStopsSeq) Close() error                             { return nil }

func TestServingMergesBackendDefaultStopTokens(t *testing.T) {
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
	vocab := tok.VocabSize()
	eot := int32(vocab - 5)
	alloc, err := memory.NewAllocator(8, 8)
	if err != nil {
		t.Fatal(err)
	}
	b := &defaultStopsBackend{BaseBackend: NewBaseBackend("ds-test", vocab, 8, alloc), eot: eot, vocab: vocab}
	m, err := NewManager(b, tok, Options{ContextSize: 16})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	sampler, err := engine.NewSampler(engine.SamplerConfig{}, vocab)
	if err != nil {
		t.Fatal(err)
	}
	res, err := m.Generate(context.Background(), Request{Prompt: []int32{263}, MaxTokens: 4, Sampler: sampler})
	if err != nil {
		t.Fatal(err)
	}
	if res.FinishReason != "stop" || len(res.Tokens) != 0 {
		t.Fatalf("serving did not apply backend default stop tokens: reason=%q tokens=%v", res.FinishReason, res.Tokens)
	}
	resIgnore, err := m.Generate(context.Background(), Request{Prompt: []int32{263}, MaxTokens: 3, IgnoreEOS: true, Sampler: sampler})
	if err != nil {
		t.Fatal(err)
	}
	if resIgnore.FinishReason != "length" || len(resIgnore.Tokens) != 3 {
		t.Fatalf("IgnoreEOS should bypass default stop tokens: %+v", resIgnore)
	}
}
