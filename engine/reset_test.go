package engine

import (
	"context"
	"errors"
	"testing"
)

type resetErrorRuntime struct {
	resetErr     error
	forwardCalls int
	stepCalls    int
	closed       bool
}

func (r *resetErrorRuntime) Reset() error {
	if r.closed {
		return errors.New("closed")
	}
	return r.resetErr
}
func (r *resetErrorRuntime) Forward([]int32) ([]float32, error) {
	r.forwardCalls++
	return make([]float32, 32), nil
}
func (r *resetErrorRuntime) Step(int32) ([]float32, error) {
	r.stepCalls++
	return make([]float32, 32), nil
}
func (r *resetErrorRuntime) Capacity() int  { return 64 }
func (r *resetErrorRuntime) VocabSize() int { return 32 }
func (r *resetErrorRuntime) Close() error   { r.closed = true; return nil }
func (r *resetErrorRuntime) PrefillLogits(tokens []int32) ([][]float32, error) {
	out := make([][]float32, len(tokens))
	for i := range out {
		out[i] = make([]float32, 32)
	}
	return out, nil
}
func (r *resetErrorRuntime) SnapshotState() ([]byte, int, error) { return nil, 0, nil }
func (r *resetErrorRuntime) RestoreState([]byte, int) error      { return nil }

func TestGeneratePropagatesResetError(t *testing.T) {
	sentinel := errors.New("device reset failed")
	sampler, err := NewSampler(SamplerConfig{Temperature: 0}, 32)
	if err != nil {
		t.Fatal(err)
	}
	for _, spec := range []bool{false, true} {
		rt := &resetErrorRuntime{resetErr: sentinel}
		e := &Engine{Runtime: rt, Sampler: sampler}
		opts := GenerateOptions{MaxTokens: 2}
		if spec {
			opts.Speculative = &SpeculativeOptions{MaxDraft: 2, DisableMTP: true}
		}
		_, err := e.Generate(context.Background(), []int32{1, 2}, opts)
		if !errors.Is(err, sentinel) {
			t.Fatalf("spec=%v Generate error = %v, want wrapped sentinel", spec, err)
		}
		if rt.forwardCalls != 0 || rt.stepCalls != 0 {
			t.Fatalf("spec=%v generation continued after failed Reset: forward=%d step=%d",
				spec, rt.forwardCalls, rt.stepCalls)
		}
	}
}
