package engine

import (
	"fmt"
	"testing"
)

func TestArgmax(t *testing.T) {
	if got := Argmax([]float32{0.5, 2.0, 1.0}); got != 1 {
		t.Fatalf("argmax = %d, want 1", got)
	}
	// Ties select the earliest index, which keeps decode deterministic.
	if got := Argmax([]float32{1.0, 3.0, 3.0}); got != 1 {
		t.Fatalf("tied argmax = %d, want 1", got)
	}
	if got := Argmax(nil); got != 0 {
		t.Fatalf("empty argmax = %d, want 0", got)
	}
}

func TestGreedySampler(t *testing.T) {
	s, err := NewSampler(SamplerConfig{}, 3)
	if err != nil {
		t.Fatal(err)
	}
	id, err := s.Sample([]float32{0.5, 2.0, 1.0})
	if err != nil {
		t.Fatal(err)
	}
	if id != 1 {
		t.Fatalf("greedy sample = %d, want 1", id)
	}
}

func TestTopKSampler(t *testing.T) {
	s, err := NewSampler(SamplerConfig{Temperature: 1, TopK: 1}, 3)
	if err != nil {
		t.Fatal(err)
	}
	for range 20 {
		id, err := s.Sample([]float32{0.5, 2.0, 1.0})
		if err != nil {
			t.Fatal(err)
		}
		if id != 1 {
			t.Fatalf("top-k=1 sample = %d, want 1", id)
		}
	}
}

func TestSamplerDeterministic(t *testing.T) {
	first, err := NewSampler(SamplerConfig{Temperature: 1.5, TopK: 4, TopP: 0.9, Seed: 42}, 5)
	if err != nil {
		t.Fatal(err)
	}
	second, err := NewSampler(SamplerConfig{Temperature: 1.5, TopK: 4, TopP: 0.9, Seed: 42}, 5)
	if err != nil {
		t.Fatal(err)
	}
	logits := []float32{0.1, 0.2, 3.0, 2.5, 0.3}
	for i := range 10 {
		a, err := first.Sample(logits)
		if err != nil {
			t.Fatal(err)
		}
		b, err := second.Sample(logits)
		if err != nil {
			t.Fatal(err)
		}
		if a != b {
			t.Fatalf("draw %d differs: %d vs %d", i, a, b)
		}
	}
}

func TestSamplerRejectsBadConfig(t *testing.T) {
	cases := []SamplerConfig{
		{Temperature: -1},
		{TopK: -1},
		{TopP: 1.5},
	}
	for _, cfg := range cases {
		if _, err := NewSampler(cfg, 10); err == nil {
			t.Fatalf("config %+v was accepted", cfg)
		}
	}
}

func ExampleSampler() {
	s, _ := NewSampler(SamplerConfig{Seed: 1}, 1)
	id, _ := s.Sample([]float32{1})
	fmt.Println(id)
	// Output: 0
}
