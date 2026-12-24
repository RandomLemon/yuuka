package cpu

import (
	"context"
	"errors"
	"fmt"
	"github.com/yuuka-ai/yuuka/serving"
	"path/filepath"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

const (
	qwen4ServingBlocks = 48
	qwen4ServingPage   = 16
	qwen4ServingChunk  = 5
)

func qwen4ServingFixture(t *testing.T) (*gguf.Reader, *qwen4exp.Model, *tokenizer.Tokenizer) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "qwen4exp.gguf")
	qwen4ServeOK(t, fixture.WriteTinyQwen4Exp4Layer(path))
	reader, err := gguf.Open(path)
	qwen4ServeOK(t, err)
	t.Cleanup(func() { qwen4ServeOK(t, reader.Close()) })
	model, err := qwen4exp.Load(reader)
	qwen4ServeOK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4ServeOK(t, err)
	// Exercise sparse selection within the small serving pool.
	model.Config.IndexerTopK = qwen4ServingPage
	return reader, model, tok
}

func qwen4ServeOK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

type qwen4ServingBackend func(t *testing.T) (serving.Backend, func() int)

func TestQwen4CPUServing(t *testing.T) {
	_, model, tok := qwen4ServingFixture(t)
	testQwen4Serving(t, tok, func(t *testing.T) (serving.Backend, func() int) {
		b, err := NewQwen4ExpBackend(model, "qwen4-cpu-fixture", qwen4ServingBlocks, qwen4ServingPage)
		qwen4ServeOK(t, err)
		return b, nil
	})
}

func TestQwen4CPUServingValidatesPrefixState(t *testing.T) {
	_, model, _ := qwen4ServingFixture(t)
	if _, err := NewQwen4ExpBackend(model, "qwen4", qwen4ServingBlocks, 15); err == nil {
		t.Fatal("unaligned QSA pages were accepted")
	}
	b, err := NewQwen4ExpBackendWithFormat(model, "qwen4-f32", qwen4ServingBlocks, qwen4ServingPage, memory.KVF32)
	qwen4ServeOK(t, err)
	if b.KVFormat() != memory.KVF32 {
		t.Fatalf("backend KV format = %s, want F32", b.KVFormat())
	}
	table := memory.NewTable(b.Allocator())
	defer table.Release()
	qwen4ServeOK(t, table.Cover(32))
	if _, err := b.NewSession(table, 32, 21, nil); err == nil {
		t.Fatal("nonzero prefix position was accepted without a snapshot")
	}
	seq, err := b.NewSession(table, 32, 0, nil)
	qwen4ServeOK(t, err)
	defer func() { qwen4ServeOK(t, seq.Close()) }()
	_, err = seq.Prefill(qwen4ServingPrompt(21, 1), false)
	qwen4ServeOK(t, err)
	state, err := seq.Snapshot()
	qwen4ServeOK(t, err)
	if _, err := b.NewSession(table, 32, 22, state); err == nil {
		t.Fatal("snapshot with a mismatched indexer tail was accepted")
	}
	valid, err := b.NewSession(table, 32, 21, state)
	qwen4ServeOK(t, err)
	qwen4ServeOK(t, valid.Close())
}

func qwen4ServingPrompt(n, seed int) []int32 {
	prompt := make([]int32, n)
	for i := range prompt {
		prompt[i] = int32((31*i + 57*seed + 7) % 256)
	}
	prompt[3] = 256
	return prompt
}

func qwen4ServingManager(t *testing.T, tok *tokenizer.Tokenizer, backend serving.Backend, active int, prefix bool) *serving.Manager {
	t.Helper()
	m, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize: 96, PrefixEnabled: prefix, PrefixEntries: 8,
		Scheduler: scheduler.Config{
			MaxActive: active, MaxQueue: 4, MaxBatch: active,
			PrefillChunk: qwen4ServingChunk, PrefillPerCycle: 1, DecodePerCycle: active,
			RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		t.Fatal(errors.Join(err, backend.Close()))
	}
	t.Cleanup(func() { qwen4ServeOK(t, m.Close()) })
	return m
}

func qwen4ServingRun(t *testing.T, m *serving.Manager, prompt []int32) *serving.Result {
	t.Helper()
	res, err := m.Generate(t.Context(), serving.Request{Prompt: prompt, MaxTokens: 5, IgnoreEOS: true})
	qwen4ServeOK(t, err)
	if len(res.Tokens) != 5 || res.FinishReason != "length" {
		t.Fatalf("unexpected generation result %+v", res)
	}
	return res
}

func qwen4ServingEqual(t *testing.T, got, want *serving.Result) {
	t.Helper()
	if !slices.Equal(got.Tokens, want.Tokens) || got.Text != want.Text {
		t.Fatalf("continuation %v %q, want %v %q", got.Tokens, got.Text, want.Tokens, want.Text)
	}
}

func qwen4ServingReleased(t *testing.T, m *serving.Manager) {
	t.Helper()
	stats := m.Metrics()
	if stats.KV.Used != 0 || stats.KV.Allocated != stats.KV.Released || stats.Scheduler.Active != 0 {
		t.Fatalf("request resources remained in use: %+v", stats)
	}
}

type qwen4CopyCounter struct {
	serving.Backend
	copies atomic.Int64
}

func (b *qwen4CopyCounter) CopyBlock(dst, src int) error {
	if err := b.Backend.CopyBlock(dst, src); err != nil {
		return err
	}
	b.copies.Add(1)
	return nil
}

func testQwen4Serving(t *testing.T, tok *tokenizer.Tokenizer, open qwen4ServingBackend) {
	t.Run("interleaved", func(t *testing.T) {
		b, _ := open(t)
		isolated := qwen4ServingManager(t, tok, b, 1, false)
		qwen4ServeOK(t, isolated.Start(t.Context()))
		prompts := [][]int32{qwen4ServingPrompt(22, 0), qwen4ServingPrompt(24, 1), qwen4ServingPrompt(26, 2)}
		want := make([]*serving.Result, len(prompts))
		for i, prompt := range prompts {
			want[i] = qwen4ServingRun(t, isolated, prompt)
		}
		b, _ = open(t)
		interleaved := qwen4ServingManager(t, tok, b, 3, false)
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		submitted := make(chan struct{}, len(prompts))
		type completed struct {
			index int
			res   *serving.Result
			err   error
		}
		results := make(chan completed, len(prompts))
		for i, prompt := range prompts {
			go func() {
				res, err := interleaved.Generate(ctx, serving.Request{
					ID: fmt.Sprintf("interleaved-%d", i), Prompt: prompt, MaxTokens: 5, IgnoreEOS: true,
					Submitted: func() { submitted <- struct{}{} },
				})
				results <- completed{i, res, err}
			}()
		}
		// Submitted now fires after admission and Build (KV allocation), so
		// start the scheduler before waiting for Submitted callbacks.
		qwen4ServeOK(t, interleaved.Start(t.Context()))
		for range prompts {
			select {
			case <-submitted:
			case <-ctx.Done():
				t.Fatal("requests did not reach Submitted after Build")
			}
		}
		for range prompts {
			c := <-results
			qwen4ServeOK(t, c.err)
			qwen4ServingEqual(t, c.res, want[c.index])
		}
		if got := interleaved.Metrics().Scheduler.MaxActiveObserved; got != 3 {
			t.Fatalf("observed %d active requests, want 3", got)
		}
		qwen4ServingReleased(t, interleaved)
	})

	t.Run("prefix-forks", func(t *testing.T) {
		b, _ := open(t)
		tracked := &qwen4CopyCounter{Backend: b}
		cached := qwen4ServingManager(t, tok, tracked, 1, true)
		qwen4ServeOK(t, cached.Start(t.Context()))
		b, _ = open(t)
		cold := qwen4ServingManager(t, tok, b, 1, false)
		qwen4ServeOK(t, cold.Start(t.Context()))

		// The trailing page contains one compressed key and one raw tail row.
		// Both forks complete a new sparse block and write into a private page.
		prefix := qwen4ServingPrompt(21, 3)
		first := qwen4ServingRun(t, cached, prefix)
		if first.PrefixCacheHit {
			t.Fatal("initial prefix request hit an empty cache")
		}
		for _, prompt := range [][]int32{
			prefix,
			append(slices.Clone(prefix), 30, 31, 32, 33, 34),
			append(slices.Clone(prefix), 40, 41, 42, 43, 44),
		} {
			before := tracked.copies.Load()
			got := qwen4ServingRun(t, cached, prompt)
			if !got.PrefixCacheHit || got.PrefixTokens != len(prefix) || tracked.copies.Load() == before {
				t.Fatalf("prefix reuse did not restore and copy the partial page: %+v", got)
			}
			qwen4ServingEqual(t, got, qwen4ServingRun(t, cold, prompt))
		}
		if hits := cached.Metrics().Prefix.Hits; hits < 3 {
			t.Fatalf("prefix cache recorded %d hits, want at least 3", hits)
		}
		qwen4ServeOK(t, cached.Close())
		stats := cached.Metrics()
		// Prefix retains add releases without allocating another physical block.
		if stats.KV.Used != 0 || stats.KV.Shared != 0 || stats.Scheduler.Active != 0 || stats.Prefix.Entries != 0 {
			t.Fatalf("prefix cache or page references remained after close: %+v", stats)
		}
	})

	t.Run("cancel-and-repeat", func(t *testing.T) {
		b, allocations := open(t)
		m := qwen4ServingManager(t, tok, b, 3, false)
		qwen4ServeOK(t, m.Start(t.Context()))
		prompt := qwen4ServingPrompt(23, 4)
		var baseline int
		if allocations != nil {
			baseline = allocations()
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		_, err := m.Generate(ctx, serving.Request{
			Prompt: prompt, MaxTokens: 30, IgnoreEOS: true,
			Sink: func(int32, string) error { cancel(); return nil },
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("request cancellation returned %v", err)
		}
		qwen4ServingReleased(t, m)
		for range 12 {
			qwen4ServingRun(t, m, prompt)
			qwen4ServingReleased(t, m)
			if allocations != nil && allocations() != baseline {
				t.Fatalf("model allocations grew from %d to %d", baseline, allocations())
			}
		}
		qwen4ServeOK(t, m.Close())
		select {
		case <-m.Done():
		default:
			t.Fatal("scheduler goroutine remained alive after close")
		}
	})
}
