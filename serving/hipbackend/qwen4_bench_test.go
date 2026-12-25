//go:build hip && linux

package hipbackend

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"github.com/yuuka-ai/yuuka/serving"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	gpuqwen4 "github.com/yuuka-ai/yuuka/engine/gpu/qwen4exp"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func BenchmarkRealQwen4GPUPrefixTTFT(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	var shards []string
	if shard := os.Getenv("YUUKA_TEST_QWEN4_SHARD"); shard != "" {
		shards = append(shards, shard)
	}
	reader, err := gguf.OpenWithShards(path, shards)
	require(err)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)
	tok, err := tokenizer.NewFromGGUF(reader)
	require(err)
	const chunk, shared, suffix, output = 512, 512, 64, 16
	tokens, err := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", shared+suffix))
	require(err)
	prompt := tokens[:shared+suffix]
	backend, err := NewQwen4ExpGPUBackend(model, "qwen4-prefix-ttft", 128, 16, chunk, true)
	require(err)
	m, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize: 640, PrefixEnabled: true, PrefixEntries: 8, PrefixCapacityBlocks: 64,
		Scheduler: scheduler.Config{
			MaxActive: 3, MaxQueue: 4, MaxBatch: 3, PrefillChunk: chunk, PrefillPerCycle: 1,
			DecodePerCycle: 3, RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		b.Fatal(errors.Join(err, backend.Close()))
	}
	defer func() { require(m.Close()) }()
	require(m.Start(b.Context()))
	type observation struct {
		queue, ttft, prefill, decode time.Duration
		peakPages, retainedPages     int
	}
	run := func(ctx context.Context, ids []int32, count int, cached bool) observation {
		b.Helper()
		peak := 0
		result, err := m.Generate(ctx, serving.Request{
			Prompt: ids, MaxTokens: count, IgnoreEOS: true,
			Sink: func(_ int32, _ string) error {
				peak = max(peak, m.Metrics().KV.Used)
				return nil
			},
		})
		require(err)
		if result.PrefixCacheHit != cached || (cached && result.PrefixTokens != shared) || result.OutputTokens != count {
			b.Fatalf("unexpected cache state or output length: %+v", result)
		}
		return observation{
			queue: result.QueueWait, ttft: result.TimeToFirst, prefill: result.PrefillTime, decode: result.DecodeTime,
			peakPages: peak, retainedPages: m.Metrics().KV.Used,
		}
	}
	b.StartTimer()
	for range b.N {
		var cold, cached [3]observation
		for i := -1; i < len(cold); i++ {
			// Both timed requests run with the same model and pool.
			m.PurgePrefixCache()
			a := run(b.Context(), prompt, output, false)
			m.PurgePrefixCache()
			run(b.Context(), prompt[:shared], 1, false)
			c := run(b.Context(), prompt, output, true)
			if i >= 0 {
				cold[i], cached[i] = a, c
			}
		}
		for _, trial := range []struct {
			name string
			rows []observation
		}{{"cold", cold[:]}, {"cached", cached[:]}} {
			slices.SortFunc(trial.rows, func(a, c observation) int { return cmp.Compare(a.ttft, c.ttft) })
			p50 := trial.rows[1]
			b.Logf("%s p50_ttft=%s queue=%s prefill=%s decode=%s peak_pages=%d retained_pages=%d samples=%v",
				trial.name, p50.ttft, p50.queue, p50.prefill, p50.decode, p50.peakPages, p50.retainedPages, trial.rows)
		}
		b.Logf("model_device_bytes=%d prefix_entries=%d prefix_hits=%d",
			backend.model.MemoryUsage().TotalDeviceBytes, m.Metrics().Prefix.Entries, m.Metrics().Prefix.Hits)
	}
}

// BenchmarkRealQwen4GPUServingConcurrency measures the continuous serving
// path on the real qwen4exp checkpoint with the production fast prefill route.
// It opens the optional PLE shard from YUUKA_TEST_QWEN4_SHARD and reports the
// wall time, aggregate output tok/s, and median TTFT and request latency for a
// mixed concurrency batch. Environment overrides: YUUKA_QWEN4_SERVING_PROMPT,
// YUUKA_QWEN4_SERVING_DECODE, YUUKA_QWEN4_SERVING_CONCURRENCY,
// YUUKA_QWEN4_SERVING_REQUESTS, YUUKA_QWEN4_SERVING_GRAPH=1,
// YUUKA_QWEN4_SERVING_EXACT=1, YUUKA_QWEN4_SERVING_MTP=<max drafts>,
// YUUKA_QWEN4_SERVING_PREFIX=1 (warmup populates the prefix cache before the
// measured batch, so exact-prompt requests exercise plain or MTP prefix reuse).
func BenchmarkRealQwen4GPUServingConcurrency(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	envInt := func(name string, fallback int) int {
		b.Helper()
		raw := os.Getenv(name)
		if raw == "" {
			return fallback
		}
		n, err := strconv.Atoi(raw)
		if err != nil || n <= 0 {
			b.Fatalf("%s=%q must be a positive integer", name, raw)
		}
		return n
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	var shards []string
	if shard := os.Getenv("YUUKA_TEST_QWEN4_SHARD"); shard != "" {
		shards = append(shards, shard)
	}
	reader, err := gguf.OpenWithShards(path, shards)
	require(err)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)
	tok, err := tokenizer.NewFromGGUF(reader)
	require(err)
	const contextSize, blockSize, chunk = 512, 16, 128
	promptTokens := envInt("YUUKA_QWEN4_SERVING_PROMPT", 128)
	decodeTokens := envInt("YUUKA_QWEN4_SERVING_DECODE", 64)
	concurrency := envInt("YUUKA_QWEN4_SERVING_CONCURRENCY", 4)
	requests := envInt("YUUKA_QWEN4_SERVING_REQUESTS", 8)
	if promptTokens > contextSize-decodeTokens {
		b.Fatal("prompt plus decode tokens exceed the serving context")
	}
	text := strings.Repeat("The quick brown fox jumps over the lazy dog. ", promptTokens/8+2)
	tokens, err := tok.Encode(text)
	require(err)
	if len(tokens) < promptTokens {
		b.Fatalf("corpus produced %d tokens, need %d", len(tokens), promptTokens)
	}
	prompt := tokens[:promptTokens]
	blocks := ((contextSize + blockSize - 1) / blockSize) * concurrency
	graph := os.Getenv("YUUKA_QWEN4_SERVING_GRAPH") == "1"
	exact := os.Getenv("YUUKA_QWEN4_SERVING_EXACT") == "1"
	prefix := os.Getenv("YUUKA_QWEN4_SERVING_PREFIX") == "1"
	mtpDraft := envInt("YUUKA_QWEN4_SERVING_MTP", 0)
	if mtpDraft < 0 || mtpDraft > 16 {
		b.Fatal("YUUKA_QWEN4_SERVING_MTP must be between 0 and 16")
	}
	backend, err := NewQwen4ExpGPUBackendWithOptions(model, "qwen4-serving-concurrency", core.Options{
		Blocks: blocks, BlockSize: blockSize, PrefillChunk: chunk,
		EnableGraph: graph, GraphMinSteps: 1,
		KVType: tensor.F16, KVTypeSet: true,
	}, gpuqwen4.Qwen4ExpOptions{PrefillFastNumerics: !exact})
	require(err)
	var mtpBudget uint64
	if mtpDraft > 0 {
		if !backend.MTPAvailable() || backend.MTPSessionBytes() == 0 {
			b.Fatal("YUUKA_QWEN4_SERVING_MTP requires a qwen4exp model with an MTP draft block")
		}
		mtpBudget = backend.MTPSessionBytes() * uint64(concurrency+1)
	}
	manager, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize: contextSize, PrefixEnabled: prefix, PrefixEntries: 8,
		MTPCheckpointBudgetBytes: mtpBudget,
		Scheduler: scheduler.Config{
			MaxActive: concurrency, MaxQueue: concurrency * 2, MaxBatch: concurrency,
			PrefillChunk: chunk, PrefillPerCycle: 1, DecodePerCycle: concurrency,
			RequestTimeout: time.Minute, QueueTimeout: time.Second,
		},
	})
	if err != nil {
		b.Fatal(errors.Join(err, backend.Close()))
	}
	defer func() { require(manager.Close()) }()
	require(manager.Start(b.Context()))
	type result struct {
		latency, ttft time.Duration
		tokens        int
		prefixHit     bool
	}
	run := func(count int) ([]result, time.Duration) {
		results := make([]result, count)
		sem := make(chan struct{}, concurrency)
		var wg sync.WaitGroup
		wallStart := time.Now()
		for i := range count {
			wg.Add(1)
			go func(index int) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				start := time.Now()
				request := serving.Request{
					ID: fmt.Sprintf("bench-%d", index), Prompt: prompt,
					MaxTokens: decodeTokens, IgnoreEOS: true,
				}
				if mtpDraft > 0 {
					request.MTP = &serving.MTPOptions{MaxDraft: mtpDraft}
				}
				out, err := manager.Generate(context.Background(), request)
				if err != nil {
					b.Errorf("request %d: %v", index, err)
					return
				}
				results[index] = result{latency: time.Since(start), ttft: out.TimeToFirst, tokens: out.OutputTokens, prefixHit: out.PrefixCacheHit}
			}(i)
		}
		wg.Wait()
		return results, time.Since(wallStart)
	}
	run(1)
	results, wall := run(requests)
	latencies := make([]time.Duration, 0, requests)
	ttfts := make([]time.Duration, 0, requests)
	totalTokens := 0
	prefixHits := 0
	for _, r := range results {
		if r.tokens == 0 {
			b.Fatal("a measured request produced no tokens")
		}
		if r.prefixHit {
			prefixHits++
		}
		totalTokens += r.tokens
		latencies = append(latencies, r.latency)
		ttfts = append(ttfts, r.ttft)
	}
	slices.Sort(latencies)
	slices.Sort(ttfts)
	b.Logf("yuuka-serving concurrency=%d requests=%d prompt=%d decode=%d graph=%v exact=%v prefix=%v prefix_hits=%d mtp_draft=%d wall_ms=%.2f aggregate_tok_s=%.2f p50_ttft_ms=%.2f p50_latency_ms=%.2f model_device_bytes=%d",
		concurrency, requests, promptTokens, decodeTokens, graph, exact, prefix, prefixHits, mtpDraft,
		float64(wall.Microseconds())/1000, float64(totalTokens)/wall.Seconds(),
		float64(ttfts[len(ttfts)/2].Microseconds())/1000,
		float64(latencies[len(latencies)/2].Microseconds())/1000,
		backend.model.MemoryUsage().TotalDeviceBytes)
}
