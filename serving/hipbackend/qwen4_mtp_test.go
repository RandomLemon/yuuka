//go:build hip && linux

package hipbackend

import (
	"context"
	"errors"
	"github.com/yuuka-ai/yuuka/serving"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	gpuqwen4 "github.com/yuuka-ai/yuuka/engine/gpu/qwen4exp"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func qwen4MTPFixture(t *testing.T) (*gguf.Reader, *qwen4exp.Model, *tokenizer.Tokenizer) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "qwen4-mtp-serving.gguf")
	if err := fixture.WriteTinyQwen4ExpFusedMTP(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	model, err := qwen4exp.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	return reader, model, tok
}

func qwen4MTPBackend(t *testing.T, reader *gguf.Reader, model *qwen4exp.Model) *Qwen4ExpGPUBackend {
	t.Helper()
	// Only a device-open failure may skip: a backend construction failure is a
	// model open, weight upload, or allocation failure and must fail the test.
	if dev, err := hip.Open(0); err != nil {
		t.Skipf("no HIP device: %v", err)
	} else if err := dev.Close(); err != nil {
		t.Fatalf("close probe device: %v", err)
	}
	backend, err := NewQwen4ExpGPUBackendWithOptions(model, "qwen4-mtp-serving", core.Options{
		Blocks: 48, BlockSize: 16, PrefillChunk: 3,
		KVType: tensor.F32, KVTypeSet: true,
	}, gpuqwen4.Qwen4ExpOptions{})
	if err != nil {
		t.Fatalf("HIP qwen4exp backend: %v", err)
	}
	return backend
}

func qwen4MTPManager(t *testing.T, tok *tokenizer.Tokenizer, backend serving.Backend, budget uint64, prefix bool) *serving.Manager {
	t.Helper()
	m, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize: 96, PrefixEnabled: prefix, PrefixEntries: 8,
		MTPCheckpointBudgetBytes: budget,
		Scheduler: scheduler.Config{
			MaxActive: 2, MaxQueue: 4, MaxBatch: 2,
			PrefillChunk: 3, PrefillPerCycle: 1, DecodePerCycle: 2,
			RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		t.Fatal(errors.Join(err, backend.Close()))
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

// TestRealQwen4MTPGPUServingMatchesPlain is the opt-in real-checkpoint gate:
// it compares a plain serving request against an MTP request on the same
// prompt and greedy sampler.
func TestRealQwen4MTPGPUServingMatchesPlain(t *testing.T) {
	if testing.Short() {
		t.Skip("real-model serving test skipped in short mode")
	}
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	var shards []string
	if shard := os.Getenv("YUUKA_TEST_QWEN4_SHARD"); shard != "" {
		shards = append(shards, shard)
	}
	reader, err := gguf.OpenWithShards(path, shards)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = reader.Close() }()
	model, err := qwen4exp.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 20)
	ids, err := tok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) > 160 {
		ids = ids[:160]
	}
	prompt := ids[:min(len(ids), 128)]
	backend, err := NewQwen4ExpGPUBackendWithOptions(model, "qwen4-real-mtp-serving", core.Options{
		Blocks: 128, BlockSize: 16, PrefillChunk: 128,
		KVType: tensor.F16, KVTypeSet: true,
	}, gpuqwen4.Qwen4ExpOptions{PrefillFastNumerics: true})
	if err != nil {
		t.Fatal(err)
	}
	if !backend.MTPAvailable() || backend.MTPSessionBytes() == 0 {
		_ = backend.Close()
		t.Skip("checkpoint has no MTP draft block")
	}
	manager, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize: 512, PrefixEnabled: true, PrefixEntries: 4, PrefixCapacityBlocks: 128,
		MTPCheckpointBudgetBytes: backend.MTPSessionBytes() * 2,
		Scheduler: scheduler.Config{
			MaxActive: 1, MaxQueue: 4, MaxBatch: 1,
			PrefillChunk: 128, PrefillPerCycle: 1, DecodePerCycle: 1,
			RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		t.Fatal(errors.Join(err, backend.Close()))
	}
	t.Cleanup(func() { _ = manager.Close() })
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	plain, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 8, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	mtp, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 8, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 4},
	})
	if err != nil {
		t.Fatal(err)
	}
	if mtp.PrefixCacheHit || !slices.Equal(mtp.Tokens, plain.Tokens) {
		t.Fatalf("first real MTP serving result %+v, want miss and tokens %v", mtp, plain.Tokens)
	}
	reused, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 8, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 4},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reused.PrefixCacheHit || reused.PrefixTokens != len(prompt) || !slices.Equal(reused.Tokens, plain.Tokens) {
		t.Fatalf("reused real MTP serving result %+v, want prefix %d and tokens %v",
			reused, len(prompt), plain.Tokens)
	}
	t.Logf("real MTP serving plain=%d/%d tokens match, plain_decode=%v mtp_decode=%v plain_prefill=%v mtp_prefill=%v reused_prefill=%v prefix_tokens=%d",
		len(mtp.Tokens), len(plain.Tokens), plain.DecodeTime, mtp.DecodeTime,
		plain.PrefillTime, mtp.PrefillTime, reused.PrefillTime, reused.PrefixTokens)
	if len(ids) > len(prompt) {
		longPrompt := ids
		mtpLong, err := manager.Generate(t.Context(), serving.Request{
			Prompt: longPrompt, MaxTokens: 8, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
			MTP: &serving.MTPOptions{MaxDraft: 4},
		})
		if err != nil {
			t.Fatal(err)
		}
		if !mtpLong.PrefixCacheHit || mtpLong.PrefixTokens != len(prompt) {
			t.Fatalf("real MTP suffix result %+v, want prefix %d", mtpLong, len(prompt))
		}
		manager.PurgePrefixCache()
		plainLong, err := manager.Generate(t.Context(), serving.Request{
			Prompt: longPrompt, MaxTokens: 8, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(mtpLong.Tokens, plainLong.Tokens) {
			t.Fatalf("real MTP suffix tokens %v, want fresh plain %v", mtpLong.Tokens, plainLong.Tokens)
		}
		t.Logf("real MTP suffix prompt=%d prefix=%d tokens=%d prefill=%v match",
			len(longPrompt), mtpLong.PrefixTokens, len(mtpLong.Tokens), mtpLong.PrefillTime)
	}
	if err := manager.Close(); err != nil {
		t.Fatal(err)
	}
	stats := manager.Metrics()
	if stats.KV.Used != 0 || stats.KV.Shared != 0 || stats.Scheduler.Active != 0 || stats.Prefix.Entries != 0 {
		t.Fatalf("real MTP serving cleanup left resources: %+v", stats)
	}
}

func TestQwen4MTPGPUServingMatchesPlain(t *testing.T) {
	if _, err := hip.Open(0); err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	reader, model, tok := qwen4MTPFixture(t)
	backend := qwen4MTPBackend(t, reader, model)
	if !backend.MTPAvailable() {
		t.Fatal("fixture backend reports no MTP draft block")
	}
	if backend.MTPSessionBytes() == 0 {
		t.Fatal("MTP session byte budget is zero")
	}
	manager := qwen4MTPManager(t, tok, backend, 1<<30, false)
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	prompt := []int32{5, 9, 3, 7, 11, 13, 17}
	plain, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(plain.Tokens) != 6 || plain.FinishReason != "length" {
		t.Fatalf("plain tokens=%v finish=%q", plain.Tokens, plain.FinishReason)
	}
	for _, tc := range []struct {
		name string
		mtp  *serving.MTPOptions
	}{
		{"mtp-depth-1", &serving.MTPOptions{MaxDraft: 1}},
		{"mtp-depth-3", &serving.MTPOptions{MaxDraft: 3}},
		{"mtp-default", &serving.MTPOptions{}},
	} {
		result, err := manager.Generate(t.Context(), serving.Request{
			ID: tc.name, Prompt: prompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()),
			IgnoreEOS: true, MTP: tc.mtp,
		})
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if len(result.Tokens) != 6 || result.FinishReason != "length" {
			t.Fatalf("%s: tokens=%v finish=%q", tc.name, result.Tokens, result.FinishReason)
		}
		if !slices.Equal(result.Tokens, plain.Tokens) {
			t.Fatalf("%s tokens %v, want plain %v", tc.name, result.Tokens, plain.Tokens)
		}
	}
	qwen4ServingReleased(t, manager)
}

func TestQwen4MTPGPUServingPrefixAndBudget(t *testing.T) {
	if _, err := hip.Open(0); err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	reader, model, tok := qwen4MTPFixture(t)
	backend := qwen4MTPBackend(t, reader, model)
	budget := backend.MTPSessionBytes()
	if budget == 0 {
		t.Fatal("MTP session byte budget is zero")
	}
	manager := qwen4MTPManager(t, tok, backend, budget, true)
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	prompt := []int32{5, 9, 3, 7, 11, 13, 17}
	plain, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	// The plain prompt cached a snapshot without draft state, so the first MTP
	// request misses and prefills fresh; its MTP snapshot is then usable by
	// later plain requests (and later MTP requests, see the reuse test).
	mtp, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	if mtp.PrefixCacheHit || !slices.Equal(mtp.Tokens, plain.Tokens) {
		t.Fatalf("MTP result %+v, plain %+v", mtp, plain)
	}
	cached, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !cached.PrefixCacheHit || !slices.Equal(cached.Tokens, plain.Tokens) {
		t.Fatalf("cached plain result %+v, want prefix hit and %v", cached, plain.Tokens)
	}

	// One session fits exactly; a smaller budget rejects before allocation and
	// sequential requests reuse the reservation after completion.
	small := qwen4MTPBackend(t, reader, model)
	reject := qwen4MTPManager(t, tok, small, budget-1, false)
	if err := reject.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	_, err = reject.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 2},
	})
	if !errors.Is(err, serving.ErrMTPCapacity) {
		t.Fatalf("small MTP budget error = %v, want ErrMTPCapacity", err)
	}
	qwen4ServingReleased(t, reject)
	_ = reject.Close()

	// Zero budget is rejected explicitly instead of allocating on demand.
	zero := qwen4MTPBackend(t, reader, model)
	unbudgeted := qwen4MTPManager(t, tok, zero, 0, false)
	if err := unbudgeted.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := unbudgeted.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 2},
	}); err == nil {
		t.Fatal("MTP request without a checkpoint budget was accepted")
	}
	qwen4ServingReleased(t, unbudgeted)
	_ = unbudgeted.Close()
}

// TestQwen4MTPGPUServingPrefixReuse covers the MTP prefix-cache contract on
// the HIP fixture: a plain snapshot misses for MTP and prefills fresh, the MTP
// prompt snapshot then serves exact and suffix hits with matching greedy
// tokens, a block-aligned hit copies the last full block before writing draft
// KV, and plain requests can restore the MTP envelope while ignoring the draft
// sidecar.
func TestQwen4MTPGPUServingPrefixReuse(t *testing.T) {
	if _, err := hip.Open(0); err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	reader, model, tok := qwen4MTPFixture(t)
	backend := qwen4MTPBackend(t, reader, model)
	manager := qwen4MTPManager(t, tok, backend, 1<<30, true)
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	prompt := []int32{5, 9, 3, 7, 11, 13, 17}
	plain, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	mtp, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	if mtp.PrefixCacheHit || !slices.Equal(mtp.Tokens, plain.Tokens) {
		t.Fatalf("first MTP request = %+v, want miss and tokens %v", mtp, plain.Tokens)
	}
	reused, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reused.PrefixCacheHit || reused.PrefixTokens != len(prompt) || reused.OutputTokens != 6 {
		t.Fatalf("reused MTP request = %+v, want full prefix hit", reused)
	}
	if !slices.Equal(reused.Tokens, plain.Tokens) {
		t.Fatalf("reused MTP tokens %v, want plain %v", reused.Tokens, plain.Tokens)
	}

	// A fresh plain manager supplies the expected continuation for a longer
	// prompt sharing the cached base prefix.
	longPrompt := append(append([]int32{}, prompt...), 19, 21, 23, 25)
	fresh := qwen4MTPManager(t, tok, qwen4MTPBackend(t, reader, model), 1<<30, false)
	if err := fresh.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	plainLong, err := fresh.Generate(t.Context(), serving.Request{
		Prompt: longPrompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	mtpLong, err := manager.Generate(t.Context(), serving.Request{
		Prompt: longPrompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !mtpLong.PrefixCacheHit || mtpLong.PrefixTokens != len(prompt) {
		t.Fatalf("MTP suffix request = %+v, want prefix %d", mtpLong, len(prompt))
	}
	if !slices.Equal(mtpLong.Tokens, plainLong.Tokens) {
		t.Fatalf("MTP suffix tokens %v, want fresh plain %v", mtpLong.Tokens, plainLong.Tokens)
	}
	// The MTP suffix request cached its full prompt envelope; a plain request
	// restores the embedded YQ4S state and ignores the draft sidecar.
	plainLongCached, err := manager.Generate(t.Context(), serving.Request{
		Prompt: longPrompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !plainLongCached.PrefixCacheHit || !slices.Equal(plainLongCached.Tokens, plainLong.Tokens) {
		t.Fatalf("plain envelope reuse = %+v, want tokens %v", plainLongCached, plainLong.Tokens)
	}

	// A block-aligned prompt exercises the full-block copy on MTP resume: the
	// draft KV row at position-1 lands in a private copy of the cached block.
	blockPrompt := []int32{5, 9, 3, 7, 11, 13, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35}
	plainBlock, err := manager.Generate(t.Context(), serving.Request{
		Prompt: blockPrompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.Generate(t.Context(), serving.Request{
		Prompt: blockPrompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 2},
	}); err != nil {
		t.Fatal(err)
	}
	reusedBlock, err := manager.Generate(t.Context(), serving.Request{
		Prompt: blockPrompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reusedBlock.PrefixCacheHit || reusedBlock.PrefixTokens != len(blockPrompt) ||
		!slices.Equal(reusedBlock.Tokens, plainBlock.Tokens) {
		t.Fatalf("block-aligned MTP reuse = %+v, plain %+v", reusedBlock, plainBlock)
	}
	if err := fresh.Close(); err != nil {
		t.Fatal(err)
	}
	if err := manager.Close(); err != nil {
		t.Fatal(err)
	}
	stats := manager.Metrics()
	if stats.KV.Used != 0 || stats.KV.Shared != 0 || stats.Scheduler.Active != 0 || stats.Prefix.Entries != 0 {
		t.Fatalf("MTP prefix reuse cleanup left resources: %+v", stats)
	}
}

func TestQwen4MTPGPUServingCancellationAndSampler(t *testing.T) {
	if _, err := hip.Open(0); err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	reader, model, tok := qwen4MTPFixture(t)
	backend := qwen4MTPBackend(t, reader, model)
	manager := qwen4MTPManager(t, tok, backend, 1<<30, false)
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	prompt := []int32{5, 9, 3, 7, 11, 13, 17}
	// A non-greedy sampler is rejected rather than silently decoded greedily.
	nonGreedy, err := engine.NewSampler(engine.SamplerConfig{Temperature: 0.7, TopK: 40, Seed: 1}, tok.VocabSize())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.Generate(t.Context(), serving.Request{
		Prompt: prompt, MaxTokens: 4, Sampler: nonGreedy, IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 2},
	}); err == nil {
		t.Fatal("non-greedy MTP request was accepted")
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, err = manager.Generate(ctx, serving.Request{
		Prompt: prompt, MaxTokens: 20, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &serving.MTPOptions{MaxDraft: 3},
		Sink: func(int32, string) error {
			cancel()
			return nil
		},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled MTP request error = %v, want context.Canceled", err)
	}
	qwen4ServingReleased(t, manager)
}
