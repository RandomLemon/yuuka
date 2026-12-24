// Command yuuka loads a GGUF model for inspection, generation, and
// single-request benchmarking.
package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/yuuka-ai/yuuka/backend/npu"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "inspect":
		err = runInspect(os.Args[2:])
	case "run":
		err = runGenerate(os.Args[2:])
	case "bench":
		err = runBench(os.Args[2:])
	case "npu-probe":
		err = runNPUProbe()
	case "-h", "--help", "help":
		usage()
	default:
		err = fmt.Errorf("unknown command %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "yuuka:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `usage: yuuka <command> [options]

commands:
  inspect   print model metadata, configuration, and tensor types
  run       generate text from a prompt
  bench     measure prefill and decode throughput
  npu-probe report NPU device, driver, and userspace runtime availability

`)
}

type loadedModel struct {
	reader    *gguf.Reader
	tokenizer *tokenizer.Tokenizer
	qwen      *qwen35.Model
	qwen4     *qwen4exp.Model
	arch      string
}

func runNPUProbe() error {
	caps := npu.Probe()
	fmt.Printf("state: %s\n", caps.State)
	fmt.Printf("device: %s\n", caps.DevicePath)
	fmt.Printf("driver: %t\n", caps.DriverLoaded)
	fmt.Printf("userspace: %t\n", caps.Userspace)
	if caps.RuntimePath != "" {
		fmt.Printf("runtime: %s\n", caps.RuntimePath)
	}
	if caps.Reason != "" {
		fmt.Printf("reason: %s\n", caps.Reason)
	}
	device, reason := npu.Request(caps)
	fmt.Printf("fallback: %s (%s)\n", device, reason)
	return nil
}

func requestNPU(enabled bool) {
	if !enabled {
		return
	}
	caps := npu.Probe()
	device, reason := npu.Request(caps)
	fmt.Fprintf(os.Stderr, "npu: %s; execution device %s\n", reason, device)
}

func loadWithShards(path string, shards []string) (*loadedModel, error) {
	if path == "" {
		return nil, errors.New("--model is required")
	}
	r, err := gguf.OpenWithShards(path, shards)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.NewFromGGUF(r)
	if err != nil {
		return nil, errors.Join(err, r.Close())
	}
	arch, err := r.String("general.architecture")
	if err != nil {
		return nil, errors.Join(err, r.Close())
	}
	loaded := &loadedModel{reader: r, tokenizer: tok, arch: arch}
	switch arch {
	case qwen35.Architecture, qwen35.MoEArchitecture:
		loaded.qwen, err = qwen35.Load(r)
	case qwen4exp.Architecture:
		loaded.qwen4, err = qwen4exp.Load(r)
	default:
		err = fmt.Errorf("model architecture %q is not supported", arch)
	}
	if err != nil {
		return nil, errors.Join(err, r.Close())
	}
	return loaded, nil
}

func (l *loadedModel) Close() error { return l.reader.Close() }

func (l *loadedModel) contextLength() int {
	if l.qwen4 != nil {
		return int(l.qwen4.Config.ContextLength)
	}
	return l.qwen.Config.ContextLength
}

func (l *loadedModel) vocabSize() int {
	if l.qwen4 != nil {
		return int(l.qwen4.Config.VocabSize)
	}
	return l.qwen.Config.VocabSize
}

func (l *loadedModel) cpuEngine(capacity int, sampler *engine.Sampler, format qwen35.KVFormat) (*engine.Engine, error) {
	if l.qwen4 != nil {
		return engine.NewQwen4ExpWithKVFormat(l.qwen4, l.tokenizer, capacity, sampler, format)
	}
	return engine.NewWithKVFormat(l.qwen, l.tokenizer, capacity, sampler, format)
}

func (l *loadedModel) generationOptions(opts engine.GenerateOptions) engine.GenerateOptions {
	if l.qwen4 != nil && !opts.IgnoreEOS {
		opts.StopTokens = append(opts.StopTokens, int32(l.qwen4.Config.PLE.EOSTokenID))
	}
	return opts
}

func parseShardPaths(value string) []string {
	var paths []string
	for _, part := range strings.Split(value, ",") {
		if part = strings.TrimSpace(part); part != "" {
			paths = append(paths, part)
		}
	}
	return paths
}

func runInspect(args []string) (err error) {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	modelPath := fs.String("model", "", "GGUF model path")
	shardPaths := fs.String("shard", "", "comma-separated auxiliary GGUF shards (PLE table)")
	tensors := fs.Bool("tensors", false, "list every tensor")
	hash := fs.Bool("hash", false, "print the model SHA-256")
	if err := fs.Parse(args); err != nil {
		return err
	}
	l, err := loadWithShards(*modelPath, parseShardPaths(*shardPaths))
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := l.Close(); closeErr != nil {
			err = errors.Join(err, closeErr)
		}
	}()
	fmt.Printf("model: %s\n", l.reader.Path())
	fmt.Printf("gguf_version: %d\n", l.reader.Version())
	fmt.Printf("alignment: %d\n", l.reader.Alignment())
	fmt.Printf("architecture: %s\n", l.arch)
	fmt.Printf("tensors: %d\n", len(l.reader.Tensors()))
	if l.qwen4 != nil {
		printQwen4Topology(l.qwen4)
	} else {
		printQwen35Topology(l.qwen.Config)
	}
	fmt.Printf("tokenizer: model=%s pre=%s vocab=%d eos=%d\n",
		l.tokenizerModel(), l.tokenizerPre(), l.tokenizer.VocabSize(), l.tokenizer.EOSToken())
	summary := l.reader.DTypeSummary()
	types := make([]tensor.DType, 0, len(summary))
	for dtype := range summary {
		types = append(types, dtype)
	}
	sort.Slice(types, func(i, j int) bool { return types[i] < types[j] })
	fmt.Print("dtypes:")
	for _, dtype := range types {
		fmt.Printf(" %s=%d", dtype, summary[dtype])
	}
	fmt.Println()
	if *tensors {
		for _, info := range l.reader.Tensors() {
			fmt.Printf("%-40s %-10s %s\n", info.Name, info.DType, info.ShapeString())
		}
	}
	if *hash {
		sum, err := fileSHA256(l.reader.Path())
		if err != nil {
			return err
		}
		fmt.Printf("sha256: %s\n", sum)
	}
	return nil
}

func printQwen35Topology(cfg *qwen35.Config) {
	fmt.Printf("layers: %d (full_attention=%d, recurrent=%d)\n",
		cfg.BlockCount, len(cfg.FullAttentionLayers()), cfg.BlockCount-len(cfg.FullAttentionLayers()))
	if cfg.IsMoE() {
		fmt.Printf("hidden: %d  vocab: %d\n", cfg.HiddenSize, cfg.VocabSize)
	} else {
		fmt.Printf("hidden: %d  ffn: %d  vocab: %d\n", cfg.HiddenSize, cfg.FFNSize, cfg.VocabSize)
	}
	fmt.Printf("attention: heads=%d kv_heads=%d head_dim=%d rope_dim=%d\n",
		cfg.HeadCount, cfg.KVHeadCount, cfg.HeadDim, cfg.RoPEDim)
	fmt.Printf("ssm: conv=%d state=%d groups=%d time_step_rank=%d inner=%d\n",
		cfg.SSMConvKernel, cfg.SSMStateSize, cfg.SSMGroupCount, cfg.SSMTimeStepRank, cfg.SSMInnerSize)
	fmt.Printf("context: %d  rms_eps: %g  rope_base: %g\n",
		cfg.ContextLength, cfg.RMSNormEps, cfg.RoPEFreqBase)
	if cfg.IsMoE() {
		fmt.Printf("moe: experts=%d used=%d expert_ffn=%d shared_ffn=%d\n",
			cfg.ExpertCount, cfg.ExpertUsedCount, cfg.ExpertFFNSize, cfg.SharedFFNSize)
	}
}

func printQwen4Topology(m *qwen4exp.Model) {
	cfg := m.Config
	qsa := 0
	for _, layer := range m.Layers {
		if layer.QSA != nil {
			qsa++
		}
	}
	fmt.Printf("layers: %d (qsa=%d, recurrent=%d) mtp=%d mtp_ratio=%d\n",
		len(m.Layers), qsa, len(m.Layers)-qsa, cfg.NextNPredictLayers, cfg.MTPCompressRatio)
	fmt.Printf("hidden: %d  vocab: %d\n", cfg.HiddenSize, cfg.VocabSize)
	fmt.Printf("hc: streams=%d low_rank=%d\n", cfg.HCCount, cfg.HCLowRank)
	fmt.Printf("attention: heads=%d kv_heads=%d head_dim=%d rope_dim=%d indexer_heads=%d indexer_dim=%d top_k=%d\n",
		cfg.HeadCount, cfg.KVHeadCount, cfg.HeadDim, cfg.RoPEDim, cfg.IndexerHeadCount, cfg.IndexerHeadDim, cfg.IndexerTopK)
	fmt.Printf("ssm: conv=%d state=%d groups=%d time_step_rank=%d inner=%d\n",
		cfg.SSMConvKernel, cfg.SSMStateSize, cfg.SSMGroupCount, cfg.SSMTimeStepRank, cfg.SSMInnerSize)
	fmt.Printf("context: %d  rms_eps: %.6g  rope_base: %g\n", cfg.ContextLength, cfg.RMSNormEps, cfg.RoPEFreqBase)
	fmt.Printf("ple: layers=%v ngram=%d heads=%d head_dim=%d conv=%d eos=%d rows=%d\n",
		cfg.PLE.Layers, cfg.PLE.NGramSize, cfg.PLE.HeadCount, cfg.PLE.HeadDim, cfg.PLE.ConvKernel, cfg.PLE.EOSTokenID, m.PLETable.Rows)
	fmt.Printf("moe: experts=%d used=%d expert_ffn=%d shared_ffn=%d\n",
		cfg.ExpertCount, cfg.ExpertUsedCount, cfg.ExpertFFNSize, cfg.SharedFFNSize)
	budget := m.MemorySummary()
	const gib = 1 << 30
	fmt.Printf("memory: backbone=%.3f GiB  ple_table=%.3f GiB  kv_f16=%d B/tok  indexer_f16=%g B/tok\n",
		float64(budget.BackboneBytes)/gib, float64(budget.PLETableBytes)/gib, budget.KVF16BytesPerToken, budget.IndexerF16BytesPerToken)
}

// Small helpers avoid exporting display-only metadata from the reader.
func (l *loadedModel) tokenizerModel() string {
	value, _ := l.reader.MetadataValue("tokenizer.ggml.model")
	s, _ := value.AsString()
	return s
}

func (l *loadedModel) tokenizerPre() string {
	value, _ := l.reader.MetadataValue("tokenizer.ggml.pre")
	s, _ := value.AsString()
	return s
}

func fileSHA256(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", hash.Sum(nil)), nil
}

// wrapRunGenerateError turns context cancellation from signal-driven user
// interruption into an explicit non-success error (exit code 1 via main).
func wrapRunGenerateError(err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, context.Canceled) {
		return fmt.Errorf("generation cancelled by user: %w", err)
	}
	return err
}

func runGenerate(args []string) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	modelPath := fs.String("model", "", "GGUF model path")
	shards := fs.String("shard", "", "comma-separated auxiliary GGUF shards (PLE table)")
	prompt := fs.String("prompt", "", "prompt text (reads stdin when empty)")
	system := fs.String("system", "", "system message for chat mode")
	chat := fs.Bool("chat", false, "render the model chat template")
	thinking := fs.Bool("thinking", false, "enable an open reasoning block in chat mode")
	contextSize := fs.Int("ctx", 4096, "context capacity")
	backend := fs.String("backend", "cpu", "execution backend: cpu or hip")
	graph := fs.Bool("graph", false, "enable HIP Graph decode replay with fallback")
	noPackedHCDown := fs.Bool("no-packed-hc-down", false, "use the original HC down weights for qwen4exp HIP prefill")
	prefillExact := fs.Bool("prefill-exact", false, "keep the tier-1 bitwise qwen4exp prefill route")
	reencodePrefill := fs.Bool("prefill-reencode-q8", false, "re-encode quantized qwen4exp prefill weights to Q8_0 at load")
	chunkSize := fs.Int("chunk-size", defaultChunkSize, "HIP prompt chunk size override (automatic for eligible F16 KV prompts)")
	maxTokens := fs.Int("max-tokens", 128, "maximum generated tokens")
	temperature := fs.Float64("temperature", 0, "sampling temperature (0 = greedy)")
	topK := fs.Int("top-k", 40, "top-k sampling cutoff")
	topP := fs.Float64("top-p", 0.95, "nucleus sampling cutoff")
	seed := fs.Int64("seed", 0, "sampling seed")
	kvType := fs.String("kv-type", "f16", "KV cache format: f16, f32, or q8_0")
	speculative := fs.Bool("speculative", false, "enable greedy prompt-lookup speculative decoding")
	specDraft := fs.Int("spec-max-draft", 4, "maximum speculative draft tokens")
	specMin := fs.Int("spec-min-match", 2, "minimum prompt-lookup suffix length")
	npuOpt := fs.Bool("npu", false, "diagnostic NPU probe; fall back to the selected backend")
	if err := fs.Parse(args); err != nil {
		return err
	}
	requestNPU(*npuOpt)
	kvFormat, err := qwen35.ParseKVFormat(*kvType)
	if err != nil {
		return err
	}
	l, err := loadWithShards(*modelPath, parseShardPaths(*shards))
	if err != nil {
		return err
	}
	defer l.Close()
	text := *prompt
	if text == "" {
		raw, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		text = string(raw)
	}
	if text == "" {
		return errors.New("prompt is empty")
	}
	if *chat {
		text, err = l.tokenizer.RenderPrompt(*system, text, tokenizer.ChatOptions{
			AddGenerationPrompt: true,
			EnableThinking:      *thinking,
		})
		if err != nil {
			return err
		}
	}
	ids, err := l.tokenizer.EncodePrompt(text)
	if err != nil {
		return err
	}
	if *contextSize > l.contextLength() {
		return fmt.Errorf("--ctx %d exceeds model context %d", *contextSize, l.contextLength())
	}
	sampler, err := engine.NewSampler(engine.SamplerConfig{
		Temperature: float32(*temperature),
		TopK:        *topK,
		TopP:        float32(*topP),
		Seed:        *seed,
	}, l.vocabSize())
	if err != nil {
		return err
	}
	chunk := prefillChunkOption(fs, *chunkSize, len(ids))
	runner, err := buildEngine(l, *contextSize, sampler, *backend, chunk, kvFormat, *graph, *noPackedHCDown, *prefillExact, *reencodePrefill)
	if err != nil {
		return err
	}
	defer runner.Close()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	started := time.Now()
	var spec *engine.SpeculativeOptions
	if *speculative {
		spec = &engine.SpeculativeOptions{MaxDraft: *specDraft, MinMatch: *specMin}
	}
	result, err := runner.Generate(ctx, ids, l.generationOptions(engine.GenerateOptions{
		MaxTokens:   *maxTokens,
		Speculative: spec,
		OnToken: func(_ int32, delta string) error {
			_, err := io.WriteString(os.Stdout, delta)
			return err
		},
	}))
	if err != nil {
		return wrapRunGenerateError(err)
	}
	if !strings.HasSuffix(result.Text, "\n") {
		fmt.Println()
	}
	fmt.Fprintf(os.Stderr, "prompt_tokens=%d output_tokens=%d finish=%s\n",
		result.PromptTokens, result.OutputTokens, result.FinishReason)
	fmt.Fprintf(os.Stderr, "prefill=%.3fs (%.2f tok/s) ttft=%.3fs decode=%.3fs (%.2f tok/s) total=%.3fs\n",
		result.PrefillTime.Seconds(), result.PromptTokensPS,
		result.TimeToFirst.Seconds(), result.DecodeTime.Seconds(),
		result.DecodeTokensPS, time.Since(started).Seconds())
	if *speculative {
		fmt.Fprintf(os.Stderr, "speculative draft=%d accepted=%d\n",
			result.DraftTokens, result.AcceptedDraft)
	}
	return nil
}

func runBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	modelPath := fs.String("model", "", "GGUF model path")
	shardPaths := fs.String("shard", "", "comma-separated auxiliary GGUF shards (PLE table)")
	promptTokens := fs.Int("prompt-tokens", 128, "prompt length in tokens")
	decodeTokens := fs.Int("decode-tokens", 32, "generated tokens per repetition")
	contextSize := fs.Int("ctx", 0, "context capacity (default: prompt + decode + 64)")
	backend := fs.String("backend", "cpu", "execution backend: cpu or hip")
	graph := fs.Bool("graph", false, "enable HIP Graph decode replay with fallback")
	noPackedHCDown := fs.Bool("no-packed-hc-down", false, "use the original HC down weights for qwen4exp HIP prefill")
	prefillExact := fs.Bool("prefill-exact", false, "keep the tier-1 bitwise qwen4exp prefill route")
	reencodePrefill := fs.Bool("prefill-reencode-q8", false, "re-encode quantized qwen4exp prefill weights to Q8_0 at load")
	chunkSize := fs.Int("chunk-size", defaultChunkSize, "HIP prompt chunk size override (automatic for eligible F16 KV prompts)")
	warmup := fs.Int("warmup", 1, "warmup repetitions")
	reps := fs.Int("reps", 3, "measured repetitions")
	hash := fs.Bool("hash", false, "print the model SHA-256")
	kvType := fs.String("kv-type", "f16", "KV cache format: f16, f32, or q8_0")
	speculative := fs.Bool("speculative", false, "enable greedy prompt-lookup speculative decoding")
	specDraft := fs.Int("spec-max-draft", 4, "maximum speculative draft tokens")
	specMin := fs.Int("spec-min-match", 2, "minimum prompt-lookup suffix length")
	npuOpt := fs.Bool("npu", false, "diagnostic NPU probe; fall back to the selected backend")
	if err := fs.Parse(args); err != nil {
		return err
	}
	requestNPU(*npuOpt)
	kvFormat, err := qwen35.ParseKVFormat(*kvType)
	if err != nil {
		return err
	}
	if *promptTokens <= 0 || *decodeTokens <= 0 {
		return errors.New("prompt and decode token counts must be positive")
	}
	l, err := loadWithShards(*modelPath, parseShardPaths(*shardPaths))
	if err != nil {
		return err
	}
	defer l.Close()
	corpus := strings.Repeat("The quick brown fox jumps over the lazy dog. ", (*promptTokens+8)/8+2)
	ids, err := l.tokenizer.EncodePrompt(corpus)
	if err != nil {
		return err
	}
	if len(ids) < *promptTokens {
		return fmt.Errorf("corpus produced %d tokens, need %d", len(ids), *promptTokens)
	}
	ids = ids[:*promptTokens]
	capacity := *contextSize
	if capacity == 0 {
		capacity = *promptTokens + *decodeTokens + 64
	}
	if capacity > l.contextLength() {
		return fmt.Errorf("--ctx %d exceeds model context %d", capacity, l.contextLength())
	}
	sampler, err := engine.NewSampler(engine.SamplerConfig{}, l.vocabSize())
	if err != nil {
		return err
	}
	chunk := prefillChunkOption(fs, *chunkSize, len(ids))
	runner, err := buildEngine(l, capacity, sampler, *backend, chunk, kvFormat, *graph, *noPackedHCDown, *prefillExact, *reencodePrefill)
	if err != nil {
		return err
	}
	defer runner.Close()
	var spec *engine.SpeculativeOptions
	if *speculative {
		spec = &engine.SpeculativeOptions{MaxDraft: *specDraft, MinMatch: *specMin}
	}
	run := func() (*engine.GenerateResult, error) {
		return runner.Generate(context.Background(), ids, l.generationOptions(engine.GenerateOptions{
			MaxTokens:   *decodeTokens,
			IgnoreEOS:   true,
			Speculative: spec,
		}))
	}
	for range *warmup {
		if _, err := run(); err != nil {
			return err
		}
	}
	prefillSamples := make([]float64, 0, *reps)
	decodeSamples := make([]float64, 0, *reps)
	ttftSamples := make([]float64, 0, *reps)
	for i := 0; i < *reps; i++ {
		result, err := run()
		if err != nil {
			return err
		}
		prefillSamples = append(prefillSamples, result.PrefillTime.Seconds())
		decodeSamples = append(decodeSamples, result.DecodeTime.Seconds())
		ttftSamples = append(ttftSamples, result.TimeToFirst.Seconds())
	}
	fmt.Printf("model: %s\n", l.reader.Path())
	fmt.Printf("architecture: %s  quantization: %s  backend: %s  kv: %s\n",
		l.arch, l.quantizationLabel(), *backend, kvFormat)
	if *hash {
		sum, err := fileSHA256(l.reader.Path())
		if err != nil {
			return err
		}
		fmt.Printf("sha256: %s\n", sum)
	}
	fmt.Printf("prompt_tokens: %d  decode_tokens: %d  reps: %d  warmup: %d  context: %d\n",
		*promptTokens, *decodeTokens, *reps, *warmup, capacity)
	fmt.Printf("prefill: p50=%.3fs p95=%.3fs (%.2f tok/s p50)\n",
		percentile(prefillSamples, 0.50), percentile(prefillSamples, 0.95),
		float64(*promptTokens)/percentile(prefillSamples, 0.50))
	fmt.Printf("ttft: p50=%.3fs p95=%.3fs\n", percentile(ttftSamples, 0.50), percentile(ttftSamples, 0.95))
	fmt.Printf("decode: p50=%.3fs p95=%.3fs (%.2f tok/s p50)\n",
		percentile(decodeSamples, 0.50), percentile(decodeSamples, 0.95),
		float64(*decodeTokens-1)/percentile(decodeSamples, 0.50))
	if *speculative {
		result, err := run()
		if err != nil {
			return err
		}
		acceptance := 0.0
		if result.DraftTokens > 0 {
			acceptance = float64(result.AcceptedDraft) / float64(result.DraftTokens)
		}
		fmt.Printf("speculative: draft=%d accepted=%d acceptance=%.3f\n",
			result.DraftTokens, result.AcceptedDraft, acceptance)
	}
	return nil
}

func percentile(values []float64, p float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	index := int(math.Ceil(p*float64(len(sorted)))) - 1
	if index < 0 {
		index = 0
	}
	if index >= len(sorted) {
		index = len(sorted) - 1
	}
	return sorted[index]
}

const defaultChunkSize = 512

type chunkSizeOption struct {
	rows         int
	promptTokens int
	explicit     bool
}

func prefillChunkOption(fs *flag.FlagSet, rows, promptTokens int) chunkSizeOption {
	chunk := chunkSizeOption{rows: rows, promptTokens: promptTokens}
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "chunk-size" {
			chunk.explicit = true
		}
	})
	return chunk
}

func (c chunkSizeOption) resolve(arch string, cfg *qwen35.Config, quantization string, format qwen35.KVFormat) int {
	arch, _, _ = strings.Cut(arch, ":")
	if !c.explicit && arch == "gfx1151" && format == qwen35.KVF16 &&
		cfg.Architecture == qwen35.Architecture && cfg.BlockCount == 32 &&
		cfg.HiddenSize == 2560 && cfg.FFNSize == 9216 && quantization == "Q4_K_M" &&
		cfg.HeadCount == 16 && cfg.KVHeadCount == 4 && cfg.HeadDim == 256 &&
		c.promptTokens >= 1024 && c.promptTokens <= 8192 {
		return 1024
	}
	return c.rows
}

func buildEngine(l *loadedModel, capacity int, sampler *engine.Sampler, backend string, chunk chunkSizeOption, format qwen35.KVFormat, graph, noPackedHCDown, prefillExact, reencodePrefill bool) (*engine.Engine, error) {
	switch backend {
	case "cpu":
		return l.cpuEngine(capacity, sampler, format)
	case "hip":
		runtime, err := newHIPRuntime(l, capacity, format, chunk, graph, noPackedHCDown, prefillExact, reencodePrefill)
		if err != nil {
			return nil, err
		}
		runner, err := engine.NewWithRuntime(runtime, l.tokenizer, sampler)
		if err != nil {
			return nil, errors.Join(err, runtime.Close())
		}
		return runner, nil
	default:
		return nil, fmt.Errorf("unknown backend %q (want cpu or hip)", backend)
	}
}

func (l *loadedModel) quantizationLabel() string {
	value, ok := l.reader.MetadataValue("general.file_type")
	if !ok {
		return "unknown"
	}
	raw, err := value.AsUint()
	if err != nil {
		return "unknown"
	}
	switch raw {
	case 7:
		return "Q8_0"
	case 10:
		return "Q2_K"
	case 11:
		return "Q3_K_S"
	case 12:
		return "Q3_K_M"
	case 13:
		return "Q3_K_L"
	case 14:
		return "Q4_K_S"
	case 15:
		return "Q4_K_M"
	case 16:
		return "Q5_K_S"
	case 17:
		return "Q5_K_M"
	case 18:
		return "Q6_K"
	default:
		return fmt.Sprintf("file_type=%d", raw)
	}
}
