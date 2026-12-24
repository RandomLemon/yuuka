// Command yuuka-server exposes a loaded GGUF model through an
// OpenAI-compatible chat completions endpoint backed by the continuous
// scheduler, paged KV cache, prefix cache, and optional HIP Graph replay.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/pprof"
	"os"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/yuuka-ai/yuuka/backend/npu"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/internal/modelload"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/serving"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

const maxRequestBody = 8 << 20

type backendConfig struct {
	Backend           string
	Blocks            int
	BlockSize         int
	PrefillChunk      int
	PrefillExact      bool
	NoPackedHCDown    bool
	ReencodePrefillQ8 bool
	Graph             bool
	ModelKey          string
	KVFormat          memory.KVFormat
}

type server struct {
	manager     *serving.Manager
	tokenizer   *tokenizer.Tokenizer
	model       *loadedServerModel
	contextSize int
	modelName   string
	backend     string
	graph       bool
	mtpDraft    int
	started     time.Time
	requestSeq  atomic.Int64

	streamWriteTimeout time.Duration
	newStreamWriter    func(http.ResponseWriter, time.Duration) streamWriter
}

func main() {
	modelPath := flag.String("model", "", "GGUF model path")
	shardList := flag.String("shard", "", "comma-separated auxiliary GGUF shards (PLE table)")
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	contextSize := flag.Int("ctx", 4096, "maximum prompt plus output tokens per request")
	modelName := flag.String("model-name", "yuuka", "model identifier returned by the API")
	backendName := flag.String("backend", "cpu", "execution backend: cpu or hip")
	blockSize := flag.Int("block-size", 16, "KV cache block size in tokens")
	kvBlocks := flag.Int("kv-blocks", 0, "total KV blocks (0 derives from ctx and concurrency)")
	concurrency := flag.Int("max-concurrency", 4, "maximum active requests")
	queue := flag.Int("max-queue", 64, "maximum pending queue length (0 disables queueing beyond max-concurrency; negative rejected)")
	prefillChunk := flag.Int("prefill-chunk", modelload.DefaultPrefillChunk, "prompt tokens processed per prefill opportunity (0 selects the shared recommended default)")
	noPackedHCDown := flag.Bool("no-packed-hc-down", false, "use the original HC down weights for qwen4exp HIP prefill")
	prefillExact := flag.Bool("prefill-exact", false, "keep the tier-1 bitwise qwen4exp prefill route")
	reencodePrefill := flag.Bool("prefill-reencode-q8", false, "re-encode quantized qwen4exp prefill weights to Q8_0 at load")
	requestTimeout := flag.Duration("request-timeout", 5*time.Minute, "per-request deadline (0 disables request timeout; negative rejected)")
	queueTimeout := flag.Duration("queue-timeout", 30*time.Second, "maximum queue wait before admission (0 disables queue timeout; negative rejected)")
	readHeaderTimeout := flag.Duration("read-header-timeout", 10*time.Second, "HTTP header read timeout")
	readTimeout := flag.Duration("read-timeout", 30*time.Second, "HTTP request header and body read timeout")
	idleTimeout := flag.Duration("idle-timeout", 60*time.Second, "HTTP keep-alive idle timeout")
	streamWriteTimeout := flag.Duration("stream-write-timeout", 10*time.Second, "per-write SSE write/flush deadline (0 disables)")
	pprofAddr := flag.String("pprof-addr", "", "separate listen address for unauthenticated /debug/pprof (e.g. 127.0.0.1:6060; empty disables, never served on --addr)")
	shutdownTimeout := flag.Duration("shutdown-timeout", 15*time.Second, "shared total budget for HTTP and scheduler graceful shutdown")
	prefixCache := flag.Bool("prefix-cache", true, "enable prompt prefix caching")
	prefixEntries := flag.Int("prefix-entries", 64, "maximum cached prefixes")
	prefixBlocks := flag.Int("prefix-blocks", 0, "maximum blocks held by the prefix cache (0 = pool)")
	graph := flag.Bool("graph", false, "enable HIP Graph decode replay with fallback")
	mtpDraft := flag.Int("mtp-draft", 0, "greedy qwen4exp MTP draft tokens per request (0 disables)")
	mtpCheckpointMB := flag.Int("mtp-checkpoint-mb", 512, "aggregate per-session MTP checkpoint and draft-state budget in MiB")
	kvType := flag.String("kv-type", "f16", "KV cache format for qwen35, qwen35moe, and qwen4exp: f16, f32, or q8_0")
	npuOpt := flag.Bool("npu", false, "diagnostic NPU probe; fall back to the GPU backend")
	modelKey := flag.String("model-key", "", "override the prefix-cache model identity")
	flag.Parse()

	if *modelPath == "" {
		log.Fatal("--model is required")
	}
	if *backendName != "cpu" && *backendName != "hip" {
		log.Fatalf("unknown backend %q (want cpu or hip)", *backendName)
	}
	if *npuOpt {
		caps := npu.Probe()
		device, reason := npu.Request(caps)
		log.Printf("npu: %s; execution device %s", reason, device)
	}
	if *contextSize <= 0 {
		log.Fatal("--ctx must be positive")
	}
	if *blockSize <= 0 {
		log.Fatal("--block-size must be positive")
	}
	if *prefillChunk < 0 {
		log.Fatal("--prefill-chunk must not be negative (0 = shared recommended default)")
	}
	if *concurrency <= 0 {
		log.Fatal("--max-concurrency must be positive")
	}
	if err := validateSchedulingLimits(*queue, *requestTimeout, *queueTimeout); err != nil {
		log.Fatal(err)
	}
	if *mtpDraft < 0 || *mtpDraft > 16 {
		log.Fatal("--mtp-draft must be between 0 and 16")
	}
	if *mtpCheckpointMB < 0 {
		log.Fatal("--mtp-checkpoint-mb must not be negative")
	}
	if *readHeaderTimeout < 0 || *readTimeout < 0 || *idleTimeout < 0 || *streamWriteTimeout < 0 {
		log.Fatal("HTTP timeouts must not be negative")
	}
	if *shutdownTimeout <= 0 {
		log.Fatal("--shutdown-timeout must be positive")
	}
	if *mtpDraft > 0 && *mtpCheckpointMB <= 0 {
		log.Fatal("--mtp-checkpoint-mb must be positive when --mtp-draft is enabled")
	}
	kvFormat, err := memory.ParseKVFormat(*kvType)
	if err != nil {
		log.Fatal(err)
	}
	if *kvBlocks <= 0 {
		blocks := (*contextSize + *blockSize - 1) / *blockSize
		blocks++ // headroom for prefix copy-on-write and cache entries
		*kvBlocks = blocks * *concurrency
		if *kvBlocks < blocks {
			log.Fatal("--kv-blocks is too small for one context")
		}
	}
	var shards []string
	for _, part := range strings.Split(*shardList, ",") {
		if part = strings.TrimSpace(part); part != "" {
			shards = append(shards, part)
		}
	}
	key := *modelKey
	if key == "" {
		hashed, err := hashFile(*modelPath)
		if err != nil {
			log.Fatal(err)
		}
		key = hashed
		for _, shard := range shards {
			shardHash, err := hashFile(shard)
			if err != nil {
				log.Fatal(err)
			}
			key += "|shard=" + shardHash
		}
	}
	key += "|kv=" + kvFormat.String()

	reader, err := gguf.OpenWithShards(*modelPath, shards)
	if err != nil {
		log.Fatal(err)
	}
	defer reader.Close()
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		log.Fatal(err)
	}
	model, err := loadServerModel(reader)
	if err != nil {
		log.Fatal(err)
	}
	if *contextSize > model.ContextLength() {
		log.Fatalf("--ctx %d exceeds model context %d", *contextSize, model.ContextLength())
	}
	// Resolve effective prefill chunk once so backend and scheduler agree.
	prefillChunkRows := *prefillChunk
	if prefillChunkRows == 0 {
		arch := "cpu"
		if *backendName == "hip" {
			arch = "gfx1151"
		}
		var cfg *qwen35.Config
		if model.Qwen35 != nil {
			cfg = model.Qwen35.Config
		}
		prefillChunkRows = modelload.RecommendedPrefillChunk(arch, cfg,
			modelload.QuantizationLabel(reader), kvFormat, 0, modelload.DefaultPrefillChunk)
	}
	backend, err := newBackend(model, backendConfig{
		Backend:           *backendName,
		Blocks:            *kvBlocks,
		BlockSize:         *blockSize,
		PrefillChunk:      prefillChunkRows,
		PrefillExact:      *prefillExact,
		NoPackedHCDown:    *noPackedHCDown,
		ReencodePrefillQ8: *reencodePrefill,
		Graph:             *graph,
		ModelKey:          key,
		KVFormat:          kvFormat,
	})
	if err != nil {
		log.Fatal(err)
	}
	if *mtpDraft > 0 {
		mb, ok := backend.(serving.MTPBackend)
		if !ok || !mb.MTPAvailable() || mb.MTPSessionBytes() == 0 {
			_ = backend.Close()
			log.Fatal("--mtp-draft requires a HIP qwen4exp model with an MTP draft block")
		}
	}
	manager, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize:              *contextSize,
		PrefixEnabled:            *prefixCache,
		PrefixEntries:            *prefixEntries,
		PrefixCapacityBlocks:     *prefixBlocks,
		MTPCheckpointBudgetBytes: uint64(*mtpCheckpointMB) << 20,
		Scheduler: scheduler.Config{
			MaxActive:       *concurrency,
			MaxQueue:        *queue,
			MaxBatch:        *concurrency,
			PrefillChunk:    prefillChunkRows,
			PrefillPerCycle: 1,
			DecodePerCycle:  *concurrency,
			RequestTimeout:  *requestTimeout,
			QueueTimeout:    *queueTimeout,
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	if err := manager.Start(context.Background()); err != nil {
		log.Fatal(err)
	}
	defer manager.Close()

	srv := &server{
		manager:            manager,
		tokenizer:          tok,
		model:              model,
		contextSize:        *contextSize,
		modelName:          *modelName,
		backend:            *backendName,
		graph:              *graph,
		mtpDraft:           *mtpDraft,
		started:            time.Now(),
		streamWriteTimeout: *streamWriteTimeout,
	}
	httpOpts := httpServerOptions{
		ReadHeaderTimeout: *readHeaderTimeout,
		ReadTimeout:       *readTimeout,
		IdleTimeout:       *idleTimeout,
	}
	var pprofServer *http.Server
	if *pprofAddr != "" {
		pprofServer = newHTTPServer(*pprofAddr, newPprofMux(), httpOpts)
		defer pprofServer.Close()
		go func() {
			if err := pprofServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Printf("pprof server stopped: %v", err)
			}
		}()
		log.Printf("pprof listening separately on %s", *pprofAddr)
	}
	httpServer := newHTTPServer(*addr, srv.routes(), httpOpts)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	log.Printf("effective config: %+v", srv.effectiveConfigSummary())
	log.Printf("yuuka-server listening on %s model=%s backend=%s context=%d blocks=%d block_size=%d concurrency=%d prefix_cache=%v graph=%v mtp_draft=%d mtp_checkpoint_mb=%d",
		*addr, *modelPath, *backendName, *contextSize, *kvBlocks, *blockSize,
		*concurrency, *prefixCache, *graph, *mtpDraft, *mtpCheckpointMB)
	serveErr := make(chan error, 1)
	go func() { serveErr <- httpServer.ListenAndServe() }()
	select {
	case <-ctx.Done():
		if err := shutdownServers(httpServer, serveErr, manager, *shutdownTimeout); err != nil {
			log.Printf("server shutdown completed with errors: %v", err)
		}
		if pprofServer != nil {
			_ = pprofServer.Close()
		}
	case err := <-serveErr:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}
}

func prefillModeLabel(ec map[string]any) string {
	if fast, ok := ec["prefill_fast"].(bool); ok && fast {
		return "fast"
	}
	if _, ok := ec["prefill_fast"]; ok {
		return "tier1"
	}
	return "default"
}

func (s *server) effectiveConfigSummary() map[string]any {
	out := s.manager.EffectiveConfig()
	out["server_backend"] = s.backend
	out["mtp_draft"] = s.mtpDraft
	out["configured_graph"] = s.graph
	return out
}

// shutdownServers drains httpServer and manager concurrently under one shared
// total budget and joins the serve loop with bounded fallback Close calls. It
// never waits unboundedly on httpDone or scheduler done after budget expiry.
func shutdownServers(httpServer *http.Server, serveErr <-chan error, manager *serving.Manager, budget time.Duration) error {
	if budget <= 0 {
		budget = 15 * time.Second
	}
	totalCtx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()

	var wg sync.WaitGroup
	var httpErr, mgrErr error
	wg.Add(2)
	go func() {
		defer wg.Done()
		httpErr = httpServer.Shutdown(totalCtx)
	}()
	go func() {
		defer wg.Done()
		mgrErr = manager.Shutdown(totalCtx)
	}()
	// Both Shutdown implementations honor totalCtx and return at its deadline.
	wg.Wait()

	var errs []error
	if httpErr != nil {
		errs = append(errs, fmt.Errorf("http shutdown: %w", httpErr))
	}
	if mgrErr != nil {
		errs = append(errs, fmt.Errorf("manager shutdown: %w", mgrErr))
	}
	// Close unconditionally as a backstop for connections still open after
	// Shutdown returns (including timeout paths); safe and idempotent.
	_ = httpServer.Close()

	select {
	case serr := <-serveErr:
		if serr != nil && !errors.Is(serr, http.ErrServerClosed) {
			errs = append(errs, fmt.Errorf("http serve: %w", serr))
		}
	case <-time.After(2 * time.Second):
		errs = append(errs, errors.New("http serve loop did not exit after Close"))
	}
	return errors.Join(errs...)
}

// routes builds the business API mux. pprof endpoints are deliberately not
// mounted here so binding --addr to a non-loopback interface never exposes
// unauthenticated profiling handlers.
func (s *server) routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealth)
	mux.HandleFunc("/metrics", s.handleMetrics)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleChat)
	return mux
}

// newPprofMux builds the isolated mux served only by the separate --pprof-addr
// listener when explicitly enabled.
func newPprofMux() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/debug/pprof/", pprof.Index)
	mux.HandleFunc("/debug/pprof/cmdline", pprof.Cmdline)
	mux.HandleFunc("/debug/pprof/profile", pprof.Profile)
	mux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
	mux.HandleFunc("/debug/pprof/trace", pprof.Trace)
	return mux
}

type httpServerOptions struct {
	ReadHeaderTimeout time.Duration
	ReadTimeout       time.Duration
	IdleTimeout       time.Duration
}

// newHTTPServer constructs the HTTP server with read/idle timeouts and an
// intentionally zero WriteTimeout: long SSE streams are bounded per write by
// httpStreamWriter's SetWriteDeadline instead of a connection-wide write cap.
func newHTTPServer(addr string, handler http.Handler, opts httpServerOptions) *http.Server {
	if opts.ReadHeaderTimeout <= 0 {
		opts.ReadHeaderTimeout = 10 * time.Second
	}
	return &http.Server{
		Addr:              addr,
		Handler:           handler,
		ReadHeaderTimeout: opts.ReadHeaderTimeout,
		ReadTimeout:       opts.ReadTimeout,
		IdleTimeout:       opts.IdleTimeout,
		WriteTimeout:      0,
	}
}

func hashFile(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func (s *server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "GET required", "")
		return
	}
	metrics := s.manager.Metrics()
	limits := s.manager.Limits()
	writeJSON(w, http.StatusOK, map[string]any{
		"status":           "ok",
		"model":            s.modelName,
		"architecture":     s.model.Arch,
		"context":          s.contextSize,
		"vocab_size":       s.model.VocabSize(),
		"backend":          s.backend,
		"graph":            s.graph,
		"prefix_cache":     metrics.Prefix.MaxEntries > 0,
		"uptime_s":         time.Since(s.started).Seconds(),
		"queue_depth":      metrics.Scheduler.QueueDepth,
		"active":           metrics.Scheduler.Active,
		"kv_blocks":        metrics.KV.Total,
		"kv_used":          metrics.KV.Used,
		"limits":           limits,
		"effective_config": s.effectiveConfigSummary(),
	})
}

func (s *server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "GET required", "")
		return
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	metrics := s.manager.Metrics()
	limits := s.manager.Limits()
	sched := metrics.Scheduler
	kv := metrics.KV
	prefix := metrics.Prefix
	ec := s.effectiveConfigSummary()
	fmt.Fprintf(w, "# HELP yuuka_effective_config_info Effective serving configuration (constant 1 with label dimensions).\n")
	fmt.Fprintf(w, "# TYPE yuuka_effective_config_info gauge\n")
	fmt.Fprintf(w, "yuuka_effective_config_info{backend=%s,graph=%s,kv_format=%s,prefill_mode=%s} 1\n",
		strconv.Quote(fmt.Sprint(ec["engine_backend"])), strconv.Quote(fmt.Sprint(ec["graph"])),
		strconv.Quote(fmt.Sprint(ec["kv_format"])), strconv.Quote(prefillModeLabel(ec)))
	fmt.Fprintf(w, "# HELP yuuka_requests_total Accepted submissions.\n")
	fmt.Fprintf(w, "# TYPE yuuka_requests_total counter\nyuuka_requests_total %d\n", sched.Submissions)
	fmt.Fprintf(w, "# TYPE yuuka_requests_admitted_total counter\nyuuka_requests_admitted_total %d\n", sched.Admitted)
	fmt.Fprintf(w, "# TYPE yuuka_requests_completed_total counter\nyuuka_requests_completed_total %d\n", sched.Completed)
	fmt.Fprintf(w, "# TYPE yuuka_requests_failed_total counter\nyuuka_requests_failed_total %d\n", sched.Failures)
	fmt.Fprintf(w, "# TYPE yuuka_requests_cancelled_total counter\nyuuka_requests_cancelled_total %d\n", sched.Cancelled)
	fmt.Fprintf(w, "# TYPE yuuka_requests_timeout_total counter\nyuuka_requests_timeout_total %d\n", sched.Timeouts)
	fmt.Fprintf(w, "# TYPE yuuka_queue_full_total counter\nyuuka_queue_full_total %d\n", sched.QueueFull)
	fmt.Fprintf(w, "# TYPE yuuka_capacity_rejected_total counter\nyuuka_capacity_rejected_total %d\n", sched.CapacityRejected)
	fmt.Fprintf(w, "# TYPE yuuka_prompt_tokens_total counter\nyuuka_prompt_tokens_total %d\n", sched.PromptTokens)
	fmt.Fprintf(w, "# TYPE yuuka_tokens_generated_total counter\nyuuka_tokens_generated_total %d\n", sched.GeneratedTokens)
	fmt.Fprintf(w, "# TYPE yuuka_queue_wait_seconds_total counter\nyuuka_queue_wait_seconds_total %f\n", sched.QueueWaitTotal.Seconds())
	fmt.Fprintf(w, "# TYPE yuuka_prefill_seconds_total counter\nyuuka_prefill_seconds_total %f\n", sched.PrefillTotal.Seconds())
	fmt.Fprintf(w, "# TYPE yuuka_decode_seconds_total counter\nyuuka_decode_seconds_total %f\n", sched.DecodeTotal.Seconds())
	fmt.Fprintf(w, "# TYPE yuuka_sampling_seconds_total counter\nyuuka_sampling_seconds_total %f\n", sched.SamplingTotal.Seconds())
	fmt.Fprintf(w, "# TYPE yuuka_request_queue_depth gauge\nyuuka_request_queue_depth %d\n", sched.QueueDepth)
	fmt.Fprintf(w, "# TYPE yuuka_requests_active gauge\nyuuka_requests_active %d\n", sched.Active)
	fmt.Fprintf(w, "# TYPE yuuka_batch_size_last gauge\nyuuka_batch_size_last %d\n", sched.LastBatch)
	fmt.Fprintf(w, "# TYPE yuuka_batch_size_max gauge\nyuuka_batch_size_max %d\n", sched.MaxBatchObserved)
	fmt.Fprintf(w, "# TYPE yuuka_active_max gauge\nyuuka_active_max %d\n", sched.MaxActiveObserved)
	latency := func(name, help string, summary scheduler.LatencySummary) {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s gauge\n", name, help, name)
		for _, quantile := range []struct {
			label string
			value time.Duration
		}{
			{"0.5", summary.P50},
			{"0.95", summary.P95},
			{"0.99", summary.P99},
		} {
			fmt.Fprintf(w, "%s{quantile=%q} %f\n", name, quantile.label, quantile.value.Seconds())
		}
		fmt.Fprintf(w, "%s_max %f\n", name, summary.Max.Seconds())
	}
	latency("yuuka_ttft_seconds", "Time to first token.", sched.TTFT)
	latency("yuuka_tpot_seconds", "Time per output token.", sched.TPOT)
	fmt.Fprintf(w, "# TYPE yuuka_kv_blocks_total gauge\nyuuka_kv_blocks_total %d\n", kv.Total)
	fmt.Fprintf(w, "# TYPE yuuka_kv_blocks_used gauge\nyuuka_kv_blocks_used %d\n", kv.Used)
	fmt.Fprintf(w, "# TYPE yuuka_kv_blocks_free gauge\nyuuka_kv_blocks_free %d\n", kv.Free)
	fmt.Fprintf(w, "# TYPE yuuka_kv_blocks_shared gauge\nyuuka_kv_blocks_shared %d\n", kv.Shared)
	fmt.Fprintf(w, "# TYPE yuuka_kv_block_size gauge\nyuuka_kv_block_size %d\n", kv.BlockSize)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_entries gauge\nyuuka_prefix_entries %d\n", prefix.Entries)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_blocks gauge\nyuuka_prefix_blocks %d\n", prefix.Blocks)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_hits_total counter\nyuuka_prefix_hits_total %d\n", prefix.Hits)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_misses_total counter\nyuuka_prefix_misses_total %d\n", prefix.Misses)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_inserts_total counter\nyuuka_prefix_inserts_total %d\n", prefix.Inserts)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_evictions_total counter\nyuuka_prefix_evictions_total %d\n", prefix.Evictions)
	fmt.Fprintf(w, "# TYPE yuuka_model_loaded gauge\nyuuka_model_loaded 1\n")
	fmt.Fprintf(w, "# TYPE yuuka_context_size gauge\nyuuka_context_size %d\n", s.contextSize)
	fmt.Fprintf(w, "# TYPE yuuka_max_concurrency gauge\nyuuka_max_concurrency %d\n", limits.MaxActive)
	fmt.Fprintf(w, "# TYPE yuuka_max_queue gauge\nyuuka_max_queue %d\n", limits.MaxQueue)
	fmt.Fprintf(w, "# TYPE yuuka_max_batch gauge\nyuuka_max_batch %d\n", limits.MaxBatch)
	fmt.Fprintf(w, "# TYPE yuuka_prefill_chunk gauge\nyuuka_prefill_chunk %d\n", limits.PrefillChunk)
	fmt.Fprintf(w, "# TYPE yuuka_prefill_per_cycle gauge\nyuuka_prefill_per_cycle %d\n", limits.PrefillPerCycle)
	fmt.Fprintf(w, "# TYPE yuuka_decode_per_cycle gauge\nyuuka_decode_per_cycle %d\n", limits.DecodePerCycle)
	fmt.Fprintf(w, "# TYPE yuuka_request_timeout_seconds gauge\nyuuka_request_timeout_seconds %f\n", limits.RequestTimeoutSeconds)
	fmt.Fprintf(w, "# TYPE yuuka_queue_timeout_seconds gauge\nyuuka_queue_timeout_seconds %f\n", limits.QueueTimeoutSeconds)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_max_entries gauge\nyuuka_prefix_max_entries %d\n", limits.PrefixEntries)
	fmt.Fprintf(w, "# TYPE yuuka_prefix_max_blocks gauge\nyuuka_prefix_max_blocks %d\n", limits.PrefixBlocks)
	fmt.Fprintf(w, "# TYPE yuuka_uptime_seconds gauge\nyuuka_uptime_seconds %f\n", time.Since(s.started).Seconds())
}

func (s *server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "GET required", "")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []any{map[string]any{
			"id":       s.modelName,
			"object":   "model",
			"created":  s.started.Unix(),
			"owned_by": "yuuka",
			"meta": map[string]any{
				"architecture": s.model.Arch,
				"context":      s.contextSize,
				"vocab_size":   s.model.VocabSize(),
				"backend":      s.backend,
				"graph":        s.graph,
				"block_size":   s.manager.BlockSize(),
			},
		}},
	})
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type chatRequest struct {
	Model               string          `json:"model"`
	Messages            []chatMessage   `json:"messages"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	Temperature         *float64        `json:"temperature"`
	TopP                *float64        `json:"top_p"`
	TopK                *int            `json:"top_k"`
	Seed                *int64          `json:"seed"`
	Stream              bool            `json:"stream"`
	Stop                stopSequences   `json:"stop"`
	StopTokenIDs        []int32         `json:"stop_token_ids"`
	EnableThinking      *bool           `json:"enable_thinking"`
	ChatTemplateKwargs  map[string]any  `json:"chat_template_kwargs"`
	N                   *int            `json:"n"`
	PresencePenalty     *float64        `json:"presence_penalty"`
	FrequencyPenalty    *float64        `json:"frequency_penalty"`
	Logprobs            *bool           `json:"logprobs"`
	TopLogprobs         *int            `json:"top_logprobs"`
	ResponseFormat      json.RawMessage `json:"response_format"`
	Tools               json.RawMessage `json:"tools"`
	StreamOptions       json.RawMessage `json:"stream_options"`
	User                string          `json:"user"`
}

type stopSequences []string

func (s *stopSequences) UnmarshalJSON(data []byte) error {
	if strings.TrimSpace(string(data)) == "null" {
		return fmt.Errorf("stop must be a string or array of strings")
	}
	var single string
	if err := json.Unmarshal(data, &single); err == nil {
		if single == "" {
			return fmt.Errorf("stop strings must not be empty")
		}
		*s = []string{single}
		return nil
	}
	var many []string
	if err := json.Unmarshal(data, &many); err != nil {
		return fmt.Errorf("stop must be a string or array of strings")
	}
	for _, stop := range many {
		if stop == "" {
			return fmt.Errorf("stop strings must not be empty")
		}
	}
	*s = many
	return nil
}

func (m chatMessage) text() (string, error) {
	if strings.TrimSpace(string(m.Content)) == "null" {
		return "", fmt.Errorf("message content must be a string or text parts")
	}
	var single string
	if err := json.Unmarshal(m.Content, &single); err == nil {
		return single, nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	decoder := json.NewDecoder(bytes.NewReader(m.Content))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&parts); err != nil {
		return "", fmt.Errorf("message content must be a string or text parts")
	}
	var out strings.Builder
	for _, part := range parts {
		switch part.Type {
		case "text":
			out.WriteString(part.Text)
		case "image_url", "input_image", "image":
			return "", fmt.Errorf("image content is not supported by this text-only build")
		default:
			return "", fmt.Errorf("unsupported content part %q", part.Type)
		}
	}
	return out.String(), nil
}

func (s *server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST required", "")
		return
	}
	id := fmt.Sprintf("chatcmpl-%d", s.requestSeq.Add(1))
	w.Header().Set("X-Request-ID", id)

	if r.ContentLength > int64(maxRequestBody) {
		writeError(w, http.StatusRequestEntityTooLarge, "request_too_large",
			fmt.Sprintf("request body exceeds %d bytes", maxRequestBody), id)
		return
	}
	var req chatRequest
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, int64(maxRequestBody)))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&req); err != nil {
		writeDecodeError(w, id, err)
		return
	}
	var trailing json.RawMessage
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			err = errors.New("multiple JSON values")
		}
		writeDecodeError(w, id, err)
		return
	}
	if req.Model != "" && req.Model != s.modelName {
		writeError(w, http.StatusNotFound, "model_not_found", "requested model is not loaded", id)
		return
	}
	if err := validateOptionalParameters(&req); err != nil {
		writeError(w, http.StatusBadRequest, "unsupported_parameter", err.Error(), id)
		return
	}
	if len(req.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "invalid_request", "messages must not be empty", id)
		return
	}
	messages := make([]tokenizer.Message, len(req.Messages))
	for i, message := range req.Messages {
		text, err := message.text()
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid_request", err.Error(), id)
			return
		}
		messages[i] = tokenizer.Message{Role: message.Role, Content: text}
	}
	enableThinking := false
	if req.EnableThinking != nil {
		enableThinking = *req.EnableThinking
	} else if value, ok := req.ChatTemplateKwargs["enable_thinking"].(bool); ok {
		enableThinking = value
	}
	prompt, err := s.tokenizer.RenderChat(messages, tokenizer.ChatOptions{
		AddGenerationPrompt: true,
		EnableThinking:      enableThinking,
	})
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error(), id)
		return
	}
	ids, err := s.tokenizer.EncodePrompt(prompt)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "tokenizer_error", err.Error(), id)
		return
	}
	if len(ids) >= s.contextSize {
		writeError(w, http.StatusBadRequest, "context_length_exceeded",
			fmt.Sprintf("prompt uses %d of %d context positions", len(ids), s.contextSize), id)
		return
	}
	maxTokens := 256
	if req.MaxCompletionTokens != nil {
		maxTokens = *req.MaxCompletionTokens
	} else if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens
	}
	if maxTokens <= 0 {
		writeError(w, http.StatusBadRequest, "invalid_request", "max_tokens must be positive", id)
		return
	}
	if maxTokens > s.contextSize-len(ids) {
		maxTokens = s.contextSize - len(ids)
	}
	temperature := 0.0
	if req.Temperature != nil {
		temperature = *req.Temperature
	}
	topP := 1.0
	if req.TopP != nil {
		topP = *req.TopP
	}
	topK := 40
	if req.TopK != nil {
		topK = *req.TopK
	}
	seed := int64(0)
	if req.Seed != nil {
		seed = *req.Seed
	}
	sampler, err := engine.NewSampler(engine.SamplerConfig{
		Temperature: float32(temperature),
		TopK:        topK,
		TopP:        float32(topP),
		Seed:        seed,
	}, s.model.VocabSize())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error(), id)
		return
	}

	var mtp *serving.MTPOptions
	if s.mtpDraft > 0 && sampler.Greedy() {
		mtp = &serving.MTPOptions{MaxDraft: s.mtpDraft}
	}
	baseReq := serving.Request{
		ID:          id,
		Prompt:      ids,
		MaxTokens:   maxTokens,
		Sampler:     sampler,
		StopTokens:  append(slices.Clone(req.StopTokenIDs), nil...),
		StopStrings: req.Stop,
		MTP:         mtp,
	}

	if req.Stream {
		s.handleChatStream(w, r, id, baseReq)
		return
	}

	result, genErr := s.manager.Generate(r.Context(), baseReq)
	if genErr != nil {
		writeAPIError(w, genErr, id)
		logRequest(id, 0, 0, genErr, result)
		return
	}
	finishReason := result.FinishReason
	if finishReason == "" {
		finishReason = "stop"
	}
	logRequest(id, result.PromptTokens, result.OutputTokens, nil, result)
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      id,
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   s.modelName,
		"choices": []any{map[string]any{
			"index":         0,
			"message":       map[string]any{"role": "assistant", "content": result.Text},
			"finish_reason": finishReason,
		}},
		"usage": map[string]any{
			"prompt_tokens":     result.PromptTokens,
			"completion_tokens": result.OutputTokens,
			"total_tokens":      result.PromptTokens + result.OutputTokens,
		},
		"yuuka": map[string]any{
			"queue_ms":      result.QueueWait.Seconds() * 1000,
			"prefill_ms":    result.PrefillTime.Seconds() * 1000,
			"ttft_ms":       result.TimeToFirst.Seconds() * 1000,
			"decode_ms":     result.DecodeTime.Seconds() * 1000,
			"sampling_ms":   result.SamplingTime.Seconds() * 1000,
			"prefix_hit":    result.PrefixCacheHit,
			"prefix_tokens": result.PrefixTokens,
			"backend":       s.backend,
		},
	})
}

// handleChatStream serves one streaming chat request using a bounded outbound
// queue and a dedicated writer goroutine. generationTask never touches the
// http.ResponseWriter: its sink only pushes deltas into the queue (respecting
// request context cancellation), and the task closes the queue on release.
// The handler joins the writer goroutine before writing terminal frames and
// before returning, so no goroutine outlives handleChat.
func (s *server) handleChatStream(w http.ResponseWriter, r *http.Request, id string, baseReq serving.Request) {
	reqCtx, cancel := context.WithCancel(r.Context())
	defer cancel()

	queue := serving.NewStreamQueue(defaultStreamQueueCapacity)
	writeTimeout := s.streamWriteTimeout
	if s.streamWriteTimeout == 0 {
		writeTimeout = 10 * time.Second
	}
	var sw streamWriter = newHTTPStreamWriter(w, writeTimeout)
	if s.newStreamWriter != nil {
		sw = s.newStreamWriter(w, writeTimeout)
	}
	if h, ok := sw.(*httpStreamWriter); ok {
		h.id = id
		h.model = s.modelName
	}

	var roleSent atomic.Bool
	writerDone := make(chan error, 1)
	go func() {
		writerDone <- pumpStreamDeltas(reqCtx, cancel, queue.Events(), queue.StartCh(), sw,
			roleSent.Load, func() { roleSent.Store(true) })
	}()

	baseReq.Sink = queue.Sink(reqCtx)
	baseReq.StreamQueue = queue
	baseReq.CollectText = false
	baseReq.Submitted = queue.Start
	result, genErr := s.manager.Generate(reqCtx, baseReq)
	// Backstop close in case Generate failed before task construction; task.Close
	// already closed it otherwise (both are idempotent).
	queue.Close(genErr)
	writeErr := <-writerDone

	if writeErr != nil {
		log.Printf("request=%s stream write error: %v", id, writeErr)
		if genErr != nil {
			logRequest(id, 0, 0, genErr, result)
		}
		return
	}
	if genErr != nil {
		logRequest(id, 0, 0, genErr, result)
		if reqCtx.Err() != nil || r.Context().Err() != nil {
			// Client disconnected or request context cancelled; nothing more to send.
			return
		}
		if roleSent.Load() {
			code, message, status := classifyError(genErr)
			if err := sw.fail(code, message, status); err != nil {
				cancel()
				sw.closeAbort()
			}
			return
		}
		writeAPIError(w, genErr, id)
		return
	}
	finishReason := result.FinishReason
	if finishReason == "" {
		finishReason = "stop"
	}
	logRequest(id, result.PromptTokens, result.OutputTokens, nil, result)
	if reqCtx.Err() == nil {
		if !roleSent.Load() {
			if err := sw.role(); err != nil {
				cancel()
				sw.closeAbort()
				return
			}
			roleSent.Store(true)
		}
		if err := sw.finish(finishReason); err != nil {
			cancel()
			sw.closeAbort()
		}
	}
}

func logRequest(id string, promptTokens, outputTokens int, err error, result *serving.Result) {
	if err != nil {
		log.Printf("request=%s error=%v", id, err)
		return
	}
	finish := "stop"
	if result != nil {
		finish = result.FinishReason
	}
	log.Printf("request=%s finish=%s prompt_tokens=%d output_tokens=%d queue=%s prefill=%s decode=%s sampling=%s prefix_hit=%v",
		id, finish, promptTokens, outputTokens,
		result.QueueWait, result.PrefillTime, result.DecodeTime, result.SamplingTime,
		result.PrefixCacheHit)
}

func writeDecodeError(w http.ResponseWriter, id string, err error) {
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		writeError(w, http.StatusRequestEntityTooLarge, "request_too_large",
			fmt.Sprintf("request body exceeds %d bytes", maxRequestBody), id)
		return
	}
	writeError(w, http.StatusBadRequest, "invalid_request", err.Error(), id)
}

func validateOptionalParameters(req *chatRequest) error {
	if req.N != nil && *req.N != 1 {
		return fmt.Errorf("n=%d is not supported; only n=1 is available", *req.N)
	}
	if req.PresencePenalty != nil && *req.PresencePenalty != 0 {
		return fmt.Errorf("presence_penalty is not supported")
	}
	if req.FrequencyPenalty != nil && *req.FrequencyPenalty != 0 {
		return fmt.Errorf("frequency_penalty is not supported")
	}
	if req.Logprobs != nil && *req.Logprobs {
		return fmt.Errorf("logprobs is not supported")
	}
	if req.TopLogprobs != nil {
		return fmt.Errorf("top_logprobs is not supported")
	}
	if len(req.ResponseFormat) > 0 {
		return fmt.Errorf("response_format is not supported")
	}
	if len(req.Tools) > 0 {
		return fmt.Errorf("tools are not supported")
	}
	if len(req.StreamOptions) > 0 {
		return fmt.Errorf("stream_options is not supported")
	}
	for key := range req.ChatTemplateKwargs {
		if key != "enable_thinking" {
			return fmt.Errorf("chat_template_kwargs key %q is not supported", key)
		}
	}
	return nil
}

// validateSchedulingLimits checks --max-queue, --request-timeout, and
// --queue-timeout. Zero is an explicit documented setting (never silently
// rewritten); negative values are rejected.
func validateSchedulingLimits(maxQueue int, requestTimeout, queueTimeout time.Duration) error {
	if maxQueue < 0 {
		return errors.New("--max-queue must not be negative (0 disables queueing beyond max-concurrency)")
	}
	if requestTimeout < 0 {
		return errors.New("--request-timeout must not be negative (0 disables the request timeout)")
	}
	if queueTimeout < 0 {
		return errors.New("--queue-timeout must not be negative (0 disables the queue timeout)")
	}
	return nil
}

func classifyError(err error) (code, message string, status int) {
	switch {
	case errors.Is(err, scheduler.ErrQueueFull):
		return "server_overloaded", "the request queue is full", http.StatusTooManyRequests
	case errors.Is(err, scheduler.ErrQueueTimeout):
		// Checked before context.DeadlineExceeded because ErrQueueTimeout wraps it.
		return "queue_timeout", "the request exceeded its queue wait timeout", http.StatusServiceUnavailable
	case errors.Is(err, scheduler.ErrClosed):
		return "server_shutting_down", "the server is shutting down and no longer admits requests", http.StatusServiceUnavailable
	case errors.Is(err, serving.ErrMTPUnsupported):
		return "unsupported_parameter", err.Error(), http.StatusBadRequest
	case errors.Is(err, serving.ErrMTPCapacity):
		return "insufficient_capacity", err.Error(), http.StatusServiceUnavailable
	case errors.Is(err, scheduler.ErrCapacity):
		return "insufficient_capacity", err.Error(), http.StatusServiceUnavailable
	case errors.Is(err, serving.ErrContextLength):
		return "context_length_exceeded", err.Error(), http.StatusBadRequest
	case errors.Is(err, context.DeadlineExceeded):
		return "request_timeout", "the request exceeded its deadline", http.StatusGatewayTimeout
	case errors.Is(err, context.Canceled):
		return "client_closed", "the client cancelled the request", 499
	default:
		return "generation_error", err.Error(), http.StatusInternalServerError
	}
}

func writeAPIError(w http.ResponseWriter, err error, id string) {
	code, message, status := classifyError(err)
	if status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable {
		w.Header().Set("Retry-After", "1")
	}
	writeError(w, status, code, message, id)
}

func writeChunk(w io.Writer, id string, created int64, model string, delta map[string]string, finish string) error {
	if delta == nil {
		delta = map[string]string{}
	}
	choice := map[string]any{"index": 0, "delta": delta}
	if finish != "" {
		choice["finish_reason"] = finish
	} else {
		choice["finish_reason"] = nil
	}
	payload := map[string]any{
		"id":      id,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   model,
		"choices": []any{choice},
	}
	data, _ := json.Marshal(payload)
	_, err := fmt.Fprintf(w, "data: %s\n\n", data)
	return err
}

func errorPayload(code, message, id string, status int) map[string]any {
	return map[string]any{
		"message":    message,
		"type":       code,
		"code":       code,
		"request_id": id,
		"retryable":  status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable,
	}
}

func writeSSEError(w io.Writer, id, code, message string, status int) error {
	payload := map[string]any{"error": errorPayload(code, message, id, status)}
	data, _ := json.Marshal(payload)
	_, err := fmt.Fprintf(w, "data: %s\n\n", data)
	return err
}

func writeError(w http.ResponseWriter, status int, code, message, id string) {
	writeJSON(w, status, map[string]any{"error": errorPayload(code, message, id, status)})
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}
