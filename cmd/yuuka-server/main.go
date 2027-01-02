// Command yuuka-server exposes a loaded GGUF model through an
// OpenAI-compatible chat completions endpoint backed by the continuous
// scheduler, paged KV cache, prefix cache, and optional HIP Graph replay.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"github.com/yuuka-ai/yuuka/internal/prefill"
	"io"
	"log"
	"net/http"
	"net/http/pprof"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/yuuka-ai/yuuka/backend/npu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/internal/httpserver"
	"github.com/yuuka-ai/yuuka/internal/modelload"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/serving"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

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
	prefillChunk := flag.Int("prefill-chunk", prefill.DefaultChunk, "prompt tokens processed per prefill opportunity (0 selects the shared recommended default)")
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
	prefixStateMB := flag.Int("prefix-state-mb", 0, "maximum cached prefix snapshot state and logits in MiB (0 = unlimited)")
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
	if *prefixStateMB < 0 {
		log.Fatal("--prefix-state-mb must not be negative")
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
			// Resolve the measured geometry from the device the backend will
			// open instead of assuming the reference part.
			deviceArch, err := modelload.HIPDeviceArchitecture()
			if err != nil {
				log.Fatal(err)
			}
			arch = deviceArch
		}
		var cfg *qwen35.Config
		if model.Qwen35 != nil {
			cfg = model.Qwen35.Config
		}
		prefillChunkRows = modelload.RecommendedPrefillChunk(arch, cfg,
			modelload.QuantizationLabel(reader), kvFormat, 0, prefill.DefaultChunk)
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
		PrefixStateBytes:         int64(*prefixStateMB) << 20,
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

	srv, err := httpserver.New(httpserver.Config{
		Manager:            manager,
		Tokenizer:          tok,
		ModelArch:          model.Arch,
		ModelName:          *modelName,
		MTPDraft:           *mtpDraft,
		Started:            time.Now(),
		StreamWriteTimeout: *streamWriteTimeout,
	})
	if err != nil {
		if closeErr := closeManagerWithBudget(manager, *shutdownTimeout); closeErr != nil {
			log.Printf("manager close after startup error: %v", closeErr)
		}
		log.Fatal(err)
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
	httpServer := newHTTPServer(*addr, srv.Routes(), httpOpts)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	log.Printf("effective config: %+v", srv.EffectiveConfigSummary())
	log.Printf("yuuka-server listening on %s model=%s backend=%s context=%d blocks=%d block_size=%d concurrency=%d prefix_cache=%v prefix_state_mb=%d graph=%v mtp_draft=%d mtp_checkpoint_mb=%d",
		*addr, *modelPath, *backendName, *contextSize, *kvBlocks, *blockSize,
		*concurrency, *prefixCache, *prefixStateMB, *graph, *mtpDraft, *mtpCheckpointMB)
	serveErr := make(chan error, 1)
	go func() { serveErr <- httpServer.ListenAndServe() }()
	var exitErr error
	select {
	case <-ctx.Done():
		if err := shutdownProcess(httpServer, serveErr, manager, *shutdownTimeout); err != nil {
			exitErr = err
		}
	case err := <-serveErr:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			exitErr = fmt.Errorf("http serve: %w", err)
		}
		_ = httpServer.Close()
		if closeErr := closeManagerWithBudget(manager, *shutdownTimeout); closeErr != nil {
			exitErr = errors.Join(exitErr, fmt.Errorf("manager close: %w", closeErr))
		}
	}
	if pprofServer != nil {
		_ = pprofServer.Close()
	}
	if exitErr != nil {
		log.Printf("server shutdown completed with errors: %v", exitErr)
		os.Exit(1)
	}
}

// shutdownProcess drains the HTTP server and manager, then closes the manager,
// under one shared total budget. A budget expiry or teardown error is returned
// so the caller exits non-zero instead of falling back silently.
func shutdownProcess(httpServer *http.Server, serveErr <-chan error, manager *serving.Manager, budget time.Duration) error {
	if budget <= 0 {
		budget = 15 * time.Second
	}
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()
	var errs []error
	if err := shutdownServersContext(ctx, httpServer, serveErr, manager); err != nil {
		errs = append(errs, err)
	}
	if err := manager.CloseContext(ctx); err != nil {
		errs = append(errs, fmt.Errorf("manager close: %w", err))
	}
	return errors.Join(errs...)
}

func closeManagerWithBudget(manager *serving.Manager, budget time.Duration) error {
	if budget <= 0 {
		budget = 15 * time.Second
	}
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()
	return manager.CloseContext(ctx)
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
	return shutdownServersContext(totalCtx, httpServer, serveErr, manager)
}

func shutdownServersContext(totalCtx context.Context, httpServer *http.Server, serveErr <-chan error, manager *serving.Manager) error {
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

	serveDeadline := time.NewTimer(2 * time.Second)
	defer serveDeadline.Stop()
	select {
	case serr := <-serveErr:
		if serr != nil && !errors.Is(serr, http.ErrServerClosed) {
			errs = append(errs, fmt.Errorf("http serve: %w", serr))
		}
	case <-serveDeadline.C:
		errs = append(errs, errors.New("http serve loop did not exit after Close"))
	case <-totalCtx.Done():
		errs = append(errs, fmt.Errorf("http serve loop did not exit before shutdown budget: %w", totalCtx.Err()))
	}
	return errors.Join(errs...)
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
