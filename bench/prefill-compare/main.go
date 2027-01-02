//go:build hip && linux

// prefill-compare measures HIP prefill and an optional sequential one-token
// decode through the final host logit rows.
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"strings"
	"time"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	gpuqwen35 "github.com/yuuka-ai/yuuka/engine/gpu/qwen35"
	gpuqwen4 "github.com/yuuka-ai/yuuka/engine/gpu/qwen4exp"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

type config struct {
	model, tokens, logits, kvType                        string
	prompt, chunk, warmups, repetitions                  int
	decode, greedySteps                                  int
	maxPrompt, maxDecode                                 int
	writeTokens, forceTiled, hcNormBF16                  bool
	packedHCDown, noPackedHCDown                         bool
	prefillExact, disableDenseF16, disableHCQ8           bool
	denseTile, denseThreads                              int
	noPairFusion                                         bool
	disableReduceCombine, disableMoEOutF16, qsaSingleRow bool
	disableSSMConv, disableTailFast                      bool
	graph, decodeGreedy, decodeOnce                      bool
	serve                                                bool
}

func main() {
	var cfg config
	flag.StringVar(&cfg.model, "model", "", "GGUF model path")
	flag.StringVar(&cfg.tokens, "tokens", "", "little-endian int32 token file")
	flag.StringVar(&cfg.logits, "logits", "", "write final logits as little-endian float32")
	flag.IntVar(&cfg.prompt, "prompt", 8192, "number of input tokens")
	flag.IntVar(&cfg.chunk, "chunk", 512, "maximum prefill rows")
	flag.IntVar(&cfg.warmups, "warmup", 2, "untimed repetitions")
	flag.IntVar(&cfg.repetitions, "reps", 5, "timed repetitions")
	flag.IntVar(&cfg.decode, "decode", 0, "continuation tokens decoded one at a time after prefill")
	flag.IntVar(&cfg.greedySteps, "greedy-steps", 0, "report this many decode top-1 tokens after the prefill top-1")
	flag.BoolVar(&cfg.writeTokens, "write-tokens", false, "tokenize the fixed benchmark prompt into the token file")
	flag.StringVar(&cfg.kvType, "kv-type", "f16", "KV storage format: f32, f16, or q8_0")
	flag.BoolVar(&cfg.graph, "graph", false, "replay the HIP decode graph")
	flag.BoolVar(&cfg.decodeGreedy, "decode-greedy", false, "sample decode inputs by argmax instead of reading them from the token file")
	flag.BoolVar(&cfg.decodeOnce, "decode-once", false, "run the decode continuation only on the final timed repetition")
	flag.BoolVar(&cfg.serve, "serve", false, "load the model once and serve line-delimited benchmark requests from stdin")
	flag.IntVar(&cfg.maxPrompt, "max-prompt", 8192, "maximum prompt length in -serve mode")
	flag.IntVar(&cfg.maxDecode, "max-decode", 64, "maximum decode length in -serve mode")
	flag.BoolVar(&cfg.forceTiled, "tiled-attention", false, "force the tiled paged attention reference")
	flag.BoolVar(&cfg.hcNormBF16, "hc-norm-bf16", false, "read the hyper-connection norm from the BF16 buffer")
	flag.BoolVar(&cfg.packedHCDown, "packed-hc-down", false, "require packed BF16 HC down weights for qwen4exp HIP prefill")
	flag.BoolVar(&cfg.noPackedHCDown, "no-packed-hc-down", false, "use the original HC down weights for qwen4exp HIP prefill")
	flag.BoolVar(&cfg.prefillExact, "prefill-exact", false, "keep the tier-1 bitwise qwen4exp prefill route")
	flag.BoolVar(&cfg.disableDenseF16, "disable-dense-f16", false, "keep the int8/rocBLAS qwen4exp dense routes instead of the wide F16 route")
	flag.IntVar(&cfg.denseTile, "dense-tile", 0, "override the wide F16 dense channel tile (0, 128, or 256)")
	flag.IntVar(&cfg.denseThreads, "dense-threads", 0, "override the wide F16 dense wave layout (0, 256, or 512)")
	flag.BoolVar(&cfg.disableHCQ8, "disable-hc-q8", false, "keep the split hyper-connection up projection and read-mix instead of the fused Q8_0 route")
	flag.BoolVar(&cfg.noPairFusion, "no-pair-fusion", false, "keep the separate qwen4exp beta/alpha projections instead of the paired launch")
	flag.BoolVar(&cfg.disableReduceCombine, "disable-reduce-combine", false, "keep the qwen4exp routed-expert reduce, residual update, and next-mixer norm/quantize as three passes")
	flag.BoolVar(&cfg.disableMoEOutF16, "no-moe-out-f16", false, "keep the qwen4exp routed-expert down rows as FP32 for the fused reduce")
	flag.BoolVar(&cfg.qsaSingleRow, "qsa-single-row", false, "keep the single-row sparse QSA tile instead of the four-query packed tile")
	flag.BoolVar(&cfg.disableSSMConv, "disable-ssm-conv", false, "keep the standalone four-tap convolution instead of fusing it into the wide F16 input projection")
	flag.BoolVar(&cfg.disableTailFast, "no-prefill-tail-fast", false, "keep the tier-1 route for a 16..127-row final tail after a fast chunk")
	flag.Parse()
	if err := run(cfg); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(cfg config) (runErr error) {
	if cfg.model == "" || cfg.chunk <= 0 || cfg.chunk > 4096 || cfg.greedySteps < 0 || cfg.greedySteps > 64 {
		return errors.New("invalid benchmark arguments")
	}
	if cfg.packedHCDown && cfg.noPackedHCDown {
		return errors.New("-packed-hc-down and -no-packed-hc-down are mutually exclusive")
	}
	if cfg.serve {
		if cfg.writeTokens || cfg.maxPrompt <= 0 || cfg.maxPrompt > math.MaxInt32-64 ||
			cfg.maxDecode < 0 || cfg.maxDecode > math.MaxInt32-cfg.maxPrompt {
			return errors.New("invalid -serve benchmark arguments")
		}
	} else {
		if cfg.tokens == "" || cfg.prompt <= 0 || cfg.prompt > math.MaxInt32-64 ||
			cfg.decode < 0 || cfg.decode > math.MaxInt32-cfg.prompt ||
			cfg.warmups < 0 || cfg.repetitions <= 0 ||
			((cfg.decodeGreedy || cfg.decodeOnce) && cfg.decode == 0) {
			return errors.New("invalid benchmark arguments")
		}
	}
	reader, err := gguf.Open(cfg.model)
	if err != nil {
		return err
	}
	defer func() { runErr = errors.Join(runErr, reader.Close()) }()
	if cfg.writeTokens {
		tok, err := tokenizer.NewFromGGUF(reader)
		if err != nil {
			return err
		}
		tokens, err := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", cfg.prompt))
		if err != nil {
			return err
		}
		if len(tokens) < cfg.prompt {
			return fmt.Errorf("fixed prompt has %d tokens, need %d", len(tokens), cfg.prompt)
		}
		return writeBinary(cfg.tokens, tokens[:cfg.prompt])
	}
	var singleTokens []int32
	if !cfg.serve {
		singleTokens, err = loadTokenPrefix(cfg.tokens, cfg.prompt, cfg.decode, cfg.decodeGreedy)
		if err != nil {
			return err
		}
	}
	arch, err := reader.String("general.architecture")
	if err != nil {
		return err
	}
	const blockSize = 16
	maxPrompt := cfg.prompt
	maxDecode := cfg.decode
	initChunk := min(cfg.chunk, cfg.prompt)
	if cfg.serve {
		maxPrompt = cfg.maxPrompt
		maxDecode = cfg.maxDecode
		initChunk = min(cfg.chunk, cfg.maxPrompt)
	}
	capacity := maxPrompt + max(64, maxDecode, cfg.greedySteps)
	format, err := memory.ParseKVFormat(cfg.kvType)
	if err != nil {
		return err
	}
	opts := core.Options{
		Blocks: (capacity + blockSize - 1) / blockSize, BlockSize: blockSize,
		PrefillChunk: initChunk, KVType: format.DType(), KVTypeSet: true,
		EnableGraph: cfg.graph, GraphMinSteps: 1, NoPairFusion: cfg.noPairFusion,
	}
	qwen35Opts := gpuqwen35.Qwen35Options{ForceTiledAttention: cfg.forceTiled}
	qwen4Opts := gpuqwen4.Qwen4ExpOptions{
		PackedHCDown: cfg.packedHCDown, DisablePackedHCDown: cfg.noPackedHCDown,
		PrefillFastNumerics: !cfg.prefillExact, Tuning: gpuqwen4.Qwen4TuningOptions{Prefill: gpuqwen4.PrefillTuning{DisableDenseF16: cfg.disableDenseF16, DenseTile: cfg.denseTile, DenseThreads: cfg.denseThreads, DisableSSMConv: cfg.disableSSMConv, DisableTailFast: cfg.disableTailFast}, MoE: gpuqwen4.MoETuning{DisableMoEOutF16: cfg.disableMoEOutF16}, HC: gpuqwen4.HCTuning{NormBF16: cfg.hcNormBF16, DisableQ8: cfg.disableHCQ8, DisableReduceCombine: cfg.disableReduceCombine}, Attention: gpuqwen4.AttentionTuning{DisablePacked: cfg.qsaSingleRow}},
	}
	sessionOpts := core.SessionOptions{Capacity: capacity, EnableGraph: cfg.graph, GraphMinSteps: 1}
	var alloc *memory.Allocator
	var vocab int
	var newSession func(*memory.Table) (comparisonSession, error)
	var setPrefillChunk func(int) error
	switch arch {
	case qwen4exp.Architecture:
		if cfg.forceTiled {
			return errors.New("qwen4exp uses sparse attention and does not support -tiled-attention")
		}
		model, err := qwen4exp.Load(reader)
		if err != nil {
			return err
		}
		vocab = int(model.Config.VocabSize)
		loadStart := time.Now()
		device, err := gpuqwen4.OpenQwen4(model, opts, qwen4Opts)
		if err != nil {
			return err
		}
		defer func() { runErr = errors.Join(runErr, device.Close()) }()
		usage := device.MemoryUsage()
		fmt.Fprintf(os.Stderr, "qwen4_model_load_ms=%.3f packed_hc_down_bytes=%d total_device_bytes=%d\n",
			float64(time.Since(loadStart))/float64(time.Millisecond), usage.PackedHCDownBytes, usage.TotalDeviceBytes)
		alloc = device.Allocator()
		setPrefillChunk = device.SetPrefillChunk
		newSession = func(table *memory.Table) (comparisonSession, error) {
			return device.NewSession(table, 0, nil, sessionOpts)
		}
	default:
		if cfg.packedHCDown {
			return errors.New("-packed-hc-down requires the qwen4exp model architecture")
		}
		model, err := qwen35.Load(reader)
		if err != nil {
			return err
		}
		vocab = model.Config.VocabSize
		device, err := gpuqwen35.Open(model, opts, qwen35Opts)
		if err != nil {
			return err
		}
		defer func() { runErr = errors.Join(runErr, device.Close()) }()
		alloc = device.Allocator()
		setPrefillChunk = device.SetPrefillChunk
		newSession = func(table *memory.Table) (comparisonSession, error) {
			return device.NewSession(table, 0, nil, sessionOpts)
		}
	}
	table := memory.NewTable(alloc)
	defer func() { runErr = errors.Join(runErr, table.Release()) }()
	if err := table.Cover(capacity); err != nil {
		return err
	}
	session, err := newSession(table)
	if err != nil {
		return err
	}
	defer func() { runErr = errors.Join(runErr, session.Close()) }()

	enc := json.NewEncoder(os.Stdout)
	if !cfg.serve {
		req := serveRequest{
			tokens:       cfg.tokens,
			prompt:       cfg.prompt,
			chunk:        initChunk,
			warmups:      cfg.warmups,
			repetitions:  cfg.repetitions,
			decode:       cfg.decode,
			decodeGreedy: cfg.decodeGreedy,
			decodeOnce:   cfg.decodeOnce,
			logits:       cfg.logits,
		}
		return measureRequest(session, setPrefillChunk, vocab, singleTokens, req, cfg.greedySteps, cfg.graph, enc)
	}

	scanner := bufio.NewScanner(os.Stdin)
	for lineNo := 1; scanner.Scan(); lineNo++ {
		req, ok, err := parseServeRequest(scanner.Text(), cfg.maxPrompt, cfg.chunk, cfg.maxDecode)
		if err != nil {
			return fmt.Errorf("stdin line %d: %w", lineNo, err)
		}
		if !ok {
			continue
		}
		tokens, err := loadTokenPrefix(req.tokens, req.prompt, req.decode, req.decodeGreedy)
		if err != nil {
			return fmt.Errorf("stdin line %d: %w", lineNo, err)
		}
		if err := measureRequest(session, setPrefillChunk, vocab, tokens, req, cfg.greedySteps, cfg.graph, enc); err != nil {
			return fmt.Errorf("stdin line %d: %w", lineNo, err)
		}
	}
	return scanner.Err()
}

func measureRequest(
	session comparisonSession,
	setPrefillChunk func(int) error,
	vocab int,
	tokens []int32,
	req serveRequest,
	greedySteps int,
	wantGraph bool,
	enc *json.Encoder,
) error {
	if err := validateTokens(tokens, vocab); err != nil {
		return err
	}
	if err := setPrefillChunk(req.chunk); err != nil {
		return err
	}
	var logits []float32
	samples := make([]int64, 0, req.repetitions)
	decodeSamples := make([]int64, 0, req.repetitions)
	ttftSamples := make([]int64, 0, req.repetitions)
	var decodeIDs []int32
	if req.decodeGreedy {
		decodeIDs = make([]int32, req.decode)
	}
	for i := -req.warmups; i < req.repetitions; i++ {
		if err := session.Reset(); err != nil {
			return err
		}
		start := time.Now()
		var err error
		logits, err = session.Prefill(tokens[:req.prompt], true)
		elapsed := time.Since(start)
		if err != nil {
			return err
		}
		if i >= 0 {
			samples = append(samples, elapsed.Nanoseconds())
		}
		runDecode := req.decode > 0 && (!req.decodeOnce || i == req.repetitions-1)
		if runDecode {
			var next int
			if req.decodeGreedy {
				next, err = logitTop(logits)
				if err != nil {
					return err
				}
				if i >= 0 {
					ttftSamples = append(ttftSamples, time.Since(start).Nanoseconds())
				}
			}
			decodeStart := time.Now()
			for j := range req.decode {
				var token int32
				if req.decodeGreedy {
					if j > 0 {
						next, err = logitTop(logits)
						if err != nil {
							return err
						}
					}
					token = int32(next)
					decodeIDs[j] = token
				} else {
					token = tokens[req.prompt+j]
				}
				logits, err = session.Decode(token)
				if err != nil {
					return fmt.Errorf("decode token %d: %w", j, err)
				}
			}
			decodeElapsed := time.Since(decodeStart)
			if logits == nil {
				return fmt.Errorf("decode token %d: missing host logits", req.decode-1)
			}
			if i >= 0 {
				decodeSamples = append(decodeSamples, decodeElapsed.Nanoseconds())
			}
		}
	}
	if len(logits) != vocab {
		return fmt.Errorf("final host logits row has %d values, want %d", len(logits), vocab)
	}
	top, err := logitTop(logits)
	if err != nil {
		return err
	}
	if req.logits != "" {
		if err := writeBinary(req.logits, logits); err != nil {
			return err
		}
	}
	var greedy []int
	if greedySteps > 0 {
		greedy = append(greedy, top)
		for range greedySteps {
			logits, err = session.Decode(int32(greedy[len(greedy)-1]))
			if err != nil {
				return err
			}
			token, err := logitTop(logits)
			if err != nil {
				return err
			}
			greedy = append(greedy, token)
		}
	}
	if wantGraph && !session.GraphActive() {
		return errors.New("the requested decode graph did not activate")
	}
	return enc.Encode(struct {
		Prompt          int     `json:"prompt"`
		Chunk           int     `json:"chunk"`
		Warmups         int     `json:"warmup"`
		Top             int     `json:"top1"`
		SamplesNS       []int64 `json:"samples_ns"`
		Decode          int     `json:"decode,omitempty"`
		DecodeSamplesNS []int64 `json:"decode_samples_ns,omitempty"`
		Greedy          []int   `json:"greedy,omitempty"`
		TTFTSamplesNS   []int64 `json:"ttft_samples_ns,omitempty"`
		DecodeIDs       []int32 `json:"decode_ids,omitempty"`
		Graph           bool    `json:"graph,omitempty"`
	}{req.prompt, req.chunk, req.warmups, top, samples, req.decode, decodeSamples, greedy,
		ttftSamples, decodeIDs, session.GraphActive()})
}

type comparisonSession interface {
	Prefill([]int32, bool) ([]float32, error)
	Decode(int32) ([]float32, error)
	Reset() error
	GraphActive() bool
	Close() error
}

func validateTokens(tokens []int32, vocab int) error {
	for i, token := range tokens {
		if token < 0 || int(token) >= vocab {
			return fmt.Errorf("token %d at index %d is outside model vocabulary", token, i)
		}
	}
	return nil
}

func logitTop(logits []float32) (int, error) {
	top := 0
	for i, value := range logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return 0, fmt.Errorf("nonfinite logit at position %d", i)
		}
		if value > logits[top] {
			top = i
		}
	}
	return top, nil
}

func writeBinary(path string, data any) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(binary.Write(file, binary.LittleEndian, data), file.Close())
}
