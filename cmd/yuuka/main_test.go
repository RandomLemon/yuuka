package main

import (
	"encoding/binary"
	"flag"
	"math"
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func TestCLIChunkSizeSelection(t *testing.T) {
	reference := qwen35.Config{
		Architecture: qwen35.Architecture,
		BlockCount:   32,
		HiddenSize:   2560,
		FFNSize:      9216,
		HeadCount:    16,
		KVHeadCount:  4,
		HeadDim:      256,
	}
	t.Run("prompt and explicit flags", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			prompt int
			args   []string
			want   int
		}{
			{name: "below band", prompt: 1023, want: 512},
			{name: "start of band", prompt: 1024, want: 1024},
			{name: "boundary tail", prompt: 1025, want: 1024},
			{name: "end of band", prompt: 8192, want: 1024},
			{name: "above band", prompt: 8193, want: 512},
			{name: "explicit baseline", prompt: 2049, args: []string{"--chunk-size", "512"}, want: 512},
			{name: "explicit candidate", prompt: 530, args: []string{"--chunk-size", "1024"}, want: 1024},
			{name: "explicit larger", prompt: 2049, args: []string{"--chunk-size", "2048"}, want: 2048},
			{name: "explicit invalid", prompt: 2049, args: []string{"--chunk-size", "0"}, want: 0},
		} {
			t.Run(tc.name, func(t *testing.T) {
				fs := flag.NewFlagSet(tc.name, flag.ContinueOnError)
				chunkSize := fs.Int("chunk-size", defaultChunkSize, "")
				if err := fs.Parse(tc.args); err != nil {
					t.Fatal(err)
				}
				option := prefillChunkOption(fs, *chunkSize, tc.prompt)
				if got := option.resolve("gfx1151:sramecc-:xnack-", &reference, "Q4_K_M", qwen35.KVF16); got != tc.want {
					t.Fatalf("selected chunk %d, want %d", got, tc.want)
				}
			})
		}
	})
	other := reference
	other.HiddenSize = 4096
	option := chunkSizeOption{rows: defaultChunkSize, promptTokens: 2049}
	for _, tc := range []struct {
		name, arch, quantization string
		cfg                      *qwen35.Config
		kv                       qwen35.KVFormat
	}{
		{"F32 KV", "gfx1151", "Q4_K_M", &reference, qwen35.KVF32},
		{"Q8_0 KV", "gfx1151", "Q4_K_M", &reference, qwen35.KVQ8_0},
		{"other GPU", "gfx1100", "Q4_K_M", &reference, qwen35.KVF16},
		{"other quantization", "gfx1151", "Q6_K", &reference, qwen35.KVF16},
		{"other model geometry", "gfx1151", "Q4_K_M", &other, qwen35.KVF16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := option.resolve(tc.arch, tc.cfg, tc.quantization, tc.kv); got != defaultChunkSize {
				t.Fatalf("selected chunk %d, want %d", got, defaultChunkSize)
			}
		})
	}
}

func TestCPUEngineAcceptsKVFormatForQwen35(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-qwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := loadWithShards(path, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	runner, err := loaded.cpuEngine(16, nil, qwen35.KVQ8_0)
	if err != nil {
		t.Fatal(err)
	}
	if err := runner.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestCPUEngineLoadsQwen35MoE(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-qwen35moe.gguf")
	if err := fixture.WriteTinyQwen35MoE(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := loadWithShards(path, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	if loaded.qwen == nil || !loaded.qwen.Config.IsMoE() {
		t.Fatal("qwen35moe fixture did not load as a MoE model")
	}
	runner, err := loaded.cpuEngine(16, nil, qwen35.KVQ8_0)
	if err != nil {
		t.Fatal(err)
	}
	if err := runner.Close(); err != nil {
		t.Fatal(err)
	}
}

func writeFlashNextFixture(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny-qwen4exp.gguf")
	if err := fixture.WriteTinyQwen4Exp4Layer(path); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestQwen4CPUCommands(t *testing.T) {
	path := writeFlashNextFixture(t)
	if err := runGenerate([]string{"--model", path, "--prompt", "hi", "--ctx", "32",
		"--max-tokens", "2", "--kv-type", "q8_0"}); err != nil {
		t.Fatal(err)
	}
	if err := runBench([]string{"--model", path, "--ctx", "32", "--prompt-tokens", "4",
		"--decode-tokens", "2", "--reps", "1", "--warmup", "0", "--speculative"}); err != nil {
		t.Fatal(err)
	}
}

func TestQwen4StopsOnBothIDs(t *testing.T) {
	l, err := loadWithShards(writeFlashNextFixture(t), nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := l.Close(); err != nil {
			t.Error(err)
		}
	})
	runner, err := l.cpuEngine(16, nil, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
	})
	prompt := []int32{1, 2, 3}
	for _, stop := range []int32{l.tokenizer.EOSToken(), int32(l.qwen4.Config.PLE.EOSTokenID)} {
		// Construct a head with one positive logit at the requested stop.
		h, v := l.qwen4.Config.HiddenSize, l.qwen4.Config.VocabSize
		data := make([]byte, 4*h*v)
		firstWeight := data[int64(stop)*h*4:]
		binary.LittleEndian.PutUint32(firstWeight, math.Float32bits(1))
		l.qwen4.Output = tensor.Matrix{Rows: v, Cols: h, DType: tensor.F32, Data: data}
		if err := runner.Runtime.Reset(); err != nil {
			t.Fatal(err)
		}
		logits, err := runner.Runtime.Forward(prompt)
		if err != nil {
			t.Fatal(err)
		}
		if logits[stop] == 0 {
			t.Fatal("the fixture must produce a nonzero stop logit")
		}
		if logits[stop] < 0 {
			binary.LittleEndian.PutUint32(firstWeight, math.Float32bits(-1))
		}
		for _, ignore := range []bool{false, true} {
			result, err := runner.Generate(t.Context(), prompt,
				l.generationOptions(engine.GenerateOptions{MaxTokens: 1, IgnoreEOS: ignore}))
			if err != nil {
				t.Fatal(err)
			}
			if ignore {
				if len(result.Tokens) != 1 || result.Tokens[0] != stop || result.FinishReason != "length" {
					t.Fatalf("ignoring stop %d produced %+v", stop, result)
				}
			} else if len(result.Tokens) != 0 || result.FinishReason != "stop" {
				t.Fatalf("stop %d produced %+v", stop, result)
			}
		}
	}
}
