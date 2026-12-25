package cpu

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tensor/quant"
)

// The test oracle uses ggml through Python's standard library. The runtime and
// regular Go tests do not link ggml or depend on Python.
const ggmlRowOracle = `import ctypes as c
import sys

lib = c.CDLL(sys.argv[1])
decode = getattr(lib, sys.argv[2])
decode.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
decode.restype = None
row = c.create_string_buffer(sys.stdin.buffer.read())
out = (c.c_float * int(sys.argv[3]))()
decode(row, out, len(out))
sys.stdout.buffer.write(bytes(out))
`

func TestQwen4PackedRowsAgainstGGML(t *testing.T) {
	model := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if model == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first Qwen3.8-Flash-Next GGUF shard")
	}
	lib := os.Getenv("YUUKA_TEST_GGML_BASE")
	if lib == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Fatal(err)
		}
		lib = filepath.Join(home, "strix-llama.cpp", "build", "bin", "libggml-base.so")
	}
	r, err := gguf.Open(model)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, tc := range []struct {
		dtype tensor.DType
		name  string
	}{
		{tensor.BF16, "blk.0.hc_attn_down.weight"},
		{tensor.Q2_0, ".ffn_down_exps.weight"},
		{tensor.IQ4NL, "per_layer_token_embd.weight"},
		{tensor.IQ4NL, "blk.0.ffn_down_shexp.weight"},
		{tensor.IQ4XS, "token_embd.weight"},
		{tensor.IQ3XXS, ".ffn_gate_exps.weight"},
	} {
		t.Run(tc.dtype.String()+"/"+tc.name, func(t *testing.T) {
			var info *gguf.Tensor
			for _, candidate := range r.Tensors() {
				match := candidate.Name == tc.name
				if strings.HasPrefix(tc.name, ".") {
					match = strings.HasSuffix(candidate.Name, tc.name)
				}
				if match && candidate.DType == tc.dtype {
					info = candidate
					break
				}
			}
			if info == nil {
				t.Fatalf("missing %s tensor %q", tc.dtype, tc.name)
			}
			data, err := info.Data()
			if err != nil {
				t.Fatal(err)
			}
			cols := info.Columns()
			size, err := tc.dtype.RowBytes(cols)
			if err != nil {
				t.Fatal(err)
			}
			row := data[:size]
			got, want := make([]float32, cols), make([]float32, cols)
			if err := quant.DequantizeRow(got, tc.dtype, row); err != nil {
				t.Fatal(err)
			}
			fn := "dequantize_row_" + strings.ToLower(tc.dtype.String())
			tolerance := 1e-6
			if tc.dtype == tensor.BF16 {
				fn, tolerance = "ggml_bf16_to_fp32_row", 0
			}
			cmd := exec.Command("python3", "-c", ggmlRowOracle, lib, fn, strconv.FormatInt(cols, 10))
			cmd.Stdin = bytes.NewReader(row)
			data, err = cmd.Output()
			if err != nil {
				if exit, ok := err.(*exec.ExitError); ok {
					t.Fatalf("ggml oracle: %v: %s", err, exit.Stderr)
				}
				t.Fatal(err)
			}
			if int64(len(data)) != cols*4 {
				t.Fatalf("ggml oracle returned %d bytes, want %d", len(data), cols*4)
			}
			if _, err := binary.Decode(data, binary.LittleEndian, want); err != nil {
				t.Fatal(err)
			}
			var maxError float64
			for i, value := range got {
				diff := math.Abs(float64(value) - float64(want[i]))
				if math.IsNaN(diff) || diff > tolerance {
					t.Fatalf("%s row 0 column %d: got %g, want %g (error %g)", info.Name, i, value, want[i], diff)
				}
				maxError = max(maxError, diff)
			}
			t.Logf("%s row 0: %d values, max absolute error %g", info.Name, cols, maxError)
		})
	}
}

func TestMixedQuantIQRowsAgainstGGML(t *testing.T) {
	model := os.Getenv("YUUKA_TEST_QWEN4_MIXED_MODEL")
	if model == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MIXED_MODEL to the first shard of a mixed-quantization qwen4exp checkpoint")
	}
	shard := os.Getenv("YUUKA_TEST_QWEN4_MIXED_SHARD")
	lib := os.Getenv("YUUKA_TEST_GGML_BASE")
	if lib == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Fatal(err)
		}
		lib = filepath.Join(home, "strix-llama.cpp", "build", "bin", "libggml-base.so")
	}
	var shards []string
	if shard != "" {
		shards = append(shards, shard)
	}
	r, err := gguf.OpenWithShards(model, shards)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, tc := range []struct {
		dtype tensor.DType
		name  string
	}{
		{tensor.IQ2XS, ".ffn_down_exps.weight"},
		{tensor.IQ1M, ".ffn_gate_exps.weight"},
		{tensor.Q8_0, "per_layer_token_embd.weight"},
	} {
		t.Run(tc.dtype.String(), func(t *testing.T) {
			var info *gguf.Tensor
			for _, candidate := range r.Tensors() {
				match := candidate.Name == tc.name
				if strings.HasPrefix(tc.name, ".") {
					match = strings.HasSuffix(candidate.Name, tc.name)
				}
				if match && candidate.DType == tc.dtype {
					info = candidate
					break
				}
			}
			if info == nil {
				t.Fatalf("missing %s tensor %q", tc.dtype, tc.name)
			}
			data, err := info.Data()
			if err != nil {
				t.Fatal(err)
			}
			cols := info.Columns()
			size, err := tc.dtype.RowBytes(cols)
			if err != nil {
				t.Fatal(err)
			}
			row := data[:size]
			got, want := make([]float32, cols), make([]float32, cols)
			if err := quant.DequantizeRow(got, tc.dtype, row); err != nil {
				t.Fatal(err)
			}
			fn := "dequantize_row_" + strings.ToLower(tc.dtype.String())
			cmd := exec.Command("python3", "-c", ggmlRowOracle, lib, fn, strconv.FormatInt(cols, 10))
			cmd.Stdin = bytes.NewReader(row)
			out, err := cmd.Output()
			if err != nil {
				if exit, ok := err.(*exec.ExitError); ok {
					t.Fatalf("ggml oracle: %v: %s", err, exit.Stderr)
				}
				t.Fatal(err)
			}
			if int64(len(out)) != cols*4 {
				t.Fatalf("ggml oracle returned %d bytes, want %d", len(out), cols*4)
			}
			if _, err := binary.Decode(out, binary.LittleEndian, want); err != nil {
				t.Fatal(err)
			}
			for i, value := range got {
				if diff := math.Abs(float64(value) - float64(want[i])); math.IsNaN(diff) || diff > 1e-6 {
					t.Fatalf("%s row 0 column %d: got %g, want %g (error %g)", info.Name, i, value, want[i], diff)
				}
			}
		})
	}
}
