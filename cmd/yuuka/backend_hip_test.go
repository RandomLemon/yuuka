//go:build hip && linux

package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

func withCLIOutput(t *testing.T, run func() error) string {
	t.Helper()
	file, err := os.Create(filepath.Join(t.TempDir(), "stdout"))
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	stdout := os.Stdout
	os.Stdout = file
	defer func() { os.Stdout = stdout }()
	if err := run(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(file.Name())
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestQwen4HIPCommands(t *testing.T) {
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	if err := dev.Close(); err != nil {
		t.Fatal(err)
	}
	path := writeFlashNextFixture(t)
	run := func(backend string, graph bool) string {
		return withCLIOutput(t, func() error {
			return runGenerate([]string{"--model", path, "--backend", backend,
				"--graph=" + strconv.FormatBool(graph), "--prompt", "hello, how are you?",
				"--ctx", "64", "--chunk-size", "7", "--max-tokens", "5"})
		})
	}
	want := run("cpu", false)
	if strings.TrimSpace(want) == "" {
		t.Fatal("CPU fixture must generate visible text")
	}
	for _, graph := range []bool{false, true} {
		if got := run("hip", graph); got != want {
			t.Fatalf("graph=%t: HIP run output %q, want CPU output %q", graph, got, want)
		}
	}

	bench := func(backend string) string {
		return withCLIOutput(t, func() error {
			return runBench([]string{"--model", path, "--backend", backend,
				"--graph", "--prompt-tokens", "19", "--decode-tokens", "5",
				"--chunk-size", "7", "--warmup", "0", "--reps", "1"})
		})
	}
	cpu, gpu := bench("cpu"), bench("hip")
	wantFields := []string{
		"architecture: qwen4exp",
		"prompt_tokens: 19  decode_tokens: 5  reps: 1  warmup: 0",
		"prefill: p50=", "ttft: p50=", "decode: p50=",
	}
	for _, field := range wantFields {
		if !strings.Contains(cpu, field) || !strings.Contains(gpu, field) {
			t.Fatalf("missing %q from CPU or HIP benchmark output\nCPU: %s\nHIP: %s", field, cpu, gpu)
		}
	}
	if !strings.Contains(gpu, "backend: hip") {
		t.Fatalf("bench did not identify HIP: %s", gpu)
	}
}
