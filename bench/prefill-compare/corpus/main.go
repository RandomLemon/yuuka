// corpus regenerates the Qwen3.8 prefill comparison token files without HIP.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

const (
	sourceRevision     = "c95d91687c15f2ebc148a707986aac26dea20c21"
	historicalLength   = 8192
	longLength         = 16879
	contextLength      = 65536
	diverse64kHash     = "7cef83227786f1f25354a6ba5c7caf8a48e0ea9061a41ae7bccc316c54049828"
	fixedHash          = "e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30"
	diverseHash        = "2670a440755edcf5b0a2c2cb187ac2995ff177428d416646f1d2e9397f8bb417"
	diverseLongHash    = "175f1ebe5dfb195ef7d68c26825bc0e2c157d4035b8617bbe9f7d39bc75c5e05"
	historicalTextHash = "362d81a9a8e79f5bca875434a6faac0f45500e5bff23be7c02fc92465f74dd0f"
)

var historicalFiles = []string{
	"docs/architecture.md",
	"docs/kernels.md",
	"docs/gguf.md",
	"docs/serving.md",
	"docs/testing.md",
	"AGENTS.md",
}

type corpusSection struct{ question, path string }

var extensionSections = []corpusSection{
	{"How does chunking preserve the prefill result?", "engine/gpu/qwen4exp/qwen4_session_prefill.go"},
	{"Where do selected key positions come from? Follow the indexer and the attention step.", "model/qwen4exp/qsa.go"},
	{"Which part of sparse attention grows with total context, and which is bounded by the selected keys?", "docs/qwen3.8flash/prefill-optimization/p3.md"},
	{"Explain how the runtime sizes persistent state and scratch space for a longer request.", "engine/gpu/qwen4exp/qwen4_runtime.go"},
	{"Which measurements would show that fusing the hyper-connection operations also helps end-to-end prefill?", "docs/qwen3.8flash/prefill-optimization/p4.md"},
	{"Trace how prefill writes the final logits for the caller.", "engine/gpu/qwen4exp/plan_qwen4exp_prefill.go"},
}

var contextSections = []corpusSection{
	{"Which host structures and GPU buffers determine how far the context can grow?", "docs/qwen3.8flash/phase4.md"},
	{"Trace how the GGUF reader validates and maps tensor ranges without copying model weights.", "gguf/reader.go"},
	{"Explain how sliding-window and selected-key work differ at long positions, including the tail.", "docs/prefill-optimization/phase2/stage4-long-context-attention.md"},
	{"Follow page allocation, sharing and copy-on-write as a prompt extends an existing prefix.", "memory/memory.go"},
	{"Which conditions make a saved prefix usable, and when are its pages released?", "memory/prefix.go"},
	{"How does admission balance prompt work, output work and cancellation?", "scheduler/scheduler.go"},
	{"Separate recurrent, indexer and convolution state from paged keys in a request snapshot.", "engine/gpu/qwen4exp/qwen4_session.go"},
	{"Explain how the operator and KV geometry follows from the model metadata.", "model/qwen4exp/config.go"},
	{"Trace eligibility, scoring and selection of compressed keys across the GPU indexer pipeline.", "kernels/hip/attention/qsa.hip"},
	{"What bounds the largest prefill workspace, including KV and indexer allocations?", "engine/gpu/qwen4exp/qwen4_prefill.go"},
	{"Which recurrent data drives updates and which intermediate can be computed ahead?", "kernels/hip/prefill/gdn_chunk.hip"},
	{"Walk through how the host loads and accounts for dense and expert weights.", "engine/gpu/qwen4exp/qwen4_model.go"},
	{"Describe the data movement between hyper-connection normalization and projection stages.", "kernels/hip/ops/hc.hip"},
	{"Which timings isolate state snapshot overhead from the first-token critical path?", "docs/prefill-optimization/phase2/stage5ab-snapshot-critical-path.md"},
	{"How do the prefill convolution and prepared recurrence preserve state across a boundary?", "kernels/hip/prefill/prefill.hip"},
	{"Where do tensor shapes and dtypes get validated before execution starts?", "model/qwen4exp/load.go"},
	{"What hardware observations qualify comparisons of different memory access patterns?", "docs/hardware.md"},
}

func main() {
	model := flag.String("model", "", "path to the first shard of the comparison GGUF")
	output := flag.String("output-dir", "", "directory for the generated int32 token files")
	chats := flag.Bool("chats", false, "generate the two complete long chat inputs")
	flag.Parse()
	if *model == "" || *output == "" || flag.NArg() != 0 {
		flag.Usage()
		os.Exit(2)
	}
	if err := generate(*model, *output, *chats); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func generate(model, output string, chats bool) (retErr error) {
	reader, err := gguf.Open(model)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, reader.Close()) }()
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		return err
	}
	if chats {
		return generateChats(tok, output)
	}
	historicalText, extensionText, err := readCorpora()
	if err != nil {
		return err
	}
	if err := verifyHash("historical text", []byte(historicalText), historicalTextHash); err != nil {
		return err
	}
	fixed, err := encodePrefix(tok, strings.Repeat("The quick brown fox jumps over the lazy dog. ", historicalLength), historicalLength)
	if err != nil {
		return fmt.Errorf("encode fixed corpus: %w", err)
	}
	if err := verifyHash("fixed IDs", fixed, fixedHash); err != nil {
		return err
	}
	diverse, err := encodePrefix(tok, historicalText, historicalLength)
	if err != nil {
		return fmt.Errorf("encode historical diverse corpus: %w", err)
	}
	if err := verifyHash("historical diverse IDs", diverse, diverseHash); err != nil {
		return err
	}
	// Encode the appended material independently, preserving all historical IDs.
	extension, err := encodePrefix(tok, extensionText, longLength-historicalLength)
	if err != nil {
		return fmt.Errorf("encode diverse extension: %w", err)
	}
	diverseLong := append(diverse, extension...)
	if err := verifyHash("long diverse IDs", diverseLong, diverseLongHash); err != nil {
		return err
	}

	contextText, err := readSections(contextSections)
	if err != nil {
		return err
	}
	// Encode the second extension independently to preserve all 16879 IDs.
	contextExtension, err := encodePrefix(tok, contextText, contextLength-longLength)
	if err != nil {
		return fmt.Errorf("encode 64k diverse extension: %w", err)
	}
	diverse64k := append(diverseLong, contextExtension...)
	if err := verifyHash("64k diverse IDs", diverse64k, diverse64kHash); err != nil {
		return err
	}

	if err := os.MkdirAll(output, 0o755); err != nil {
		return err
	}
	for _, file := range []struct {
		name string
		data []byte
	}{
		{"prompt.i32", fixed},
		{"diverse.i32", diverse},
		{"diverse-long.i32", diverseLong},
		{"diverse-64k.i32", diverse64k},
	} {
		path := filepath.Join(output, file.name)
		if err := os.WriteFile(path, file.data, 0o644); err != nil {
			return err
		}
		fmt.Printf("%x  %s\n", sha256.Sum256(file.data), path)
	}
	return nil
}

func readCorpora() (string, string, error) {
	historical := make([]string, 0, len(historicalFiles))
	for _, path := range historicalFiles {
		contents, err := readBlob(sourceRevision, path)
		if err != nil {
			return "", "", err
		}
		historical = append(historical, string(contents))
	}
	extension, err := readSections(extensionSections)
	if err != nil {
		return "", "", err
	}
	return strings.Join(historical, "\n"), extension, nil
}

func readSections(sections []corpusSection) (string, error) {
	var text strings.Builder
	for _, section := range sections {
		contents, err := readBlob(sourceRevision, section.path)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&text, "\n\nQuestion: %s\n\nReference: %s\n\n", section.question, section.path)
		text.Write(contents)
	}
	return text.String(), nil
}

func readBlob(revision, path string) ([]byte, error) {
	name := revision + ":" + path
	cmd := exec.Command("git", "cat-file", "blob", name)
	cmd.Stderr = os.Stderr
	contents, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("read corpus source %s: %w", name, err)
	}
	return contents, nil
}

func encodePrefix(tok *tokenizer.Tokenizer, text string, length int) ([]byte, error) {
	ids, err := tok.Encode(text)
	if err != nil {
		return nil, err
	}
	if len(ids) < length {
		return nil, fmt.Errorf("encoded %d tokens, need %d", len(ids), length)
	}
	data := make([]byte, 4*length)
	_, err = binary.Encode(data, binary.LittleEndian, ids[:length])
	return data, err
}

func verifyHash(label string, data []byte, expected string) error {
	if got := fmt.Sprintf("%x", sha256.Sum256(data)); got != expected {
		return fmt.Errorf("%s SHA-256 mismatch: got %s, want %s", label, got, expected)
	}
	return nil
}
