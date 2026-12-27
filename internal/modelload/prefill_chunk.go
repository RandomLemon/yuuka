// Package modelload holds pure-Go shared model loading and geometry helpers
// used by both the yuuka CLI and yuuka-server.
package modelload

import (
	"fmt"
	"strings"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

// DefaultPrefillChunk is the shared default prefill chunk size (512 tokens).
const DefaultPrefillChunk = 512

// QuantizationLabel maps GGUF general.file_type to the quantization label used
// by prefill chunk heuristics ("unknown" when absent or unreadable).
func QuantizationLabel(reader *gguf.Reader) string {
	value, ok := reader.MetadataValue("general.file_type")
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

// RecommendedPrefillChunk returns the measured prefill chunk recommendation
// shared by CLI and server. The measured 1024-row heuristic applies on gfx1151
// for the Qwen3.5 Q4_K_M F16-KV geometry at prompt lengths 1024..8192; otherwise
// it returns fallback (or DefaultPrefillChunk when fallback <= 0).
func RecommendedPrefillChunk(arch string, cfg *qwen35.Config, quantization string, format qwen35.KVFormat,
	promptTokens, fallback int) int {
	if fallback <= 0 {
		fallback = DefaultPrefillChunk
	}
	if cfg == nil {
		return fallback
	}
	baseArch, _, _ := strings.Cut(arch, ":")
	if baseArch == "gfx1151" && format == qwen35.KVF16 &&
		cfg.Architecture == qwen35.Architecture && cfg.BlockCount == 32 &&
		cfg.HiddenSize == 2560 && cfg.FFNSize == 9216 && quantization == "Q4_K_M" &&
		cfg.HeadCount == 16 && cfg.KVHeadCount == 4 && cfg.HeadDim == 256 &&
		promptTokens >= 1024 && promptTokens <= 8192 {
		return 1024
	}
	return fallback
}

// RecommendedQwen4ExpPrefillChunk returns the measured prefill chunk for the
// qwen4exp architecture. On gfx1151 a 2048-row submission is faster than the
// 512-row default at every prompt length that reaches it: 11.8 % at 2048 tokens
// and 11.0 % at 8192 tokens on the Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS checkpoint,
// measured with the protocol in docs/benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md.
// The recommendation is therefore 2048 from 1024 prompt tokens upward.
//
// Below 1024 tokens the returned value only sets the workspace size, because a
// submission is min(chunk, remaining prompt); the fallback is kept there so a
// short prompt does not reserve a 2048-row workspace. A caller that does not
// know the prompt length passes 0 and keeps the fallback: the server resolves
// its chunk before any request arrives, so it keeps 512 until a serving
// measurement justifies a different default.
func RecommendedQwen4ExpPrefillChunk(arch string, promptTokens, fallback int) int {
	if fallback <= 0 {
		fallback = DefaultPrefillChunk
	}
	baseArch, _, _ := strings.Cut(arch, ":")
	if baseArch == "gfx1151" && promptTokens >= 1024 {
		return 2048
	}
	return fallback
}
