package tokenizer

import (
	"fmt"
	"strings"
)

const xhighReasoningInstruction = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."

// Message is one chat turn.
type Message struct {
	Role      string
	Content   string
	Reasoning string
}

// ChatOptions controls generation-prompt rendering.
type ChatOptions struct {
	AddGenerationPrompt bool
	// EnableThinking emits an open reasoning block for the next assistant
	// turn. When false the model receives an empty closed block.
	EnableThinking bool
}

// RenderChat renders the built-in Qwen chat format after checking that the
// GGUF metadata declares a Qwen-style template. The stored template is not
// executed. Unsupported message roles and non-Qwen templates are rejected
// rather than approximated.
func (t *Tokenizer) RenderChat(messages []Message, opts ChatOptions) (string, error) {
	if !strings.Contains(t.template, "<|im_start|>") {
		return "", fmt.Errorf("%w: chat template is not a Qwen-style template", ErrUnsupported)
	}
	if len(messages) == 0 {
		return "", fmt.Errorf("no chat messages provided")
	}
	lastUser := -1
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			lastUser = i
			break
		}
	}
	if lastUser < 0 {
		return "", fmt.Errorf("chat has no user message")
	}

	if t.qwen4Chat {
		return t.renderQwen4Chat(messages, opts)
	}

	var out strings.Builder
	preserveThinking := strings.Contains(t.template, "preserve_thinking")
	addReasoningInstruction := opts.EnableThinking && strings.Contains(t.template, "reasoning_effort")
	writeSystem := func(content string) {
		out.WriteString("<|im_start|>system\n")
		if addReasoningInstruction {
			out.WriteString(xhighReasoningInstruction)
			if content != "" {
				out.WriteString("\n\n")
			}
		}
		out.WriteString(content)
		out.WriteString("<|im_end|>\n")
	}
	if addReasoningInstruction && messages[0].Role != "system" {
		writeSystem("")
	}
	for i, message := range messages {
		role := message.Role
		content := strings.TrimSpace(message.Content)
		switch role {
		case "system":
			if i != 0 {
				return "", fmt.Errorf("system message must be first")
			}
			writeSystem(content)
		case "user":
			out.WriteString("<|im_start|>user\n")
			out.WriteString(content)
			out.WriteString("<|im_end|>\n")
		case "assistant":
			reasoning := strings.TrimSpace(message.Reasoning)
			if reasoning == "" {
				reasoning, content = splitThinking(content)
			}
			out.WriteString("<|im_start|>assistant\n")
			if preserveThinking || i > lastUser {
				out.WriteString("<think>\n")
				out.WriteString(reasoning)
				out.WriteString("\n</think>\n\n")
			}
			out.WriteString(content)
			out.WriteString("<|im_end|>\n")
		case "tool":
			return "", fmt.Errorf("%w: tool messages", ErrUnsupported)
		default:
			return "", fmt.Errorf("unsupported chat role %q", role)
		}
	}
	if opts.AddGenerationPrompt {
		out.WriteString("<|im_start|>assistant\n")
		if opts.EnableThinking {
			out.WriteString("<think>\n")
		} else {
			out.WriteString("<think>\n\n</think>\n\n")
		}
	}
	return out.String(), nil
}

// splitThinking separates an inline reasoning block from assistant content.
func splitThinking(content string) (reasoning, rest string) {
	before, after, ok := strings.Cut(content, "</think>")
	if !ok {
		return "", content
	}
	open, inner, ok := strings.Cut(before, "<think>")
	if !ok || strings.TrimSpace(open) != "" {
		return "", content
	}
	return strings.TrimSpace(inner), strings.TrimLeft(after, "\n")
}

// renderQwen4Chat renders the Qwen4 template layout: one unconditional system
// block that states the reasoning effort, then the turns. Reasoning stays on
// every assistant turn because the template preserves it by default.
func (t *Tokenizer) renderQwen4Chat(messages []Message, opts ChatOptions) (string, error) {
	effort := "off"
	if opts.EnableThinking {
		effort = "high"
	}
	var out strings.Builder
	out.WriteString("<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n")
	for _, message := range messages {
		role := message.Role
		content := strings.TrimSpace(message.Content)
		if role == "developer" {
			role = "system"
		}
		switch role {
		case "system", "user":
			out.WriteString("<|im_start|>" + role + "\n")
			out.WriteString(content)
			out.WriteString("<|im_end|>\n")
		case "assistant":
			reasoning := strings.TrimSpace(message.Reasoning)
			if reasoning == "" {
				reasoning, content = splitThinking(content)
			}
			out.WriteString("<|im_start|>assistant\n<think>" + reasoning + "</think>" + content + "<|im_end|>\n")
		case "tool":
			return "", fmt.Errorf("%w: tool messages", ErrUnsupported)
		default:
			return "", fmt.Errorf("unsupported chat role %q", role)
		}
	}
	if opts.AddGenerationPrompt {
		out.WriteString("<|im_start|>assistant\n<think>")
		if !opts.EnableThinking {
			out.WriteString("</think>")
		}
	}
	return out.String(), nil
}

// RenderPrompt is a convenience wrapper for a single user turn with an optional
// system message and generation prompt.
func (t *Tokenizer) RenderPrompt(system, user string, opts ChatOptions) (string, error) {
	messages := make([]Message, 0, 2)
	if system != "" {
		messages = append(messages, Message{Role: "system", Content: system})
	}
	messages = append(messages, Message{Role: "user", Content: user})
	return t.RenderChat(messages, opts)
}
