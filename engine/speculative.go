package engine

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/yuuka-ai/yuuka/tokenizer/stream"
)

// SpeculativeOptions controls exact greedy speculative decoding. Runtimes with
// a built-in multi-token-prediction draft block draft with that block; other
// runtimes draft with prompt-lookup n-grams over the request history.
type SpeculativeOptions struct {
	// MaxDraft is the maximum number of candidate tokens per verification
	// block. Values above 16 are capped by the HIP runtime.
	MaxDraft int
	// MinMatch is the shortest history suffix used to seed a prompt-lookup
	// candidate.
	MinMatch int
	// DisableMTP keeps the prompt-lookup n-gram path on a runtime that has an
	// MTP draft block. It exists for A/B measurement; production leaves it
	// false.
	DisableMTP bool
}

func (o *SpeculativeOptions) normalize() {
	if o.MaxDraft <= 0 {
		o.MaxDraft = 4
	}
	if o.MaxDraft > 16 {
		o.MaxDraft = 16
	}
	if o.MinMatch <= 0 {
		o.MinMatch = 2
	}
	if o.MinMatch > 8 {
		o.MinMatch = 8
	}
}

// lookupDraft finds the latest earlier occurrence of a history suffix and
// returns the tokens that followed it. The longest suffix wins, and no token
// is proposed beyond the available history.
func lookupDraft(history []int32, maxDraft, minMatch int) []int32 {
	if maxDraft <= 0 || minMatch <= 0 || len(history) <= minMatch {
		return nil
	}
	maxN := min(8, len(history)-1)
	for n := maxN; n >= minMatch; n-- {
		suffix := history[len(history)-n:]
		for start := len(history) - n - 1; start >= 0; start-- {
			match := true
			for i := range n {
				if history[start+i] != suffix[i] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			follow := start + n
			take := min(maxDraft, len(history)-follow)
			if take <= 0 {
				continue
			}
			return append([]int32(nil), history[follow:follow+take]...)
		}
	}
	return nil
}

func (e *Engine) generateSpeculative(ctx context.Context, prompt []int32, opts GenerateOptions) (*GenerateResult, error) {
	so := *opts.Speculative
	so.normalize()
	mtp, hasMTP := e.Runtime.(MTPRuntime)
	useMTP := hasMTP && mtp.HasMTP() && !so.DisableMTP
	rt, ok := e.Runtime.(SpeculativeRuntime)
	if !useMTP && !ok {
		return nil, fmt.Errorf("speculative decoding is not supported by this runtime")
	}
	if !e.Sampler.Greedy() {
		return nil, fmt.Errorf("speculative decoding requires greedy sampling")
	}
	if len(prompt) == 0 {
		return nil, fmt.Errorf("prompt is empty")
	}
	if opts.MaxTokens <= 0 {
		return nil, fmt.Errorf("max tokens must be positive")
	}
	if len(prompt) > e.Runtime.Capacity() {
		return nil, fmt.Errorf("prompt length %d exceeds context capacity %d",
			len(prompt), e.Runtime.Capacity())
	}
	remaining := e.Runtime.Capacity() - len(prompt)
	if opts.MaxTokens > remaining {
		opts.MaxTokens = remaining
	}
	if opts.MaxTokens <= 0 {
		return nil, fmt.Errorf("no context space remains for generated tokens")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if useMTP {
		return e.generateMTP(ctx, prompt, opts, mtp, so)
	}

	if err := rt.Reset(); err != nil {
		return nil, fmt.Errorf("reset runtime: %w", err)
	}
	result := &GenerateResult{PromptTokens: len(prompt)}
	started := time.Now()
	logits, err := rt.Forward(prompt)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("prefill: %w", err)
	}
	result.PrefillTime = time.Since(started)
	result.PromptTokensPS = float64(len(prompt)) / result.PrefillTime.Seconds()

	stops := StopSet(opts.StopTokens, e.Tokenizer.EOSToken(), opts.IgnoreEOS)
	text := &stream.Decoder{}
	result.Tokens = make([]int32, 0, opts.MaxTokens)
	history := append([]int32(nil), prompt...)
	firstTokenAt := time.Time{}
	result.FinishReason = "length"
	stopped := false

	emit := func(token int32) (bool, error) {
		if _, stop := stops[token]; stop {
			result.FinishReason = "stop"
			return true, nil
		}
		piece, err := e.Tokenizer.DecodeToken(token)
		if err != nil {
			return false, err
		}
		delta := text.Feed(piece)
		if firstTokenAt.IsZero() {
			firstTokenAt = time.Now()
			result.TimeToFirst = firstTokenAt.Sub(started)
		}
		result.Tokens = append(result.Tokens, token)
		history = append(history, token)
		if delta != "" && opts.OnToken != nil {
			if err := opts.OnToken(token, delta); err != nil {
				if errors.Is(err, ErrStop) && ctx.Err() == nil {
					result.FinishReason = "stop"
					return true, nil
				}
				if ctx.Err() != nil {
					return false, ctx.Err()
				}
				return false, err
			}
		}
		return false, nil
	}

specLoop:
	for len(result.Tokens) < opts.MaxTokens {
		if err := ctx.Err(); err != nil {
			result.FinishReason = "cancelled"
			break
		}
		limit := min(so.MaxDraft, opts.MaxTokens-len(result.Tokens))
		limit = min(limit, rt.Capacity()-len(history))
		if limit <= 0 {
			break
		}
		draft := lookupDraft(history, limit, so.MinMatch)
		if len(draft) == 0 {
			token := Argmax(logits)
			stop, err := emit(token)
			if err != nil {
				if ctx.Err() != nil {
					break specLoop
				}
				return nil, err
			}
			if stop {
				stopped = true
				break
			}
			if len(result.Tokens) >= opts.MaxTokens {
				break
			}
			logits, err = rt.Step(token)
			if err != nil {
				return nil, fmt.Errorf("decode: %w", err)
			}
			continue
		}
		snapshot, position, err := rt.SnapshotState()
		if err != nil {
			return nil, fmt.Errorf("speculative snapshot: %w", err)
		}
		// Verification may reuse the runtime's current logit buffer.
		first := Argmax(logits)
		candidates, err := rt.PrefillLogits(draft)
		if err != nil {
			return nil, fmt.Errorf("speculative verify: %w", err)
		}
		result.DraftTokens += len(draft)
		accepted := 0
		correction := int32(-1)
		for i := range draft {
			want := first
			if i > 0 {
				want = Argmax(candidates[i-1])
			}
			if want == draft[i] {
				accepted++
				continue
			}
			correction = want
			break
		}
		result.AcceptedDraft += accepted
		var emitted []int32
		var nextLogits []float32
		if accepted == len(draft) {
			emitted = draft
			nextLogits = candidates[len(candidates)-1]
		} else {
			if err := rt.RestoreState(snapshot, position); err != nil {
				return nil, fmt.Errorf("speculative rollback: %w", err)
			}
			replay := make([]int32, 0, accepted+1)
			replay = append(replay, draft[:accepted]...)
			replay = append(replay, correction)
			nextLogits, err = rt.Forward(replay)
			if err != nil {
				return nil, fmt.Errorf("speculative replay: %w", err)
			}
			emitted = replay
		}
		for _, token := range emitted {
			stop, err := emit(token)
			if err != nil {
				if ctx.Err() != nil {
					break specLoop
				}
				return nil, err
			}
			if stop {
				stopped = true
				break
			}
			if len(result.Tokens) >= opts.MaxTokens {
				break
			}
		}
		if stopped || len(result.Tokens) >= opts.MaxTokens {
			break
		}
		logits = nextLogits
	}
	if stopped {
		result.FinishReason = "stop"
	}
	if ctx.Err() != nil {
		result.FinishReason = "cancelled"
		result.Text = text.Text()
		result.OutputTokens = len(result.Tokens)
		return result, ctx.Err()
	}
	if delta := text.Flush(); delta != "" && opts.OnToken != nil {
		if err := opts.OnToken(-1, delta); err != nil {
			if errors.Is(err, ErrStop) && ctx.Err() == nil {
				result.FinishReason = "stop"
			} else if ctx.Err() == nil {
				return nil, err
			}
		}
	}
	result.Text = text.Text()
	result.OutputTokens = len(result.Tokens)
	if result.OutputTokens > 1 && !firstTokenAt.IsZero() {
		result.DecodeTime = time.Since(firstTokenAt)
		if result.DecodeTime > 0 {
			result.DecodeTokensPS = float64(result.OutputTokens-1) / result.DecodeTime.Seconds()
		}
	}
	return result, nil
}

// generateMTP drives the runtime's device-resident MTP speculative loop while
// keeping tokenizer streaming, stop handling, callbacks, and cancellation in
// the engine. The session commits a whole verification block before emitting
// its tokens, so a stop token or callback error ends generation after the
// tokens already passed to emit; the runtime resets before its next request.
func (e *Engine) generateMTP(ctx context.Context, prompt []int32, opts GenerateOptions,
	rt MTPRuntime, so SpeculativeOptions) (*GenerateResult, error) {
	started := time.Now()
	result := &GenerateResult{PromptTokens: len(prompt)}
	stops := StopSet(opts.StopTokens, e.Tokenizer.EOSToken(), opts.IgnoreEOS)
	text := &stream.Decoder{}
	result.Tokens = make([]int32, 0, opts.MaxTokens)
	firstTokenAt := time.Time{}
	result.FinishReason = "length"
	stopped := false

	emit := func(token int32) (bool, error) {
		if err := ctx.Err(); err != nil {
			result.FinishReason = "cancelled"
			return true, err
		}
		if _, stop := stops[token]; stop {
			result.FinishReason = "stop"
			stopped = true
			return true, nil
		}
		piece, err := e.Tokenizer.DecodeToken(token)
		if err != nil {
			return false, err
		}
		delta := text.Feed(piece)
		if firstTokenAt.IsZero() {
			firstTokenAt = time.Now()
			result.TimeToFirst = firstTokenAt.Sub(started)
		}
		result.Tokens = append(result.Tokens, token)
		if delta != "" && opts.OnToken != nil {
			if err := opts.OnToken(token, delta); err != nil {
				if ctx.Err() != nil {
					return false, ctx.Err()
				}
				if errors.Is(err, ErrStop) {
					result.FinishReason = "stop"
					stopped = true
					return true, nil
				}
				return false, err
			}
		}
		if len(result.Tokens) >= opts.MaxTokens {
			return true, nil
		}
		return false, nil
	}
	drafted, accepted, prefill, err := rt.GenerateMTP(ctx, prompt, opts.MaxTokens, so.MaxDraft, emit)
	result.DraftTokens = drafted
	result.AcceptedDraft = accepted
	result.PrefillTime = prefill
	if prefill > 0 {
		result.PromptTokensPS = float64(len(prompt)) / prefill.Seconds()
	}
	if ctx.Err() != nil {
		result.FinishReason = "cancelled"
		result.Text = text.Text()
		result.OutputTokens = len(result.Tokens)
		return result, ctx.Err()
	}
	if err != nil {
		return nil, err
	}
	if delta := text.Flush(); delta != "" && opts.OnToken != nil {
		if err := opts.OnToken(-1, delta); err != nil {
			// When ctx is cancelled, the check below returns ctx.Err() after stats.
			if ctx.Err() == nil {
				if errors.Is(err, ErrStop) {
					result.FinishReason = "stop"
					stopped = true
				} else {
					return nil, err
				}
			}
		}
	}
	result.Text = text.Text()
	result.OutputTokens = len(result.Tokens)
	if stopped {
		result.FinishReason = "stop"
	}
	if result.OutputTokens > 1 && !firstTokenAt.IsZero() {
		result.DecodeTime = time.Since(firstTokenAt)
		if result.DecodeTime > 0 {
			result.DecodeTokensPS = float64(result.OutputTokens-1) / result.DecodeTime.Seconds()
		}
	}
	if ctx.Err() != nil {
		result.FinishReason = "cancelled"
		return result, ctx.Err()
	}
	return result, nil
}
