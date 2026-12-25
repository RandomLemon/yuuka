package engine

import (
	"context"
	"errors"
	"fmt"

	"github.com/yuuka-ai/yuuka/tokenizer"
	"github.com/yuuka-ai/yuuka/tokenizer/stream"
)

// TokenFilter optionally rewrites or suppresses decoded token deltas and can
// request a clean stop (for example when a user stop string matches). Flush
// returns any buffered output at the end of generation.
type TokenFilter interface {
	Filter(token int32, delta string) (out string, stop bool)
	Flush() string
}

// TokenEmitterConfig configures one request's token output pipeline.
type TokenEmitterConfig struct {
	Tokenizer *tokenizer.Tokenizer
	// Stops is the set of tokens that terminate generation without emission.
	Stops map[int32]struct{}
	// OnToken receives each non-empty decoded (and optionally filtered) delta.
	// A returned ErrStop ends generation cleanly; cancellation wins when ctx is
	// already done.
	OnToken func(token int32, delta string) error
	// OnAccept runs once for every non-stop token after decoding, before the
	// delta is delivered to OnToken. It is used for token accounting and timing.
	OnAccept func(token int32)
	// Filter optionally transforms decoded deltas before OnToken; a nil filter
	// delivers the stream decoder output directly.
	Filter TokenFilter
}

// TokenEmitter converts generated tokens into streamed text deltas, applies
// stop-token and callback-stop policy, and flushes buffered decoder/filter text.
// It is owned by one generation request and is not safe for concurrent use.
type TokenEmitter struct {
	tokenizer *tokenizer.Tokenizer
	stops     map[int32]struct{}
	onToken   func(token int32, delta string) error
	onAccept  func(token int32)
	filter    TokenFilter
	decoder   stream.Decoder
}

// NewTokenEmitter creates a request-scoped token emitter. The tokenizer is
// required; Stops, OnToken, OnAccept, and Filter are optional.
func NewTokenEmitter(cfg TokenEmitterConfig) (*TokenEmitter, error) {
	if cfg.Tokenizer == nil {
		return nil, fmt.Errorf("engine: token emitter tokenizer is required")
	}
	return &TokenEmitter{
		tokenizer: cfg.Tokenizer,
		stops:     cfg.Stops,
		onToken:   cfg.OnToken,
		onAccept:  cfg.OnAccept,
		filter:    cfg.Filter,
	}, nil
}

// Text returns all complete text decoded by the emitter's stream decoder so
// far, including flushed text after Flush.
func (e *TokenEmitter) Text() string { return e.decoder.Text() }

// classifyCallResult maps a callback result to the emitter's stop/error
// contract: context cancellation takes precedence, ErrStop is a clean stop, and
// any other error aborts.
func classifyCallResult(ctx context.Context, err error) (stop bool, outErr error) {
	if err == nil {
		return false, nil
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return false, ctxErr
	}
	if errors.Is(err, ErrStop) {
		return true, nil
	}
	return false, err
}

// Emit processes one generated token. It returns stop=true when the token is a
// stop token, the configured filter requests a stop, or OnToken returns
// ErrStop. It returns a non-nil error for token decode failures, ordinary
// callback errors, or context cancellation.
func (e *TokenEmitter) Emit(ctx context.Context, token int32) (stop bool, err error) {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return false, ctxErr
	}
	if _, isStop := e.stops[token]; isStop {
		return true, nil
	}
	piece, err := e.tokenizer.DecodeToken(token)
	if err != nil {
		return false, err
	}
	delta := e.decoder.Feed(piece)
	if e.onAccept != nil {
		e.onAccept(token)
	}
	filterStop := false
	if e.filter != nil {
		delta, filterStop = e.filter.Filter(token, delta)
	}
	if delta != "" && e.onToken != nil {
		if stop, err := classifyCallResult(ctx, e.onToken(token, delta)); err != nil || stop {
			return stop, err
		}
	}
	if filterStop {
		return true, nil
	}
	return false, nil
}

// Flush emits any buffered filter output followed by the stream decoder's
// trailing bytes. It applies the same stop/error classification as Emit.
func (e *TokenEmitter) Flush(ctx context.Context) (stop bool, err error) {
	if e.filter != nil {
		if tail := e.filter.Flush(); tail != "" && e.onToken != nil {
			if stop, err := classifyCallResult(ctx, e.onToken(-1, tail)); err != nil || stop {
				return stop, err
			}
		}
	}
	if tail := e.decoder.Flush(); tail != "" && e.onToken != nil {
		return classifyCallResult(ctx, e.onToken(-1, tail))
	}
	return false, nil
}
