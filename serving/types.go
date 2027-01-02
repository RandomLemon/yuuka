// Package serving composes the continuous scheduler, paged KV memory, prefix
// cache, sampling, and tokenizer streaming into request-level generation for
// one loaded model.
package serving

import (
	"context"
	"time"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
)

// EffectiveConfigReporter is an optional Backend interface that exposes a
// JSON-safe summary of effective runtime settings for /healthz and /metrics.
// Values must be scalars or []string of non-sensitive names (never env values,
// model weights, or filesystem paths).
// DefaultStopTokenProvider is an optional Backend capability returning
// model-specific stop tokens (such as the qwen4exp PLE EOS) merged into task
// stop sets unless IgnoreEOS is requested.
type DefaultStopTokenProvider interface {
	DefaultStopTokens() []int32
}

type EffectiveConfigReporter interface {
	EffectiveConfig() map[string]any
}

// Sequence is one request's model execution state. It is driven by a single
// scheduler goroutine and must observe cancellation between calls.
type Sequence interface {
	// Prefill processes tokens. final selects whether output logits are
	// required; the returned logits are valid only when final is true.
	Prefill(tokens []int32, final bool) ([]float32, error)
	// Decode feeds one token and returns logits for the next position.
	Decode(token int32) ([]float32, error)
	// Snapshot serializes model state that is not described by the block table.
	Snapshot() ([]byte, error)
	// Close releases per-request execution resources. It does not release the
	// block table, which is owned by the serving manager.
	Close() error
}

// MTPSequence is the optional greedy speculative surface a backend sequence
// can implement. PrefillMTPStep consumes one prompt chunk and, on the final
// chunk, returns the last-token logits with the backend's draft state ready.
// MTPDecodeCycle runs one verification cycle from the target anchor token and
// leaves the session at the next cycle boundary; all emitted tokens of the
// cycle are returned in order. The scheduler clock and stop handling remain in
// serving, so one cycle is one scheduler decode opportunity.
type MTPSequence interface {
	Sequence
	// MTPAvailable reports whether the underlying model loaded a draft block.
	MTPAvailable() bool
	// PrefillMTPStep processes one prompt chunk. final reports whether this
	// chunk ends the prompt and returns the session-owned last-token logits.
	// After restoring an MTP prefix snapshot, the first call resumes the draft
	// state at the cached boundary before processing the suffix chunk.
	PrefillMTPStep(tokens []int32, final bool) ([]float32, error)
	// MTPDecodeCycle verifies up to limit draft tokens from anchor and returns
	// the emitted band, its draft/accept counts, and the next target anchor.
	// Under adaptive depth the caller-supplied limit is a ceiling and the
	// session chooses the actual draft count from its acceptance history.
	MTPDecodeCycle(ctx context.Context, anchor int32, limit int) (emitted []int32, drafted, accepted int, nextAnchor int32, err error)
	// SnapshotMTP serializes the prompt-boundary state needed by the backend to
	// resume an MTP request from a cached prefix. It fails when the session is
	// not at a completed MTP prompt.
	SnapshotMTP() ([]byte, error)
}

// MTPBackend is the optional backend surface that reports draft-block
// availability, MTP prefix-snapshot compatibility, the prefix sharing policy,
// and the per-session checkpoint/draft-state bytes required for admission
// budgeting. Its entry points must not allocate per request.
type MTPBackend interface {
	Backend
	MTPAvailable() bool
	MTPSessionBytes() uint64
	// MTPPrefixReady reports whether state is a snapshot produced by
	// MTPSequence.SnapshotMTP with the draft state needed to resume an MTP
	// request. Plain snapshots return false and make the MTP lookup miss.
	MTPPrefixReady(state []byte) bool
	// MTPResumeMutatesLastBlock reports whether resuming an MTP request from a
	// cached prefix may write into the last cached position. When true, the
	// manager keeps the last full cached block private so the resume cannot
	// modify shared cached data; backends whose resume never writes cached
	// positions return false and share the last full block.
	MTPResumeMutatesLastBlock() bool
}

// Backend creates sequences over a shared model and KV pool. Implementations
// must serialize model execution; the scheduler interleaves requests but does
// not run steps concurrently.
type Backend interface {
	// ModelKey identifies the model and every setting that affects KV values.
	// It is mixed into prefix-cache keys.
	ModelKey() string
	VocabSize() int
	BlockSize() int
	Allocator() *memory.Allocator
	// NewSession binds a block table with capacity positions at the given prefix
	// position. state is the snapshot to restore, or nil for a fresh sequence.
	NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error)
	// CopyBlock copies a complete KV block for private prefix ownership.
	CopyBlock(dst, src int) error
	Close() error
}

// MTPOptions requests greedy MTP speculative decoding for one request. It is
// rejected when the request sampler is not greedy, the backend lacks an MTP
// draft block, or the configured checkpoint budget cannot admit the session.
// An MTP request reuses a prefix-cache entry only when that entry carries the
// draft-state snapshot from an earlier MTP prompt; plain-only entries miss and
// the request prefills fresh. The request's own prompt snapshot is insertable
// and carries the draft state for later MTP requests.
type MTPOptions struct {
	// MaxDraft is the maximum number of candidate tokens per verification
	// cycle. Values at or below zero select four; values above 16 are capped.
	// Under Qwen4ExpOptions.MTPAdaptiveDepth the limit is a ceiling and the
	// session chooses the actual draft count from its acceptance history.
	MaxDraft int
}

// Request describes one generation request.
type Request struct {
	ID          string
	Prompt      []int32
	MaxTokens   int
	Sampler     *engine.Sampler
	StopTokens  []int32
	StopStrings []string
	IgnoreEOS   bool
	// Sink receives emitted text deltas. Returning an error terminates the
	// request with an error. The sink runs on the scheduler goroutine and must
	// not block indefinitely; StreamQueue.Sink(ctx) only blocks on a full
	// bounded queue until ctx is cancelled.
	Sink func(token int32, delta string) error
	// CollectText retains full generated tokens and text in Result even when
	// Sink is non-nil. When CollectText is false and Sink is non-nil (streaming
	// requests), Result.Text and Result.Tokens are omitted and output token
	// counts are tracked separately. Non-streaming requests (Sink == nil)
	// always accumulate full text and tokens.
	CollectText bool
	// StreamQueue, when non-nil, is closed (idempotently) by the task with its
	// terminal error when the task is released. Callers that supply a queue
	// should pass Sink: queue.Sink(ctx) and may also close it as a backstop
	// after Generate returns (for rejections before task construction).
	StreamQueue *StreamQueue
	// Submitted is called once after scheduler admission and successful Build
	// (KV block table allocated and model session created), before the first
	// PrefillOnce/DecodeOnce step. It is NOT called on Submit rejections
	// (ErrQueueFull, ErrClosed, ErrCapacity) or queue expiry/cancellation before
	// Build, so HTTP streaming uses it to commit SSE headers only when the
	// request has real KV capacity. It runs on the scheduler goroutine and must
	// not block. It may be nil.
	Submitted func()
	// MTP requests greedy MTP speculative decoding when non-nil.
	MTP *MTPOptions
}

// Result reports the terminal state and timings of one request.
type Result struct {
	Tokens         []int32
	Text           string
	PromptTokens   int
	OutputTokens   int
	FinishReason   string
	TimeToFirst    time.Duration
	PrefillTime    time.Duration
	DecodeTime     time.Duration
	SamplingTime   time.Duration
	PrefixCacheHit bool
	PrefixTokens   int
	QueueWait      time.Duration
	// DraftTokens and AcceptedDraft report greedy MTP speculative verification
	// results: the draft tokens proposed across the request's cycles and the
	// drafts the target accepted before the first rejection.
	DraftTokens   int
	AcceptedDraft int
}

// MTPMetrics aggregates greedy MTP draft and acceptance counts over finished
// requests. Counters are recorded when a task closes, so completed cycles of
// cancelled or failed requests are included.
type MTPMetrics struct {
	DraftTokens   uint64 `json:"draft_tokens"`
	AcceptedDraft uint64 `json:"accepted_draft"`
}

// Options configures the serving manager.
type Options struct {
	// ContextSize is the maximum number of tokens, prompt plus output, admitted
	// for one request. It must not exceed the backend KV capacity.
	ContextSize int
	// PrefixEnabled enables the prefix cache. PrefixCapacityBlocks only caps
	// the cache when it is enabled.
	PrefixEnabled        bool
	PrefixEntries        int
	PrefixCapacityBlocks int
	// PrefixStateBytes caps the aggregate host bytes retained by cached prefix
	// snapshot state and logits (len(state)+len(logits) per entry). Zero means
	// unlimited.
	PrefixStateBytes int64
	// MTPCheckpointBudgetBytes caps the aggregate per-session target
	// checkpoint and draft-state bytes of concurrently admitted MTP requests.
	// MTP requests require a positive budget and an MTPBackend.
	MTPCheckpointBudgetBytes uint64
	// CancelGrace bounds how long Generate waits after caller context
	// cancellation for the scheduler to finish its in-flight step and release
	// KV/task state. When the grace expires, Generate returns promptly with a
	// context.Canceled/DeadlineExceeded-wrapping error while the scheduler
	// remains responsible for finishing and releasing the task (cleanup is
	// never abandoned). Zero or negative selects the default of 5s.
	CancelGrace time.Duration
	Scheduler   scheduler.Config
}

// Metrics combines scheduler, KV allocator, and prefix-cache views.
type Metrics struct {
	Scheduler      scheduler.Metrics `json:"scheduler"`
	KV             memory.Stats      `json:"kv"`
	Prefix         memory.CacheStats `json:"prefix"`
	Model          string            `json:"model"`
	MaxContext     int               `json:"max_context"`
	MTP            MTPMetrics        `json:"mtp"`
	TeardownErrors uint64            `json:"teardown_errors"`
}

// Limits is the effective configuration reported by health and metrics
// endpoints. Durations are seconds so they serialize cleanly as JSON and
// Prometheus gauges.
type Limits struct {
	ContextSize           int     `json:"context_size"`
	BlockSize             int     `json:"block_size"`
	KVBlocks              int     `json:"kv_blocks"`
	MaxActive             int     `json:"max_active"`
	MaxQueue              int     `json:"max_queue"`
	MaxBatch              int     `json:"max_batch"`
	PrefillChunk          int     `json:"prefill_chunk"`
	PrefillPerCycle       int     `json:"prefill_per_cycle"`
	DecodePerCycle        int     `json:"decode_per_cycle"`
	RequestTimeoutSeconds float64 `json:"request_timeout_s"`
	QueueTimeoutSeconds   float64 `json:"queue_timeout_s"`
	PrefixEnabled         bool    `json:"prefix_enabled"`
	PrefixEntries         int     `json:"prefix_entries"`
	PrefixBlocks          int     `json:"prefix_blocks"`
}
