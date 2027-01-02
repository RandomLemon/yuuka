package serving

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// generationTask drives one request through prefill, sampling, stop handling,
// and text streaming. It implements scheduler.Task.
type generationTask struct {
	id       string
	prompt   []int32
	maxToken int
	seq      Sequence
	sampler  *engine.Sampler
	tok      *tokenizer.Tokenizer
	stops    map[int32]struct{}
	sink     func(token int32, delta string) error
	emitter  *engine.TokenEmitter

	promptOffset int
	promptDone   bool
	finished     bool
	reason       string
	failure      error

	pending    int32
	hasPending bool
	initial    []float32

	generated []int32
	text      strings.Builder

	started  time.Time
	firstAt  time.Time
	lastAt   time.Time
	prefill  time.Duration
	decode   time.Duration
	sampling time.Duration

	promptState    []byte
	promptLogits   []byte
	capturePrefix  bool
	snapshotOK     bool
	initialHit     bool
	initialPending bool
	prefixTokens   int

	mtp          MTPSequence
	mtpMaxDraft  int
	mtpAnchor    int32
	mtpHasAnchor bool
	mtpDrafted   int
	mtpAccepted  int

	countGenerated int
	collectText    bool
	queue          *StreamQueue
	queueClosed    bool
}

/*FIELDS*/
func newGenerationTask(
	id string,
	prompt []int32,
	maxTokens int,
	seq Sequence,
	sampler *engine.Sampler,
	tok *tokenizer.Tokenizer,
	stops []int32,
	stopStrings []string,
	ignoreEOS bool,
	capturePrefix bool,
	initialLogits []float32,
	initialState []byte,
	initialPosition int,
	sink func(int32, string) error,
	started time.Time,
	mtp MTPSequence,
	mtpMaxDraft int,
	collectText bool,
	queue *StreamQueue,
	defaultStops ...[]int32,
) *generationTask {
	if started.IsZero() {
		started = time.Now()
	}
	mergedStops := stops
	if !ignoreEOS && len(defaultStops) > 0 && len(defaultStops[0]) > 0 {
		mergedStops = append(append([]int32(nil), stops...), defaultStops[0]...)
	}
	stopSet := engine.StopSet(mergedStops, tok.EOSToken(), ignoreEOS)
	filter := newStopFilter(stopStrings)
	task := &generationTask{
		id:            id,
		prompt:        prompt,
		maxToken:      maxTokens,
		seq:           seq,
		sampler:       sampler,
		tok:           tok,
		stops:         stopSet,
		sink:          sink,
		started:       started,
		promptOffset:  initialPosition,
		initial:       initialLogits,
		promptState:   initialState,
		capturePrefix: capturePrefix,
		initialHit:    initialPosition > 0,
		prefixTokens:  initialPosition,
		mtp:           mtp,
		mtpMaxDraft:   mtpMaxDraft,
		collectText:   collectText,
		queue:         queue,
	}
	emitter, err := engine.NewTokenEmitter(engine.TokenEmitterConfig{
		Tokenizer: tok,
		Stops:     stopSet,
		OnToken: func(token int32, delta string) error {
			return task.deliver(token, delta)
		},
		OnAccept: func(token int32) {
			task.countGenerated++
			if task.collectText {
				task.generated = append(task.generated, token)
			}
		},
		Filter: stopFilterAdapter{f: filter},
	})
	if err != nil {
		task.failure = err
		task.finished = true
		task.reason = "error"
	} else {
		task.emitter = emitter
	}
	if initialPosition == len(prompt) {
		task.promptDone = true
		task.initialPending = true
		// A fully cached prompt already has valid state and logits; do not
		// rewrite the cache entry when this request finishes.
		task.promptLogits = serializeLogits(initialLogits)
	}
	if initialPosition > len(prompt) {
		task.failure = fmt.Errorf("prefix position %d exceeds prompt length %d", initialPosition, len(prompt))
		task.finished = true
		task.reason = "error"
	}
	return task
}

// stopFilterAdapter adapts the serving stop-string filter to engine.TokenFilter.
type stopFilterAdapter struct{ f *stopFilter }

func (a stopFilterAdapter) Filter(_ int32, delta string) (string, bool) {
	return a.f.Feed(delta)
}

func (a stopFilterAdapter) Flush() string { return a.f.Flush() }

// deliver forwards one filtered delta to the request sink and optional text
// collector.
func (t *generationTask) deliver(token int32, delta string) error {
	if t.collectText {
		t.text.WriteString(delta)
	}
	if t.sink != nil {
		return t.sink(token, delta)
	}
	return nil
}

// PrefillOnce processes at most budget prompt tokens. The first token is sampled
// when the final chunk completes.
func (t *generationTask) PrefillOnce(ctx context.Context, budget int) (scheduler.StepStats, bool, error) {
	var stats scheduler.StepStats
	if err := ctx.Err(); err != nil {
		return stats, false, err
	}
	if t.failure != nil {
		return stats, false, t.failure
	}
	if t.finished {
		return stats, true, nil
	}
	if t.initialPending {
		// The complete prompt was served from the prefix cache.
		t.initialPending = false
		if t.mtp != nil {
			if len(t.initial) != t.tok.VocabSize() {
				t.failure = fmt.Errorf("logits have %d entries, want %d", len(t.initial), t.tok.VocabSize())
				return stats, true, t.failure
			}
			// As after a fresh MTP prompt prefill, the first token is emitted by
			// the first verification cycle; sampling here only fixes the anchor.
			sampleStart := time.Now()
			anchor, err := t.sampler.Sample(t.initial)
			elapsed := time.Since(sampleStart)
			t.sampling += elapsed
			stats.SamplingTime = elapsed
			if err != nil {
				t.failure = err
				return stats, true, t.failure
			}
			if _, stop := t.stops[anchor]; stop {
				t.finish(ctx, "stop")
				return stats, true, t.failure
			}
			t.mtpAnchor = anchor
			t.mtpHasAnchor = true
			return stats, true, nil
		}
		elapsed, err := t.sampleAndEmit(ctx, t.initial)
		t.sampling += elapsed
		stats.SamplingTime = elapsed
		if err != nil {
			t.failure = err
		}
		return stats, true, t.failure
	}
	if t.promptDone {
		return stats, true, nil
	}
	if budget <= 0 {
		return stats, false, fmt.Errorf("prefill budget must be positive")
	}
	remaining := len(t.prompt) - t.promptOffset
	n := min(budget, remaining)
	final := n == remaining
	start := time.Now()
	var logits []float32
	var err error
	if t.mtp != nil {
		logits, err = t.mtp.PrefillMTPStep(t.prompt[t.promptOffset:t.promptOffset+n], final)
	} else {
		logits, err = t.seq.Prefill(t.prompt[t.promptOffset:t.promptOffset+n], final)
	}
	elapsed := time.Since(start)
	t.prefill += elapsed
	stats.PrefillTime = elapsed
	stats.PromptTokens = n
	t.promptOffset += n
	if err != nil {
		t.failure = err
		return stats, false, err
	}
	if !final {
		return stats, false, nil
	}
	t.promptDone = true
	if t.mtp != nil {
		if len(logits) != t.tok.VocabSize() {
			t.failure = fmt.Errorf("logits have %d entries, want %d", len(logits), t.tok.VocabSize())
			return stats, true, t.failure
		}
		// Greedy MTP emits the first token from the first verification cycle,
		// where it is either the accepted first draft or the correction token.
		// Sampling it here only establishes the anchor the verifier compares.
		sampleStart := time.Now()
		anchor, err := t.sampler.Sample(logits)
		sampleElapsed := time.Since(sampleStart)
		t.sampling += sampleElapsed
		stats.SamplingTime = sampleElapsed
		if t.capturePrefix {
			// Preserve the prompt boundary before the next decode changes the state.
			t.capturePromptPrefix(logits)
		}
		if err != nil {
			t.failure = err
			return stats, true, err
		}
		if _, stop := t.stops[anchor]; stop {
			t.finish(ctx, "stop")
			return stats, true, t.failure
		}
		t.mtpAnchor = anchor
		t.mtpHasAnchor = true
		return stats, true, nil
	}
	sampleElapsed, err := t.sampleAndEmit(ctx, logits)
	t.sampling += sampleElapsed
	stats.SamplingTime = sampleElapsed
	if t.capturePrefix {
		// Preserve the prompt boundary before the next decode changes the state.
		t.capturePromptPrefix(logits)
	}
	if err != nil {
		t.failure = err
		return stats, true, err
	}
	return stats, true, t.failure
}

func (t *generationTask) capturePromptPrefix(logits []float32) {
	if t.mtp != nil {
		if snapshot, err := t.mtp.SnapshotMTP(); err == nil {
			t.promptState = snapshot
			t.snapshotOK = true
		}
	} else if snapshot, err := t.seq.Snapshot(); err == nil {
		t.promptState = snapshot
		t.snapshotOK = true
	}
	t.promptLogits = serializeLogits(logits)
}

// DecodeOnce feeds the pending token and samples the next one.
func (t *generationTask) DecodeOnce(ctx context.Context) (scheduler.StepStats, bool, error) {
	var stats scheduler.StepStats
	if err := ctx.Err(); err != nil {
		return stats, false, err
	}
	if t.failure != nil {
		return stats, false, t.failure
	}
	if t.finished {
		return stats, true, nil
	}
	if t.mtp != nil {
		return t.decodeMTPOnce(ctx)
	}
	if !t.hasPending {
		t.failure = fmt.Errorf("decode step has no pending token")
		return stats, false, t.failure
	}
	token := t.pending
	t.hasPending = false
	start := time.Now()
	logits, err := t.seq.Decode(token)
	elapsed := time.Since(start)
	t.decode += elapsed
	stats.DecodeTime = elapsed
	if err != nil {
		t.failure = err
		return stats, false, err
	}
	sampleElapsed, err := t.sampleAndEmit(ctx, logits)
	t.sampling += sampleElapsed
	stats.SamplingTime = sampleElapsed
	if err != nil {
		t.failure = err
		return stats, false, err
	}
	return stats, t.finished, t.failure
}

// decodeMTPOnce runs one greedy MTP verification cycle and processes every
// emitted token through the same stop and streaming path as one-token decode.
func (t *generationTask) decodeMTPOnce(ctx context.Context) (scheduler.StepStats, bool, error) {
	var stats scheduler.StepStats
	if err := ctx.Err(); err != nil {
		return stats, false, err
	}
	if t.failure != nil {
		return stats, false, t.failure
	}
	if t.finished {
		return stats, true, nil
	}
	if !t.mtpHasAnchor {
		t.failure = fmt.Errorf("MTP decode step has no anchor token")
		return stats, false, t.failure
	}
	remaining := t.maxToken - t.countGenerated
	if remaining <= 0 {
		t.finish(ctx, "length")
		return stats, true, nil
	}
	limit := min(t.mtpMaxDraft, remaining)
	start := time.Now()
	emitted, drafted, accepted, nextAnchor, err := t.mtp.MTPDecodeCycle(ctx, t.mtpAnchor, limit)
	elapsed := time.Since(start)
	t.decode += elapsed
	stats.DecodeTime = elapsed
	t.mtpDrafted += drafted
	t.mtpAccepted += accepted
	if err != nil {
		t.failure = err
		return stats, false, err
	}
	if len(emitted) == 0 {
		t.failure = fmt.Errorf("MTP decode cycle emitted no tokens")
		return stats, false, t.failure
	}
	before := t.countGenerated
	sampleStart := time.Now()
	delivery := engine.NewTokenDelivery(ctx, func(token int32) (bool, error) { return t.emitter.Emit(ctx, token) })
	lastCount := t.countGenerated
	delivery.OnDelivered = func(token int32) {
		if t.countGenerated == lastCount {
			return
		}
		lastCount = t.countGenerated
		if t.firstAt.IsZero() {
			t.firstAt = time.Now()
		}
		t.lastAt = time.Now()
	}
	delivery.Limit = func() bool { return t.finished || t.countGenerated >= t.maxToken }
	if err := delivery.DeliverAll(emitted); err != nil {
		t.failure = err
		return stats, false, err
	}
	if delivery.Stopped {
		t.finish(ctx, "stop")
	} else if delivery.LimitHit || t.finished {
		if !t.finished {
			t.finish(ctx, "length")
		}
	}
	sampleElapsed := time.Since(sampleStart)
	t.sampling += sampleElapsed
	stats.SamplingTime = sampleElapsed
	stats.OutputTokens = t.countGenerated - before
	if t.failure != nil {
		return stats, false, t.failure
	}
	if !t.finished {
		t.mtpAnchor = nextAnchor
		t.mtpHasAnchor = true
	}
	return stats, t.finished, nil
}

// sampleAndEmit selects a token, applies stop conditions, and streams the
// decoded text. It is called with the logits for the current position.
func (t *generationTask) sampleAndEmit(ctx context.Context, logits []float32) (time.Duration, error) {
	if len(logits) != t.tok.VocabSize() {
		return 0, fmt.Errorf("logits have %d entries, want %d", len(logits), t.tok.VocabSize())
	}
	start := time.Now()
	token, err := t.sampler.Sample(logits)
	elapsed := time.Since(start)
	if err != nil {
		return elapsed, err
	}
	before := t.countGenerated
	stop, err := t.emitter.Emit(ctx, token)
	if err != nil {
		return elapsed, err
	}
	if t.countGenerated != before {
		if t.firstAt.IsZero() {
			t.firstAt = time.Now()
		}
		t.lastAt = time.Now()
	}
	if stop {
		t.finish(ctx, "stop")
		return elapsed, t.failure
	}
	if t.countGenerated >= t.maxToken {
		t.finish(ctx, "length")
		return elapsed, t.failure
	}
	t.pending = token
	t.hasPending = true
	return elapsed, nil
}

// finish flushes buffered text, marks the request terminal, and records why.
func (t *generationTask) finish(ctx context.Context, reason string) {
	if t.finished {
		return
	}
	t.finished = true
	t.reason = reason
	if t.emitter == nil {
		return
	}
	if _, err := t.emitter.Flush(ctx); err != nil && t.failure == nil {
		t.failure = err
	}
}

// Outcome implements scheduler.Task.
func (t *generationTask) Outcome() scheduler.Outcome {
	reason := t.reason
	if reason == "" {
		if t.finished {
			reason = "stop"
		} else {
			reason = "cancelled"
		}
	}
	ttft := time.Duration(0)
	if !t.firstAt.IsZero() {
		ttft = t.firstAt.Sub(t.started)
	}
	tpot := time.Duration(0)
	if t.countGenerated > 1 && !t.firstAt.IsZero() && !t.lastAt.IsZero() {
		tpot = t.lastAt.Sub(t.firstAt) / time.Duration(t.countGenerated-1)
	}
	promptTokens := t.promptOffset
	if t.promptDone {
		promptTokens = len(t.prompt)
	}
	return scheduler.Outcome{
		FinishReason:    reason,
		PromptTokens:    promptTokens,
		GeneratedTokens: t.countGenerated,
		TimeToFirst:     ttft,
		TPOT:            tpot,
	}
}

// Close releases the sequence and closes the outbound stream queue (producer
// side). It is idempotent and called by the scheduler before handle.Done
// closes, so stream consumers can drain buffered deltas and exit promptly.
func (t *generationTask) Close() error {
	if !t.queueClosed {
		t.queueClosed = true
		if t.queue != nil {
			t.queue.Close(t.failure)
		}
	}
	if t.seq == nil {
		return nil
	}
	err := t.seq.Close()
	t.seq = nil
	return err
}

// PrefixReady reports whether this request produced a complete prompt prefix
// that can be cached. The returned slices are owned by the task's cache entry
// after Insert.
func (t *generationTask) PrefixReady() ([]int32, []byte, []byte, bool) {
	if !t.promptDone || !t.snapshotOK {
		return nil, nil, nil, false
	}
	if len(t.prompt) == 0 || len(t.promptLogits) == 0 {
		return nil, nil, nil, false
	}
	return t.prompt, t.promptState, t.promptLogits, true
}

func serializeLogits(logits []float32) []byte {
	if len(logits) == 0 {
		return nil
	}
	data := make([]byte, len(logits)*4)
	for i, value := range logits {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(value))
	}
	return data
}

func deserializeLogits(data []byte, vocab int) ([]float32, bool) {
	if len(data) != vocab*4 {
		return nil, false
	}
	logits := make([]float32, vocab)
	for i := range logits {
		logits[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return logits, true
}
