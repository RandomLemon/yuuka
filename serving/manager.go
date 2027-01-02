package serving

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sync"
	"sync/atomic"
	"time"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

var (
	// ErrContextLength reports a prompt plus output budget beyond the configured
	// context or KV capacity.
	ErrContextLength = errors.New("serving: context length exceeded")
	// ErrMTPCapacity reports that the MTP per-session checkpoint and draft-state
	// budget cannot admit another request.
	ErrMTPCapacity = errors.New("serving: MTP checkpoint budget exhausted")
	// ErrMTPUnsupported reports an MTP request on a backend, session, or server
	// configuration that does not provide MTP speculative decoding. It is a
	// client/configuration error (HTTP 400 unsupported_parameter), not capacity
	// exhaustion (ErrMTPCapacity, HTTP 503) or a 500 generation failure.
	ErrMTPUnsupported = errors.New("serving: MTP speculative decode is not supported")
)

// Manager owns the scheduler, allocator, prefix cache, and backend for one
// loaded model. It is safe for concurrent Generate calls.
type Manager struct {
	backend Backend
	tok     *tokenizer.Tokenizer
	alloc   *memory.Allocator
	cache   *memory.PrefixCache
	sched   *scheduler.Scheduler
	opts    Options
	model   string

	mtpBackend       MTPBackend
	mtpSessionBytes  uint64
	mtpMu            sync.Mutex
	mtpReservedBytes uint64
	mtpDraftTokens   atomic.Uint64
	mtpAcceptedDraft atomic.Uint64
	cancelGrace      time.Duration
	teardownErrors   atomic.Uint64

	reserveMu      sync.Mutex
	reservedBlocks int

	mu        sync.Mutex
	started   bool
	closed    bool
	runCancel context.CancelFunc
	done      chan struct{}
	closeOnce sync.Once
	closeDone chan struct{}
	closeErr  error
}

const prefixTagMTP = "mtp"

type managerBudget struct{ m *Manager }

func (b managerBudget) CheckAdmission(prompt, output int) error {
	return b.m.CheckAdmission(prompt, output)
}

func (b managerBudget) ReserveAdmission(prompt, output int) (func(), error) {
	return b.m.ReserveAdmission(prompt, output)
}

// NewManager validates the backend geometry and builds the scheduler.
func NewManager(backend Backend, tok *tokenizer.Tokenizer, opts Options) (*Manager, error) {
	if backend == nil || tok == nil {
		return nil, fmt.Errorf("serving: backend and tokenizer are required")
	}
	if tok.VocabSize() != backend.VocabSize() {
		return nil, fmt.Errorf("serving: tokenizer vocabulary %d does not match backend %d",
			tok.VocabSize(), backend.VocabSize())
	}
	bs := backend.BlockSize()
	if bs <= 0 {
		return nil, fmt.Errorf("serving: backend block size must be positive")
	}
	capacity := backend.Allocator().Blocks() * bs
	if opts.ContextSize <= 0 {
		opts.ContextSize = capacity
	} else if opts.ContextSize > capacity {
		return nil, fmt.Errorf("%w: context size %d exceeds the %d positions the KV pool maps",
			ErrContextLength, opts.ContextSize, capacity)
	}
	grace := opts.CancelGrace
	if grace <= 0 {
		grace = 5 * time.Second
	}
	m := &Manager{
		backend:     backend,
		tok:         tok,
		alloc:       backend.Allocator(),
		opts:        opts,
		model:       backend.ModelKey(),
		cancelGrace: grace,
	}
	if mb, ok := backend.(MTPBackend); ok && mb.MTPAvailable() {
		if bytes := mb.MTPSessionBytes(); bytes > 0 {
			m.mtpBackend = mb
			m.mtpSessionBytes = bytes
		}
	}
	if opts.PrefixEnabled {
		m.cache = memory.NewPrefixCache(m.alloc, memory.PrefixConfig{
			Key:           backend.ModelKey(),
			MaxEntries:    opts.PrefixEntries,
			MaxBlocks:     opts.PrefixCapacityBlocks,
			MaxStateBytes: opts.PrefixStateBytes,
		})
	}
	cfg := opts.Scheduler
	cfg.Budget = managerBudget{m: m}
	sched, err := scheduler.New(cfg)
	if err != nil {
		return nil, err
	}
	m.sched = sched
	return m, nil
}

// Start launches the scheduler loop. It must be called before Generate.
func (m *Manager) Start(parent context.Context) error {
	if parent == nil {
		parent = context.Background()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("serving: manager is closed")
	}
	if m.started {
		return fmt.Errorf("serving: manager already started")
	}
	ctx, cancel := context.WithCancel(parent)
	m.runCancel = cancel
	m.done = make(chan struct{})
	m.started = true
	go func() {
		defer close(m.done)
		m.sched.Run(ctx)
	}()
	return nil
}

// Close stops admission, cancels or drains remaining work, and releases the
// backend. It is idempotent and waits without a bound for in-flight work to
// drain; CloseContext bounds that wait.
func (m *Manager) Close() error {
	return m.CloseContext(context.Background())
}

// CloseContext is Close bounded by ctx. Teardown runs once in a background
// goroutine; CloseContext returns the joined teardown error when it completes
// before ctx expires, or ctx.Err() when the budget expires first. After expiry
// the drain keeps running and a later Close/CloseContext joins it.
func (m *Manager) CloseContext(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	m.closeOnce.Do(func() {
		m.closeDone = make(chan struct{})
		go m.closeLoop()
	})
	select {
	case <-m.closeDone:
		return m.closeErr
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (m *Manager) closeLoop() {
	m.mu.Lock()
	m.closed = true
	started := m.started
	cancel := m.runCancel
	done := m.done
	m.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	// sched.Close is safe and non-blocking whether or not Start was called.
	closeErr := m.sched.Close()
	if started && done != nil {
		<-done
	}
	if m.cache != nil {
		closeErr = errors.Join(closeErr, m.cache.Purge())
	}
	if m.backend != nil {
		closeErr = errors.Join(closeErr, m.backend.Close())
	}
	if closeErr != nil {
		m.teardownErrors.Add(1)
		log.Printf("serving: teardown error phase=close error=%v", closeErr)
	}
	m.closeErr = closeErr
	close(m.closeDone)
}

// noteTeardownError records an observable teardown failure without changing
// request response semantics.
func (m *Manager) noteTeardownError(phase string, err error) {
	if err == nil {
		return
	}
	m.teardownErrors.Add(1)
	log.Printf("serving: teardown error phase=%s error=%v", phase, err)
}

// releaseBlocksBestEffort releases allocator block references and aggregates
// every release failure so block-table teardown is observable.
func (m *Manager) releaseBlocksBestEffort(phase string, ids []int) error {
	var errs []error
	for _, id := range ids {
		if err := m.alloc.Release(id); err != nil {
			errs = append(errs, fmt.Errorf("serving: %s release block %d: %w", phase, id, err))
		}
	}
	return errors.Join(errs...)
}

// Shutdown stops admission and waits for active requests to finish, cancelling
// them at the deadline. On deadline expiry it returns ctx.Err() promptly while
// the scheduler finishes releasing cancelled tasks in the background; Close
// joins that drain via sched.Close. Start after Close always fails with an
// explicit error.
func (m *Manager) Shutdown(ctx context.Context) error {
	m.mu.Lock()
	started := m.started
	m.mu.Unlock()
	if !started {
		return nil
	}
	return m.sched.Shutdown(ctx)
}

// mtpBudgetRelease owns one admitted MTP request's checkpoint budget
// reservation. Ownership starts with the Generate call and transfers to the
// managed task once the task is built, so the reservation lifetime matches the
// task/KV lifetime and is never released while an in-flight model step still
// references the checkpoint. Release is idempotent.
type mtpBudgetRelease struct {
	m        *Manager
	mu       sync.Mutex
	released bool
	owned    bool
}

func (r *mtpBudgetRelease) bindTask(t *managedTask) {
	r.mu.Lock()
	if r.released {
		r.mu.Unlock()
		return
	}
	r.owned = true
	r.mu.Unlock()
	t.mtpRelease = r
}

// releaseIfUnowned releases the reservation when a request failed before its
// managed task took ownership (submit rejection, build failure, or a grace
// expiry before the task was built). Once bound, the task Close path is the
// sole release owner.
func (r *mtpBudgetRelease) releaseIfUnowned() {
	r.mu.Lock()
	if r.released || r.owned {
		r.mu.Unlock()
		return
	}
	r.released = true
	r.mu.Unlock()
	r.m.releaseMTP()
}

func (r *mtpBudgetRelease) release() {
	r.mu.Lock()
	if r.released {
		r.mu.Unlock()
		return
	}
	r.released = true
	r.mu.Unlock()
	r.m.releaseMTP()
}

// reserveMTP reserves one MTP session's checkpoint and draft-state bytes
// against the configured aggregate budget.
func (m *Manager) reserveMTP() error {
	if m.mtpBackend == nil || m.mtpSessionBytes == 0 {
		return fmt.Errorf("%w: backend does not expose an MTP draft block", ErrMTPUnsupported)
	}
	budget := m.opts.MTPCheckpointBudgetBytes
	if budget == 0 {
		return fmt.Errorf("%w: MTP checkpoint budget is not configured on this server", ErrMTPUnsupported)
	}
	m.mtpMu.Lock()
	defer m.mtpMu.Unlock()
	if m.mtpSessionBytes > budget || m.mtpReservedBytes > budget-m.mtpSessionBytes {
		return fmt.Errorf("%w: need %d bytes, reserved %d of %d",
			ErrMTPCapacity, m.mtpSessionBytes, m.mtpReservedBytes, budget)
	}
	m.mtpReservedBytes += m.mtpSessionBytes
	return nil
}

func (m *Manager) releaseMTP() {
	m.mtpMu.Lock()
	if m.mtpSessionBytes <= m.mtpReservedBytes {
		m.mtpReservedBytes -= m.mtpSessionBytes
	} else {
		m.mtpReservedBytes = 0
	}
	m.mtpMu.Unlock()
}

// CheckAdmission performs the non-mutating single-request admission check.
// Concurrent queue/admission admission in the scheduler uses ReserveAdmission
// via the scheduler's ReservingBudget interface so reservations are atomic
// against oversubscription. A possible prefix-cache hit never reduces the
// estimate; cached blocks are reclaimed by allocator eviction under pressure.
func (m *Manager) CheckAdmission(promptTokens, outputTokens int) error {
	if promptTokens <= 0 {
		return fmt.Errorf("%w: empty prompt", scheduler.ErrCapacity)
	}
	if outputTokens <= 0 {
		return fmt.Errorf("%w: output budget must be positive", scheduler.ErrCapacity)
	}
	positions := promptTokens + outputTokens
	if positions > m.opts.ContextSize {
		return fmt.Errorf("%w: %d positions exceed context %d",
			ErrContextLength, positions, m.opts.ContextSize)
	}
	blocks := (positions + m.backend.BlockSize() - 1) / m.backend.BlockSize()
	if blocks > m.alloc.Blocks() {
		return fmt.Errorf("%w: %d blocks exceed pool %d",
			scheduler.ErrCapacity, blocks, m.alloc.Blocks())
	}
	return nil
}

// Generate runs one request to completion. The sink is invoked with text
// deltas from the scheduler goroutine. A non-nil error may accompany a partial
// Result when generation failed or was cancelled.
func (m *Manager) Generate(ctx context.Context, req Request) (*Result, error) {
	arrival := time.Now()
	if ctx == nil {
		ctx = context.Background()
	}
	if len(req.Prompt) == 0 {
		return nil, fmt.Errorf("serving: prompt must not be empty")
	}
	if req.MaxTokens <= 0 {
		return nil, fmt.Errorf("serving: max tokens must be positive")
	}
	if len(req.Prompt) >= m.opts.ContextSize {
		return nil, fmt.Errorf("%w: prompt %d exceeds context %d",
			ErrContextLength, len(req.Prompt), m.opts.ContextSize)
	}
	maxTokens := min(req.MaxTokens, m.opts.ContextSize-len(req.Prompt))
	sampler := req.Sampler
	if sampler == nil {
		var err error
		sampler, err = engine.NewSampler(engine.SamplerConfig{}, m.backend.VocabSize())
		if err != nil {
			return nil, err
		}
	}
	req.MaxTokens = maxTokens
	req.Sampler = sampler

	var mtpRelease *mtpBudgetRelease
	if req.MTP != nil {
		if !sampler.Greedy() {
			return nil, fmt.Errorf("serving: MTP speculative decode requires greedy sampling")
		}
		if maxDraft := engine.NormalizeMaxDraft(req.MTP.MaxDraft); maxDraft != req.MTP.MaxDraft {
			req.MTP = &MTPOptions{MaxDraft: maxDraft}
		}
		if err := m.reserveMTP(); err != nil {
			return nil, err
		}
		mtpRelease = &mtpBudgetRelease{m: m}
		defer mtpRelease.releaseIfUnowned()
	}

	var built *managedTask
	sub := scheduler.Submission{
		ID:           req.ID,
		PromptTokens: len(req.Prompt),
		MaxOutput:    maxTokens,
		Build: func(context.Context) (scheduler.Task, error) {
			task, err := m.build(req, maxTokens, arrival)
			if err != nil {
				return nil, err
			}
			if mtpRelease != nil {
				mtpRelease.bindTask(task)
			}
			built = task
			// Fired only after KV block table allocation and sequence creation
			// succeed, so HTTP SSE headers can safely commit here. Runs on the
			// scheduler goroutine and must be non-blocking.
			if req.Submitted != nil {
				req.Submitted()
			}
			return task, nil
		},
	}
	handle, err := m.sched.Submit(ctx, sub)
	if err != nil {
		return nil, err
	}
	select {
	case <-handle.Done():
	case <-ctx.Done():
		handle.Cancel()
		timer := time.NewTimer(m.cancelGrace)
		defer timer.Stop()
		select {
		case <-handle.Done():
		case <-timer.C:
			// The scheduler is still inside an in-flight model step. It owns
			// task.Close (sequence + table release + queue close) and will run
			// it in finishRun as soon as the step returns; never touch task
			// fields concurrently from this goroutine. An MTP budget
			// reservation bound to the managed task stays held until the task
			// closes, which happens before Handle.Done closes.
			return nil, fmt.Errorf("serving: cancellation cleanup grace %s exceeded: %w",
				m.cancelGrace, ctx.Err())
		}
	}
	if built == nil {
		if err := handle.Err(); err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("serving: request finished before task construction")
	}
	result := built.result()
	result.QueueWait = handle.QueueWait()
	result.FinishReason = handle.FinishReason()
	if err := handle.Err(); err != nil {
		return result, err
	}
	return result, nil
}

// ReserveAdmission atomically checks and reserves worst-case KV blocks for a
// prompt + output budget against the total KV pool (active + queued reservations
// included). It returns an idempotent release function. When the reservation
// would exceed the pool it returns an error matching scheduler.ErrCapacity
// (without mutating reserved blocks).
func (m *Manager) ReserveAdmission(promptTokens, outputTokens int) (func(), error) {
	if err := m.CheckAdmission(promptTokens, outputTokens); err != nil {
		return nil, err
	}
	bs := m.backend.BlockSize()
	blocks := (promptTokens + outputTokens + bs - 1) / bs
	pool := m.alloc.Blocks()
	m.reserveMu.Lock()
	if blocks > pool || m.reservedBlocks > pool-blocks {
		cur := m.reservedBlocks
		m.reserveMu.Unlock()
		return nil, fmt.Errorf("%w: KV reservation of %d blocks exceeds free reservation budget (reserved %d of %d blocks)",
			scheduler.ErrCapacity, blocks, cur, pool)
	}
	m.reservedBlocks += blocks
	m.reserveMu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			m.reserveMu.Lock()
			m.reservedBlocks -= blocks
			m.reserveMu.Unlock()
		})
	}, nil
}

// build allocates the request block table, attaches a prefix hit, and creates
// the backend sequence.
func (m *Manager) build(req Request, maxTokens int, started time.Time) (*managedTask, error) {
	table := memory.NewTable(m.alloc)
	cached := 0
	var state []byte
	var logits []float32
	if m.cache != nil {
		if req.MTP == nil {
			if match := m.cache.Lookup(req.Prompt); match != nil {
				var ok bool
				cached, state, logits, ok = m.applyPrefix(table, match, false)
				if !ok {
					cached = 0
					state = nil
					logits = nil
				}
			}
		} else if m.mtpBackend != nil {
			// Filter by MTP readiness during lookup so a longer plain-only
			// cached prefix never hides a shorter reusable MTP prefix.
			if match := m.cache.LookupFiltered(req.Prompt, m.mtpBackend.MTPPrefixReady); match != nil {
				var ok bool
				// A backend resume that may write into the last cached position
				// needs the last full cached block private even when it is full.
				cached, state, logits, ok = m.applyPrefix(table, match,
					m.mtpBackend.MTPResumeMutatesLastBlock())
				if !ok {
					cached = 0
					state = nil
					logits = nil
				}
			}
		}
	}
	needed := len(req.Prompt) + maxTokens
	if err := table.Cover(needed); err != nil {
		rerr := table.Release()
		m.noteTeardownError("build table release", rerr)
		return nil, errors.Join(fmt.Errorf("%w: allocate %d positions: %w",
			scheduler.ErrCapacity, needed, err), rerr)
	}
	capacity := table.Bytes()
	if capacity > m.opts.ContextSize {
		capacity = m.opts.ContextSize
	}
	seq, err := m.backend.NewSession(table, capacity, cached, state)
	if err != nil {
		if rerr := table.Release(); rerr != nil {
			m.noteTeardownError("build table release", rerr)
			err = errors.Join(err, rerr)
		}
		return nil, err
	}
	var mtp MTPSequence
	mtpMaxDraft := 0
	if req.MTP != nil {
		spec, ok := seq.(MTPSequence)
		if !ok || !spec.MTPAvailable() {
			closeErr := seq.Close()
			rerr := table.Release()
			if rerr != nil {
				m.noteTeardownError("build table release", rerr)
			}
			return nil, errors.Join(fmt.Errorf("%w: backend sequence does not support MTP speculative decode", ErrMTPUnsupported), closeErr, rerr)
		}
		mtp = spec
		mtpMaxDraft = engine.NormalizeMaxDraft(req.MTP.MaxDraft)
	}
	task := newGenerationTask(req.ID, req.Prompt, maxTokens, seq, req.Sampler, m.tok,
		req.StopTokens, req.StopStrings, req.IgnoreEOS, m.cache != nil, logits, state, cached, req.Sink,
		started, mtp, mtpMaxDraft, req.CollectText || req.Sink == nil, req.StreamQueue, backendDefaultStops(m.backend))
	return &managedTask{generationTask: task, manager: m, table: table}, nil
}

// applyPrefix transfers a cache match into the table. Full blocks are shared;
// a partial trailing block is copied so the request can write past the cached
// prompt without corrupting the cache. When copyLast is set, the last full
// block is also copied so a backend resume that may write into the last cached
// position does not modify shared cached blocks. On failure every match
// reference is released and the table is unchanged.
func (m *Manager) applyPrefix(table *memory.Table, match *memory.Match, copyLast bool) (int, []byte, []float32, bool) {
	blocks := match.TakeBlocks()
	logits, valid := deserializeLogits(match.Logits, m.backend.VocabSize())
	bs := m.backend.BlockSize()
	full := len(match.Tokens) / bs
	partial := len(match.Tokens)%bs != 0
	expected := full
	if partial {
		expected++
	}
	if !valid || len(match.Tokens) == 0 || len(blocks) != expected {
		m.noteTeardownError("applyPrefix release", m.releaseBlocksBestEffort("applyPrefix", blocks))
		return 0, nil, nil, false
	}
	copyIndex := -1
	if partial {
		copyIndex = full
	} else if copyLast && full > 0 {
		copyIndex = full - 1
	}
	var copyID = -1
	if copyIndex >= 0 {
		id, err := m.alloc.Acquire()
		if err != nil {
			m.noteTeardownError("applyPrefix release", m.releaseBlocksBestEffort("applyPrefix", blocks))
			return 0, nil, nil, false
		}
		if err := m.backend.CopyBlock(id, blocks[copyIndex]); err != nil {
			m.noteTeardownError("applyPrefix release", m.releaseBlocksBestEffort("applyPrefix", append([]int{id}, blocks...)))
			return 0, nil, nil, false
		}
		copyID = id
	}
	shared := make([]int, 0, len(blocks)+1)
	if copyIndex >= 0 {
		shared = append(shared, blocks[:copyIndex]...)
		shared = append(shared, copyID)
	} else {
		shared = append(shared, blocks...)
	}
	if err := table.Share(shared); err != nil {
		// Share validated the whole slice before appending, so no block was
		// transferred.
		toRelease := append([]int(nil), blocks...)
		if copyID >= 0 {
			toRelease = append(toRelease, copyID)
		}
		m.noteTeardownError("applyPrefix release", m.releaseBlocksBestEffort("applyPrefix", toRelease))
		return 0, nil, nil, false
	}
	if copyID >= 0 {
		if rerr := m.releaseBlocksBestEffort("applyPrefix", blocks[copyIndex:]); rerr != nil {
			m.noteTeardownError("applyPrefix release", rerr)
		}
	}
	return len(match.Tokens), match.State, logits, true
}

// EffectiveConfig returns the effective runtime configuration summary,
// combining manager-level limits and the backend's EffectiveConfigReporter map.
func (m *Manager) EffectiveConfig() map[string]any {
	out := map[string]any{
		"context_size": m.opts.ContextSize,
		"block_size":   m.backend.BlockSize(),
		"kv_blocks":    m.alloc.Blocks(),
		"max_active":   m.sched.Limits().MaxActive,
		"max_queue":    m.sched.Limits().MaxQueue,
		"prefix_cache": m.cache != nil,
	}
	if reporter, ok := m.backend.(EffectiveConfigReporter); ok {
		for k, v := range reporter.EffectiveConfig() {
			out[k] = v
		}
	}
	return out
}

// Metrics returns a consistent scheduler, KV, and prefix-cache snapshot.
func (m *Manager) Metrics() Metrics {
	out := Metrics{
		Scheduler:  m.sched.Metrics(),
		KV:         m.alloc.Stats(),
		Model:      m.model,
		MaxContext: m.opts.ContextSize,
	}
	if m.cache != nil {
		out.Prefix = m.cache.Stats()
	}
	out.MTP = MTPMetrics{
		DraftTokens:   m.mtpDraftTokens.Load(),
		AcceptedDraft: m.mtpAcceptedDraft.Load(),
	}
	out.TeardownErrors = out.Scheduler.TeardownErrors + m.teardownErrors.Load() + out.Prefix.ReleaseErrors
	return out
}

// Limits returns the effective scheduler, KV, and prefix-cache configuration.
func (m *Manager) Limits() Limits {
	sched := m.sched.Limits()
	out := Limits{
		ContextSize:           m.opts.ContextSize,
		BlockSize:             m.backend.BlockSize(),
		KVBlocks:              m.alloc.Blocks(),
		MaxActive:             sched.MaxActive,
		MaxQueue:              sched.MaxQueue,
		MaxBatch:              sched.MaxBatch,
		PrefillChunk:          sched.PrefillChunk,
		PrefillPerCycle:       sched.PrefillPerCycle,
		DecodePerCycle:        sched.DecodePerCycle,
		RequestTimeoutSeconds: sched.RequestTimeout.Seconds(),
		QueueTimeoutSeconds:   sched.QueueTimeout.Seconds(),
		PrefixEnabled:         m.cache != nil,
	}
	if m.cache != nil {
		stats := m.cache.Stats()
		out.PrefixEntries = stats.MaxEntries
		out.PrefixBlocks = stats.MaxBlocks
	}
	return out
}

// VocabSize returns the model vocabulary size.
func (m *Manager) VocabSize() int { return m.backend.VocabSize() }

// BlockSize returns the KV block size.
func (m *Manager) BlockSize() int { return m.backend.BlockSize() }

// managedTask finalizes prefix caching and releases the request block table
// after the scheduler closes the generation task.
type managedTask struct {
	*generationTask
	manager    *Manager
	table      *memory.Table
	recordMTP  sync.Once
	mtpRelease *mtpBudgetRelease
}

func (t *managedTask) Close() error {
	t.recordMTP.Do(func() {
		t.manager.mtpDraftTokens.Add(uint64(t.mtpDrafted))
		t.manager.mtpAcceptedDraft.Add(uint64(t.mtpAccepted))
	})
	err := t.generationTask.Close()
	err = errors.Join(err, t.manager.finalize(t))
	err = errors.Join(err, t.table.Release())
	if t.mtpRelease != nil {
		t.mtpRelease.release()
	}
	return err
}

// finalize splits the completed prompt prefix out of the block table and
// inserts it into the cache. Cache failure never changes the request result,
// but block release failures are returned so teardown is observable.
func (m *Manager) finalize(t *managedTask) error {
	if m.cache == nil {
		return nil
	}
	tokens, state, logits, ok := t.PrefixReady()
	if !ok {
		return nil
	}
	blocks, err := t.table.SplitPrefix(len(tokens), m.backend.CopyBlock)
	if err != nil {
		return err
	}
	var insertErr error
	if t.mtp != nil {
		// Store MTP envelopes under a separate capability tag so plain inserts
		// for identical tokens never clobber the MTP draft state.
		insertErr = m.cache.InsertTagged(prefixTagMTP, tokens, blocks, state, logits)
	} else {
		insertErr = m.cache.Insert(tokens, blocks, state, logits)
	}
	if insertErr != nil {
		return m.releaseBlocksBestEffort("finalize", blocks)
	}
	return nil
}

func (t *managedTask) result() *Result {
	outcome := t.Outcome()
	var tokens []int32
	var text string
	if t.collectText {
		tokens = append([]int32(nil), t.generated...)
		text = t.text.String()
	}
	return &Result{
		Tokens:         tokens,
		Text:           text,
		PromptTokens:   outcome.PromptTokens,
		OutputTokens:   outcome.GeneratedTokens,
		FinishReason:   outcome.FinishReason,
		TimeToFirst:    outcome.TimeToFirst,
		PrefillTime:    t.prefill,
		DecodeTime:     t.decode,
		SamplingTime:   t.sampling,
		PrefixCacheHit: t.initialHit,
		PrefixTokens:   t.prefixTokens,
		DraftTokens:    t.mtpDrafted,
		AcceptedDraft:  t.mtpAccepted,
	}
}

// backendDefaultStops returns optional model default stops from a backend.
func backendDefaultStops(b Backend) []int32 {
	if p, ok := b.(DefaultStopTokenProvider); ok {
		return p.DefaultStopTokens()
	}
	return nil
}

// PurgePrefixCache invalidates all cached prefix entries and frees their
// references on the underlying KV pool. It is safe to call when prefix caching
// is disabled or the manager is closed.
func (m *Manager) PurgePrefixCache() {
	if m != nil && m.cache != nil {
		if err := m.cache.Purge(); err != nil {
			m.noteTeardownError("purge prefix cache", err)
		}
	}
}

// Done returns the scheduler loop's completion channel, or nil when the
// manager is nil. The channel is closed once the loop goroutine has exited.
func (m *Manager) Done() <-chan struct{} {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	d := m.done
	m.mu.Unlock()
	return d
}
