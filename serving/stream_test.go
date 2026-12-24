package serving

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
)

func TestStreamQueueBoundedCancelAndClose(t *testing.T) {
	q := NewStreamQueue(2)
	sink := q.Sink(context.Background())
	if err := sink(1, "a"); err != nil {
		t.Fatal(err)
	}
	if err := sink(2, "b"); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	if err := q.Sink(ctx)(3, "c"); !errors.Is(err, context.Canceled) {
		t.Fatalf("full-queue sink error = %v, want context.Canceled", err)
	}
	if time.Since(start) > 50*time.Millisecond {
		t.Fatal("cancelled sink push blocked on a full queue")
	}

	// Start signal is independent of the full data queue and idempotent.
	q.Start()
	q.Start()
	select {
	case <-q.StartCh():
	default:
		t.Fatal("StartCh not closed after Start")
	}
	q.Close(nil)
	q.Close(errors.New("second close must be a no-op"))

	// On a full queue the best-effort terminal event may be omitted, but Close
	// never blocks and the channel must close after delivering all buffered items.
	var deltas []string
	for ev := range q.Events() {
		if ev.Delta != "" {
			deltas = append(deltas, ev.Delta)
		}
	}
	if strings.Join(deltas, "") != "ab" {
		t.Fatalf("drained deltas=%v, want [a b]", deltas)
	}

	q2 := NewStreamQueue(4)
	_ = q2.Sink(context.Background())(7, "x")
	q2.Close(errors.New("boom"))
	var sawDone bool
	for ev := range q2.Events() {
		if ev.Done {
			sawDone = true
			if ev.Err == nil || ev.Err.Error() != "boom" {
				t.Fatalf("terminal error = %v, want boom", ev.Err)
			}
		}
	}
	if !sawDone {
		t.Fatal("expected terminal event on non-full queue")
	}
}

func TestStreamCollectTextModes(t *testing.T) {
	h := newTinyHarness(t)
	m := h.newManager(t, 64, 16, 64, false, scheduler.Config{})
	defer m.Close()

	run := func(name string, stream bool, collect bool) (*Result, string) {
		sampler := samplerFor(t, h.tok.VocabSize())
		var sb strings.Builder
		req := Request{
			ID: name, Prompt: h.prompt(t, "hello"), MaxTokens: 4,
			Sampler: sampler, IgnoreEOS: true, CollectText: collect,
		}
		if stream {
			req.Sink = func(_ int32, delta string) error {
				sb.WriteString(delta)
				return nil
			}
		}
		res, err := m.Generate(context.Background(), req)
		if err != nil {
			t.Fatalf("%s Generate: %v", name, err)
		}
		return res, sb.String()
	}

	streamRes, streamed := run("stream-only", true, false)
	if streamRes.Text != "" || len(streamRes.Tokens) != 0 {
		t.Fatalf("stream-only result accumulated text=%q tokens=%v", streamRes.Text, streamRes.Tokens)
	}
	if streamRes.OutputTokens != 4 || streamRes.FinishReason != "length" {
		t.Fatalf("stream-only output tokens=%d finish=%s, want 4 length", streamRes.OutputTokens, streamRes.FinishReason)
	}
	if streamed == "" {
		t.Fatal("stream-only sink received no deltas")
	}

	collectRes, collectDeltas := run("stream-collect", true, true)
	if collectRes.Text != collectDeltas || collectDeltas == "" || len(collectRes.Tokens) != 4 {
		t.Fatalf("CollectText=true result text=%q deltas=%q tokens=%v", collectRes.Text, collectDeltas, collectRes.Tokens)
	}

	nonStream, _ := run("non-stream", false, false)
	if nonStream.Text == "" || len(nonStream.Tokens) != 4 {
		t.Fatalf("non-stream result text=%q tokens=%v, want full accumulation", nonStream.Text, nonStream.Tokens)
	}
}

// slowOnceBackend blocks inside one Decode call to simulate a long in-flight
// model step that finishes only after its delay.
type slowOnceBackend struct {
	Backend
	delay   time.Duration
	entered chan struct{}
	once    chan struct{} // buffered 1: one permit consumed by the first Decode
}

func (b *slowOnceBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	seq, err := b.Backend.NewSession(table, capacity, position, state)
	if err != nil {
		return nil, err
	}
	return &slowOnceSeq{Sequence: seq, owner: b}, nil
}

type slowOnceSeq struct {
	Sequence
	owner *slowOnceBackend
}

func (s *slowOnceSeq) Decode(token int32) ([]float32, error) {
	select {
	case s.owner.once <- struct{}{}:
		close(s.owner.entered)
		time.Sleep(s.owner.delay)
	default:
	}
	return s.Sequence.Decode(token)
}

func TestGenerateCancelBoundedGraceReleasesKV(t *testing.T) {
	h := newTinyHarness(t)
	base, err := newTestQwen35Backend(h.model, "cancel-grace-test", 64, 16)
	if err != nil {
		t.Fatal(err)
	}
	sb := &slowOnceBackend{
		Backend: base, delay: 350 * time.Millisecond,
		entered: make(chan struct{}), once: make(chan struct{}, 1),
	}
	m, err := NewManager(sb, h.tok, Options{
		ContextSize: 64,
		CancelGrace: 40 * time.Millisecond,
		Scheduler:   scheduler.Config{MaxActive: 1, MaxQueue: 4},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	type out struct {
		res *Result
		err error
	}
	done := make(chan out, 1)
	go func() {
		res, err := m.Generate(ctx, Request{
			ID: "slow-cancel", Prompt: h.prompt(t, "Hello"), MaxTokens: 16,
			IgnoreEOS: true, Sink: func(int32, string) error { return nil },
		})
		done <- out{res, err}
	}()

	select {
	case <-sb.entered:
	case <-time.After(3 * time.Second):
		t.Fatal("decode never entered slow step")
	}
	cancelAt := time.Now()
	cancel()
	var got out
	select {
	case got = <-done:
	case <-time.After(220 * time.Millisecond):
		t.Fatal("Generate did not return within cancel grace before slow step finished")
	}
	if elapsed := time.Since(cancelAt); elapsed < 25*time.Millisecond {
		t.Fatalf("Generate returned in %v, expected it to wait for the 40ms grace", elapsed)
	}
	if !errors.Is(got.err, context.Canceled) {
		t.Fatalf("cancel grace error = %v, want wrapping context.Canceled", got.err)
	}
	// Scheduler-owned cleanup must still release the task and KV after the step.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		mt := m.Metrics()
		if mt.KV.Used == 0 && mt.Scheduler.Active == 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if mt := m.Metrics(); mt.KV.Used != 0 || mt.Scheduler.Active != 0 {
		t.Fatalf("KV/active not released after grace timeout: %+v", mt)
	}
	// A subsequent request on the same manager must succeed cleanly.
	res, err := m.Generate(context.Background(), Request{
		ID: "after-cancel", Prompt: h.prompt(t, "Next"), MaxTokens: 3, IgnoreEOS: true,
	})
	if err != nil || res.OutputTokens != 3 {
		t.Fatalf("post-cancel request = (%v, %v), want 3 tokens", res, err)
	}
}
