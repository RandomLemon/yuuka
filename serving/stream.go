package serving

import (
	"context"
	"sync"
)

// StreamEvent is one item on a request's bounded outbound stream queue.
// Deltas carry Token and Delta; a terminal event has Done=true and is enqueued
// best-effort before the channel is closed. Consumers must drain Events()
// until the channel closes.
type StreamEvent struct {
	Token int32
	Delta string
	Done  bool
	Err   error
}

// StreamQueue is a bounded per-request outbound queue that decouples the
// scheduler goroutine from slow streaming consumers (such as HTTP response
// writers). Only the producer side closes the channel via Close, and Close is
// idempotent.
type StreamQueue struct {
	ch        chan StreamEvent
	startCh   chan struct{}
	startOnce sync.Once
	closeOnce sync.Once
}

// NewStreamQueue creates a queue with the given event capacity. Capacities
// below one use 64 events.
func NewStreamQueue(capacity int) *StreamQueue {
	if capacity < 1 {
		capacity = 64
	}
	return &StreamQueue{ch: make(chan StreamEvent, capacity), startCh: make(chan struct{})}
}

// Events returns the receive-only channel closed by the producer on Close.
// All buffered events are delivered before the closed state is observed.
func (q *StreamQueue) Events() <-chan StreamEvent { return q.ch }

// Sink returns a Request.Sink callback that enqueues text deltas into the
// bounded queue. When the queue is full it waits until space is available or
// ctx is done, so a blocked consumer cannot deadlock a cancelled request.
func (q *StreamQueue) Sink(ctx context.Context) func(token int32, delta string) error {
	return func(token int32, delta string) error {
		if delta == "" {
			return nil
		}
		ev := StreamEvent{Token: token, Delta: delta}
		select {
		case q.ch <- ev:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// StartCh returns a channel that is closed once Start is called. It is
// independent of the data channel so calling Start from a Submitted callback
// can never race with Close on the data channel or send on a closed channel.
func (q *StreamQueue) StartCh() <-chan struct{} { return q.startCh }

// Start closes StartCh() exactly once. It never blocks and never touches the
// data channel, so it is safe to call concurrently with task completion.
func (q *StreamQueue) Start() {
	q.startOnce.Do(func() { close(q.startCh) })
}

// Close enqueues a best-effort terminal event (Done=true, Err=err) and closes
// Events(). Only the producer side (the task on Close, or the caller that
// submitted the request if no task was created) calls Close; it is safe to
// call multiple times.
func (q *StreamQueue) Close(err error) {
	q.closeOnce.Do(func() {
		select {
		case q.ch <- StreamEvent{Done: true, Err: err}:
		default:
		}
		close(q.ch)
	})
}
