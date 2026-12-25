package httpserver

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/yuuka-ai/yuuka/serving"
)

const defaultStreamQueueCapacity = 64

// streamWriter abstracts SSE output for one streaming request so tests can
// inject blocking or failing writers. Implementations are used by exactly one
// writer goroutine at a time, and never concurrently with the HTTP handler.
type streamWriter interface {
	// role emits the SSE headers and initial assistant role chunk.
	role() error
	// delta emits one content delta chunk and flushes it.
	delta(delta string) error
	// finish emits the terminal finish_reason chunk and [DONE].
	finish(reason string) error
	// fail emits the SSE error payload and [DONE].
	fail(code, message string, status int) error
	// closeAbort tears down the underlying client connection after a write
	// failure or timeout so a wedged peer cannot keep the socket open.
	closeAbort()
}

// httpStreamWriter writes SSE frames to an http.ResponseWriter, applying a
// per-write deadline via http.ResponseController before every Write and Flush
// so a slow or stuck client cannot block indefinitely. The global http.Server
// WriteTimeout is deliberately left zero to avoid killing healthy long streams.
type httpStreamWriter struct {
	w            http.ResponseWriter
	flusher      http.Flusher
	writeTimeout time.Duration
	id           string
	model        string
}

func newHTTPStreamWriter(w http.ResponseWriter, timeout time.Duration) *httpStreamWriter {
	var flusher http.Flusher
	flusher, _ = w.(http.Flusher)
	return &httpStreamWriter{w: w, flusher: flusher, writeTimeout: timeout}
}

func (s *httpStreamWriter) setWriteDeadline() error {
	if s.writeTimeout <= 0 {
		return nil
	}
	err := http.NewResponseController(s.w).SetWriteDeadline(time.Now().Add(s.writeTimeout))
	if err != nil && !errors.Is(err, http.ErrNotSupported) {
		return err
	}
	return nil
}

func (s *httpStreamWriter) flush() error {
	if err := s.setWriteDeadline(); err != nil {
		return err
	}
	if s.flusher != nil {
		s.flusher.Flush()
	}
	return nil
}

func (s *httpStreamWriter) role() error {
	if err := s.setWriteDeadline(); err != nil {
		return err
	}
	s.w.Header().Set("Content-Type", "text/event-stream")
	s.w.Header().Set("Cache-Control", "no-cache")
	s.w.Header().Set("Connection", "keep-alive")
	if err := writeChunk(s.w, s.id, time.Now().Unix(), s.model, map[string]string{"role": "assistant"}, ""); err != nil {
		return err
	}
	return s.flush()
}

func (s *httpStreamWriter) delta(delta string) error {
	if err := s.setWriteDeadline(); err != nil {
		return err
	}
	if err := writeChunk(s.w, s.id, time.Now().Unix(), s.model, map[string]string{"content": delta}, ""); err != nil {
		return err
	}
	return s.flush()
}

func (s *httpStreamWriter) finish(reason string) error {
	if err := s.setWriteDeadline(); err != nil {
		return err
	}
	if err := writeChunk(s.w, s.id, time.Now().Unix(), s.model, nil, reason); err != nil {
		return err
	}
	if _, err := io.WriteString(s.w, "data: [DONE]\n\n"); err != nil {
		return err
	}
	return s.flush()
}

func (s *httpStreamWriter) fail(code, message string, status int) error {
	if err := s.setWriteDeadline(); err != nil {
		return err
	}
	if err := writeSSEError(s.w, s.id, code, message, status); err != nil {
		return err
	}
	if _, err := io.WriteString(s.w, "data: [DONE]\n\n"); err != nil {
		return err
	}
	return s.flush()
}

func (s *httpStreamWriter) closeAbort() {
	rc := http.NewResponseController(s.w)
	if conn, _, err := rc.Hijack(); err == nil && conn != nil {
		_ = conn.Close()
		return
	}
	if c, ok := s.w.(io.Closer); ok {
		_ = c.Close()
	}
}

// pumpStreamDeltas runs on a dedicated writer goroutine consuming the bounded
// producer queue. It writes SSE role and content frames only; terminal frames
// are written by the handler after joining this goroutine, so no two goroutines
// ever touch the http.ResponseWriter concurrently. On a write error or write
// timeout it calls cancel() (which cancels the request context and unblocks any
// producer stuck on a full queue) and closeAbort() before returning the error.
func pumpStreamDeltas(ctx context.Context, cancel context.CancelFunc, events <-chan serving.StreamEvent,
	started <-chan struct{}, sw streamWriter, roleSent func() bool, markRole func()) error {
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-started:
			started = nil
			if !roleSent() {
				if err := sw.role(); err != nil {
					cancel()
					sw.closeAbort()
					return fmt.Errorf("SSE role write failed: %w", err)
				}
				markRole()
			}
		case ev, ok := <-events:
			if !ok {
				return nil
			}
			if ev.Done {
				continue
			}
			var err error
			if !roleSent() {
				if err = sw.role(); err == nil {
					markRole()
				}
			}
			if err == nil && ev.Delta != "" {
				err = sw.delta(ev.Delta)
			}
			if err != nil {
				cancel()
				sw.closeAbort()
				return fmt.Errorf("SSE write failed: %w", err)
			}
		}
	}
}
