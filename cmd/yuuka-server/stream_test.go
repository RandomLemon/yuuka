package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeConnWriter simulates an http.ResponseWriter whose Write blocks until its
// write deadline expires, like a slow TCP peer with a net deadline.
type fakeConnWriter struct {
	mu           sync.Mutex
	header       http.Header
	status       int
	deadline     time.Time
	blockWrites  bool
	failOnWrite  int
	writes       int
	aborted      atomic.Bool
	writeStarted chan struct{}
	once         sync.Once
}

func newFakeConnWriter(block bool, failOnWrite int) *fakeConnWriter {
	return &fakeConnWriter{
		header: http.Header{}, blockWrites: block, failOnWrite: failOnWrite,
		writeStarted: make(chan struct{}),
	}
}

func (f *fakeConnWriter) Header() http.Header { return f.header }
func (f *fakeConnWriter) WriteHeader(code int) {
	f.mu.Lock()
	f.status = code
	f.mu.Unlock()
}
func (f *fakeConnWriter) SetWriteDeadline(t time.Time) error {
	f.mu.Lock()
	f.deadline = t
	f.mu.Unlock()
	return nil
}

func (f *fakeConnWriter) writeOnce() error {
	f.mu.Lock()
	f.writes++
	n := f.writes
	block := f.blockWrites
	f.mu.Unlock()
	if n == 1 {
		f.once.Do(func() { close(f.writeStarted) })
	}
	if f.failOnWrite > 0 && n >= f.failOnWrite {
		return errors.New("simulated client write failure")
	}
	if block {
		for {
			f.mu.Lock()
			d := f.deadline
			f.mu.Unlock()
			remain := time.Until(d)
			if remain <= 0 {
				return errors.New("i/o timeout: write deadline exceeded")
			}
			time.Sleep(remain)
		}
	}
	return nil
}

func (f *fakeConnWriter) Write(p []byte) (int, error) {
	if err := f.writeOnce(); err != nil {
		return 0, err
	}
	return len(p), nil
}

func (f *fakeConnWriter) Flush() {}

func (f *fakeConnWriter) Close() error { f.aborted.Store(true); return nil }

func TestSlowStreamWriterDoesNotBlockOthersAndTimesOut(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.qwen35, "slow-writer-test", 128, 8)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWith(t, slowBackend{Backend: base, delay: 5 * time.Millisecond}, tok, model)
	s.streamWriteTimeout = 250 * time.Millisecond

	fake := newFakeConnWriter(true, 0)
	s.newStreamWriter = func(w http.ResponseWriter, timeout time.Duration) streamWriter {
		if w.Header().Get("X-Internal-Slow-Writer") == "1" {
			return newHTTPStreamWriter(fake, timeout)
		}
		return newHTTPStreamWriter(w, timeout)
	}

	httpServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Test-Slow-Writer") == "1" {
			w.Header().Set("X-Internal-Slow-Writer", "1")
		}
		s.handleChat(w, r)
	}))
	defer httpServer.Close()

	slowDone := make(chan struct{})
	go func() {
		defer close(slowDone)
		req, _ := http.NewRequest(http.MethodPost, httpServer.URL+"/v1/chat/completions",
			bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":64,"temperature":0,"stream":true}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Test-Slow-Writer", "1")
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()

	select {
	case <-fake.writeStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("slow stream never entered blocked write")
	}

	// While one SSE client is blocked in Write, other non-stream and stream
	// requests must still complete well within their timeouts.
	otherStart := time.Now()
	resp, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0}`))
	if err != nil {
		t.Fatalf("other non-stream request failed: %v", err)
	}
	_, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("other non-stream status = %d, want 200", resp.StatusCode)
	}

	resp2, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("other stream status = %d, want 200", resp2.StatusCode)
	}
	if time.Since(otherStart) > 2*time.Second {
		t.Fatalf("other requests took %v while one SSE writer was blocked", time.Since(otherStart))
	}

	// The blocked writer's 250ms write deadline must fire, cancel generation,
	// abort the connection, and let the handler exit.
	select {
	case <-slowDone:
	case <-time.After(3 * time.Second):
		t.Fatal("blocked stream handler did not exit after write timeout")
	}
	if !fake.aborted.Load() {
		t.Fatal("write timeout did not close/abort the client connection")
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mt := s.manager.Metrics()
		if mt.KV.Used == 0 && mt.Scheduler.Active == 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if mt := s.manager.Metrics(); mt.KV.Used != 0 || mt.Scheduler.Active != 0 {
		t.Fatalf("slow stream leaked scheduler/KV state: %+v", mt)
	}
	if s.manager.Metrics().Scheduler.Cancelled == 0 {
		t.Fatal("slow stream write timeout did not record a cancellation")
	}
}

func TestHTTPStreamWriterSetsDeadlineAndAborts(t *testing.T) {
	fake := newFakeConnWriter(true, 0)
	sw := newHTTPStreamWriter(fake, 120*time.Millisecond)
	start := time.Now()
	err := sw.role()
	if err == nil {
		t.Fatal("httpStreamWriter.role succeeded on blocked writer")
	}
	if time.Since(start) > time.Second {
		t.Fatalf("httpStreamWriter blocked %v past write deadline", time.Since(start))
	}
	sw.closeAbort()
}

func TestStreamWriteErrorCancelsAndJoins(t *testing.T) {
	fake := newFakeConnWriter(false, 3) // fail after role chunk + first flush/write
	s := newTestServer(t)
	s.streamWriteTimeout = time.Second
	s.newStreamWriter = func(w http.ResponseWriter, timeout time.Duration) streamWriter {
		return newHTTPStreamWriter(fake, timeout)
	}

	before := runtime.NumGoroutine()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"temperature":0,"stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.handleChat(rec, req)
	}()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("handleChat did not join writer after write error")
	}
	if !fake.aborted.Load() {
		t.Fatal("write error did not abort connection")
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mt := s.manager.Metrics()
		if mt.KV.Used == 0 && mt.Scheduler.Active == 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if mt := s.manager.Metrics(); mt.KV.Used != 0 || mt.Scheduler.Active != 0 {
		t.Fatalf("write error leaked scheduler/KV state: %+v", mt)
	}
	deadline = time.Now().Add(2 * time.Second)
	for runtime.NumGoroutine() > before+4 && time.Now().Before(deadline) {
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
	}
	if diff := runtime.NumGoroutine() - before; diff > 4 {
		t.Fatalf("goroutine leak after write error: before=%d after=%d", before, runtime.NumGoroutine())
	}
}

func TestStreamClientDisconnectJoinsGoroutines(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.qwen35, "stream-disc-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWith(t, slowBackend{Backend: base, delay: 20 * time.Millisecond}, tok, model)
	httpServer := httptest.NewServer(s.routes())
	defer httpServer.Close()

	before := runtime.NumGoroutine()
	for i := 0; i < 5; i++ {
		ctx, cancel := context.WithCancel(context.Background())
		body := `{"messages":[{"role":"user","content":"hello"}],"max_tokens":40,"temperature":0,"stream":true}`
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, httpServer.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			cancel()
			t.Fatal(err)
		}
		br := bufio.NewReader(resp.Body)
		if _, err := br.ReadString('\n'); err != nil {
			cancel()
			resp.Body.Close()
			t.Fatalf("read first SSE line: %v", err)
		}
		cancel()
		resp.Body.Close()
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		mt := s.manager.Metrics()
		if mt.KV.Used == 0 && mt.Scheduler.Active == 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	deadline = time.Now().Add(3 * time.Second)
	for runtime.NumGoroutine() > before+6 && time.Now().Before(deadline) {
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
	}
	if diff := runtime.NumGoroutine() - before; diff > 6 {
		t.Fatalf("goroutine leak after client disconnects: before=%d after=%d", before, runtime.NumGoroutine())
	}
}

func TestPprofSeparatedAndHTTPServerTimeouts(t *testing.T) {
	s := newTestServer(t)
	biz := httptest.NewServer(s.routes())
	defer biz.Close()
	resp, err := http.Get(biz.URL + "/debug/pprof/")
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("business mux /debug/pprof/ status = %d, want 404", resp.StatusCode)
	}

	prof := httptest.NewServer(newPprofMux())
	defer prof.Close()
	presp, err := http.Get(prof.URL + "/debug/pprof/")
	if err != nil {
		t.Fatal(err)
	}
	pbody, _ := io.ReadAll(presp.Body)
	presp.Body.Close()
	if presp.StatusCode != http.StatusOK || !strings.Contains(string(pbody), "Types of profiles") {
		t.Fatalf("separate pprof server status=%d body=%.80q", presp.StatusCode, pbody)
	}

	srv := newHTTPServer("127.0.0.1:0", s.routes(), httpServerOptions{
		ReadHeaderTimeout: 3 * time.Second,
		ReadTimeout:       15 * time.Second,
		IdleTimeout:       45 * time.Second,
	})
	if srv.WriteTimeout != 0 {
		t.Fatalf("http.Server.WriteTimeout = %v, want 0 (never truncate long SSE)", srv.WriteTimeout)
	}
	if srv.ReadHeaderTimeout != 3*time.Second || srv.ReadTimeout != 15*time.Second || srv.IdleTimeout != 45*time.Second {
		t.Fatalf("http.Server timeouts = %+v", srv)
	}
}

func TestShutdownServersBoundedSharedBudget(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.qwen35, "shutdown-budget-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	// Manager with uncooperative slow Decode (80ms) so Shutdown with 40ms budget
	// returns context.DeadlineExceeded promptly instead of hanging.
	s := newTestServerWith(t, slowBackend{Backend: base, delay: 80 * time.Millisecond}, tok, model)
	s.manager.Metrics()

	mux := http.NewServeMux()
	mux.HandleFunc("/slow", func(w http.ResponseWriter, r *http.Request) {
		// Handler ignores request cancellation briefly, longer than shutdown budget.
		time.Sleep(400 * time.Millisecond)
		w.WriteHeader(http.StatusOK)
	})
	httpSrv := newHTTPServer("127.0.0.1:0", mux, httpServerOptions{ReadHeaderTimeout: time.Second})
	serveErr := make(chan error, 1)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	httpSrv.Addr = ln.Addr().String()
	go func() { serveErr <- httpSrv.Serve(ln) }()

	// Fire a slow HTTP request that ignores cancellation.
	clientDone := make(chan struct{})
	go func() {
		defer close(clientDone)
		resp, err := http.Get("http://" + ln.Addr().String() + "/slow")
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()
	time.Sleep(30 * time.Millisecond)

	start := time.Now()
	err = shutdownServers(httpSrv, serveErr, s.manager, 60*time.Millisecond)
	elapsed := time.Since(start)
	if elapsed > 500*time.Millisecond {
		t.Fatalf("shutdownServers took %v with 60ms budget", elapsed)
	}
	if err == nil {
		t.Fatal("expected deadline errors from bounded shutdown")
	}
}
