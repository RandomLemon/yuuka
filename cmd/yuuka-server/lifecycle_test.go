package main

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/internal/modelload"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/serving"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func TestValidateSchedulingLimits(t *testing.T) {
	if err := validateSchedulingLimits(0, 0, 0); err != nil {
		t.Fatalf("explicit zeros rejected: %v", err)
	}
	if err := validateSchedulingLimits(64, 5*time.Minute, 30*time.Second); err != nil {
		t.Fatal(err)
	}
	for _, tc := range [][3]interface{}{
		{-1, time.Second, time.Second},
		{1, -time.Second, time.Second},
		{1, time.Second, -time.Second},
	} {
		if err := validateSchedulingLimits(tc[0].(int), tc[1].(time.Duration), tc[2].(time.Duration)); err == nil {
			t.Fatalf("negative scheduling limit accepted: %v", tc)
		}
	}
}

func TestPprofSeparatedAndHTTPServerTimeouts(t *testing.T) {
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

	srv := newHTTPServer("127.0.0.1:0", http.NewServeMux(), httpServerOptions{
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

// slowBackend delays steps so an HTTP client can cancel mid-generation.
type slowBackend struct {
	serving.Backend
	delay time.Duration
}

func (b slowBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (serving.Sequence, error) {
	seq, err := b.Backend.NewSession(table, capacity, position, state)
	if err != nil {
		return nil, err
	}
	return &slowSequence{Sequence: seq, delay: b.delay}, nil
}

type slowSequence struct {
	serving.Sequence
	delay time.Duration
}

func (s *slowSequence) Prefill(tokens []int32, final bool) ([]float32, error) {
	time.Sleep(s.delay)
	return s.Sequence.Prefill(tokens, final)
}

func (s *slowSequence) Decode(token int32) ([]float32, error) {
	time.Sleep(s.delay)
	return s.Sequence.Decode(token)
}

func newShutdownTestManager(t *testing.T) *serving.Manager {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny-qwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	model, err := modelload.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	base, err := servicpu.NewQwen35Backend(model.Qwen35, "shutdown-budget-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	manager, err := serving.NewManager(slowBackend{Backend: base, delay: 80 * time.Millisecond}, tok, serving.Options{
		ContextSize: 128,
		Scheduler: scheduler.Config{
			MaxActive:       2,
			MaxQueue:        4,
			MaxBatch:        2,
			PrefillChunk:    16,
			PrefillPerCycle: 1,
			DecodePerCycle:  2,
			RequestTimeout:  time.Minute,
			QueueTimeout:    5 * time.Second,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = manager.Close() })
	return manager
}

func TestShutdownServersBoundedSharedBudget(t *testing.T) {
	manager := newShutdownTestManager(t)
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
	err = shutdownServers(httpSrv, serveErr, manager, 60*time.Millisecond)
	elapsed := time.Since(start)
	if elapsed > 500*time.Millisecond {
		t.Fatalf("shutdownServers took %v with 60ms budget", elapsed)
	}
	if err == nil {
		t.Fatal("expected deadline errors from bounded shutdown")
	}
}

func TestShutdownProcessBoundedSharedBudget(t *testing.T) {
	manager := newShutdownTestManager(t)
	mux := http.NewServeMux()
	mux.HandleFunc("/slow", func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(400 * time.Millisecond)
		w.WriteHeader(http.StatusOK)
	})
	httpSrv := newHTTPServer("127.0.0.1:0", mux, httpServerOptions{ReadHeaderTimeout: time.Second})
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	httpSrv.Addr = ln.Addr().String()
	serveErr := make(chan error, 1)
	go func() { serveErr <- httpSrv.Serve(ln) }()

	go func() {
		resp, err := http.Get("http://" + ln.Addr().String() + "/slow")
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()
	time.Sleep(30 * time.Millisecond)

	start := time.Now()
	err = shutdownProcess(httpSrv, serveErr, manager, 60*time.Millisecond)
	if err == nil {
		t.Fatal("expected shutdownProcess error after budget expiry")
	}
	if elapsed := time.Since(start); elapsed > 300*time.Millisecond {
		t.Fatalf("shutdownProcess took %v with 60ms budget", elapsed)
	}
}
