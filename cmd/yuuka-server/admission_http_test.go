package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/serving"
)

func TestClassifyErrorAdmissionAndLifecycleMappings(t *testing.T) {
	cases := []struct {
		err    error
		status int
		code   string
	}{
		{scheduler.ErrClosed, http.StatusServiceUnavailable, "server_shutting_down"},
		{scheduler.ErrQueueTimeout, http.StatusServiceUnavailable, "queue_timeout"},
		{errors.Join(scheduler.ErrQueueTimeout, context.DeadlineExceeded), http.StatusServiceUnavailable, "queue_timeout"},
		{serving.ErrMTPUnsupported, http.StatusBadRequest, "unsupported_parameter"},
		{serving.ErrMTPCapacity, http.StatusServiceUnavailable, "insufficient_capacity"},
		{scheduler.ErrCapacity, http.StatusServiceUnavailable, "insufficient_capacity"},
		{context.DeadlineExceeded, http.StatusGatewayTimeout, "request_timeout"},
		{scheduler.ErrQueueFull, http.StatusTooManyRequests, "server_overloaded"},
	}
	for _, tc := range cases {
		code, _, status := classifyError(tc.err)
		if code != tc.code || status != tc.status {
			t.Fatalf("%v -> %d %q, want %d %q", tc.err, status, code, tc.status, tc.code)
		}
		rec := httptest.NewRecorder()
		writeAPIError(rec, tc.err, "req-x")
		if (status == http.StatusServiceUnavailable || status == http.StatusTooManyRequests) &&
			rec.Header().Get("Retry-After") != "1" {
			t.Fatalf("%v retry-after = %q, want 1", tc.err, rec.Header().Get("Retry-After"))
		}
	}
}

func TestStreamClosedBeforeAdmissionReturnsHTTP503JSON(t *testing.T) {
	s := newTestServer(t)
	if err := s.manager.Close(); err != nil {
		t.Fatal(err)
	}
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()
	resp, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503: %s", resp.StatusCode, body)
	}
	if ct := resp.Header.Get("Content-Type"); ct == "text/event-stream" {
		t.Fatalf("Content-Type was SSE for pre-admission ErrClosed: %s", ct)
	}
	if resp.Header.Get("Retry-After") != "1" {
		t.Fatalf("Retry-After = %q, want 1", resp.Header.Get("Retry-After"))
	}
	var payload struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("body not JSON: %v (%s)", err, body)
	}
	if payload.Error.Code != "server_shutting_down" {
		t.Fatalf("error code = %q, want server_shutting_down", payload.Error.Code)
	}
}

func TestStreamQueueTimeoutBeforeBuildReturnsHTTP503NotSSE200(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.Qwen35, "queue-timeout-http-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWithConfig(t, slowBackend{Backend: base, delay: 120 * time.Millisecond}, tok, model,
		scheduler.Config{
			MaxActive: 1, MaxQueue: 4, MaxBatch: 1, PrefillChunk: 16, PrefillPerCycle: 1, DecodePerCycle: 1,
			RequestTimeout: time.Minute, QueueTimeout: 50 * time.Millisecond,
		})
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	// First request occupies MaxActive=1; second stays in queue past QueueTimeout and
	// must fail before Build/Submitted -> real HTTP 503 JSON queue_timeout.
	firstDone := make(chan struct{})
	go func() {
		defer close(firstDone)
		resp, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
			bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":3,"temperature":0}`))
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()

	admitDeadline := time.Now().Add(3 * time.Second)
	for s.manager.Metrics().Scheduler.Active == 0 && time.Now().Before(admitDeadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if s.manager.Metrics().Scheduler.Active == 0 {
		t.Fatal("first request never became active")
	}

	resp, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	<-firstDone
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("queue timeout status = %d, want 503: %s", resp.StatusCode, body)
	}
	if resp.Header.Get("Content-Type") == "text/event-stream" {
		t.Fatalf("queue timeout returned SSE content type: %s", body)
	}
	var payload struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &payload); err != nil || payload.Error.Code != "queue_timeout" {
		t.Fatalf("queue timeout body = %s (err=%v), want code queue_timeout", body, err)
	}
}

func TestStreamKVReservationFullReturnsHTTP503BeforeSSE(t *testing.T) {
	_, tok, model := loadTiny(t)
	// Tiny pool of 16 blocks of 16 tokens = 256 positions. Each request with a
	// ~40-token prompt and max_tokens 96 reserves 136 positions = 9 blocks -> only 1 fits.
	base, err := servicpu.NewQwen35Backend(model.Qwen35, "kv-reserve-http-test", 16, 16)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWithConfig(t, slowBackend{Backend: base, delay: 60 * time.Millisecond}, tok, model,
		scheduler.Config{
			MaxActive: 4, MaxQueue: 16, MaxBatch: 4, PrefillChunk: 64, PrefillPerCycle: 4, DecodePerCycle: 4,
			RequestTimeout: time.Minute, QueueTimeout: 5 * time.Second,
		})
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	// Fire 4 concurrent streaming requests big enough that all 4 cannot reserve
	// worst-case KV blocks simultaneously (4*9=36 blocks > 16). Some must get
	// HTTP 503 insufficient_capacity JSON before SSE starts (or if admitted and
	// prefill queued, capacity must never oversell). Count non-200 statuses.
	// Short prompts (~10 tokens) + max_tokens 100 stay well inside ContextSize 128
	// (~110 positions = 7 blocks each), so 4 concurrent requests (28 blocks) exceed
	// the 16-block pool reservation ledger while fitting individually.
	bodies := []string{
		`{"messages":[{"role":"user","content":"one two three four five six seven eight nine ten"}],"max_tokens":100,"temperature":0,"stream":true}`,
		`{"messages":[{"role":"user","content":"red green blue yellow orange purple black white pink"}],"max_tokens":100,"temperature":0,"stream":true}`,
		`{"messages":[{"role":"user","content":"alpha beta gamma delta epsilon theta omega sigma tau"}],"max_tokens":100,"temperature":0,"stream":true}`,
		`{"messages":[{"role":"user","content":"north south east west spring summer autumn winter fall"}],"max_tokens":100,"temperature":0,"stream":true}`,
	}
	type res struct {
		status int
		ct     string
		code   string
		body   string
	}
	out := make(chan res, len(bodies))
	for _, b := range bodies {
		go func(b string) {
			r, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(b))
			if err != nil {
				out <- res{status: -1, body: err.Error()}
				return
			}
			data, _ := io.ReadAll(r.Body)
			r.Body.Close()
			rr := res{status: r.StatusCode, ct: r.Header.Get("Content-Type"), body: string(data)}
			var p struct {
				Error struct {
					Code string `json:"code"`
				} `json:"error"`
			}
			if json.Unmarshal(data, &p) == nil {
				rr.code = p.Error.Code
			}
			out <- rr
		}(b)
	}
	got503 := 0
	for range bodies {
		r := <-out
		if r.status == http.StatusOK {
			if r.ct != "text/event-stream" {
				t.Fatalf("200 status with non-SSE content type %q", r.ct)
			}
			continue
		}
		if r.status != http.StatusServiceUnavailable || r.code != "insufficient_capacity" || r.ct == "text/event-stream" {
			t.Fatalf("pre-SSE rejection = status %d ct %s code %q body %.120s, want 503 JSON insufficient_capacity", r.status, r.ct, r.code, r.body)
		}
		got503++
	}
	if got503 == 0 {
		t.Fatal("expected at least one request to hit conservative KV reservation 503 before SSE")
	}
}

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

func TestHTTPStreamMTPUnsupportedReturns400BeforeSSE(t *testing.T) {
	s := newTestServer(t)
	s.mtpDraft = 2 // enables MTP option in handler on a non-MTP qwen35 backend
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()
	resp, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest || resp.Header.Get("Content-Type") == "text/event-stream" {
		t.Fatalf("MTP on non-MTP server status=%d ct=%s body=%s, want 400 JSON", resp.StatusCode, resp.Header.Get("Content-Type"), body)
	}
	var p struct {
		Error struct {
			Code      string `json:"code"`
			Retryable bool   `json:"retryable"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &p); err != nil || p.Error.Code != "unsupported_parameter" || p.Error.Retryable {
		t.Fatalf("body = %s, want non-retryable unsupported_parameter", body)
	}
}
