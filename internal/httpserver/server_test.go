package httpserver

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	qwen4ref "github.com/yuuka-ai/yuuka/model/qwen4exp/ref"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/internal/modelload"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/serving"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func TestChatMessageTextParts(t *testing.T) {
	message := chatMessage{Content: json.RawMessage(`[{"type":"text","text":"a"},{"type":"text","text":"b"}]`)}
	text, err := message.text()
	if err != nil {
		t.Fatal(err)
	}
	if text != "ab" {
		t.Fatalf("text %q", text)
	}
	bad := chatMessage{Content: json.RawMessage(`[{"type":"image_url"}]`)}
	if _, err := bad.text(); err == nil {
		t.Fatal("image content was accepted")
	}
}

func loadTiny(t *testing.T) (*gguf.Reader, *tokenizer.Tokenizer, *modelload.Loaded) {
	t.Helper()
	// API contract tests use the deterministic tiny fixture so they stay fast
	// and independent of the optional real-model environment.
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
	return reader, tok, model
}

func newTestServerWith(t *testing.T, backend serving.Backend, tok *tokenizer.Tokenizer, model *modelload.Loaded) *Server {
	t.Helper()
	return newTestServerWithConfig(t, backend, tok, model, scheduler.Config{
		MaxActive:       2,
		MaxQueue:        4,
		MaxBatch:        2,
		PrefillChunk:    16,
		PrefillPerCycle: 1,
		DecodePerCycle:  2,
		RequestTimeout:  time.Minute,
		QueueTimeout:    5 * time.Second,
	})
}

func newTestServerWithConfig(t *testing.T, backend serving.Backend, tok *tokenizer.Tokenizer, model *modelload.Loaded, cfg scheduler.Config) *Server {
	t.Helper()
	manager, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize: 128,
		Scheduler:   cfg,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = manager.Close() })
	server, err := New(Config{
		Manager:   manager,
		Tokenizer: tok,
		ModelArch: model.Arch,
		ModelName: "yuuka",
		Started:   time.Now(),
	})
	if err != nil {
		t.Fatal(err)
	}
	return server
}

func newTestServer(t *testing.T) *Server {
	t.Helper()
	_, tok, model := loadTiny(t)
	backend, err := servicpu.NewQwen35Backend(model.Qwen35, "tiny-server-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	return newTestServerWith(t, backend, tok, model)
}

func testMux(s *Server) *http.ServeMux {
	return s.routes()
}

func TestChatCompletions(t *testing.T) {
	s := newTestServer(t)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	body := `{"model":"yuuka","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":4,"temperature":0,"enable_thinking":false,"logprobs":false}`
	response, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(response.Body)
		t.Fatalf("status %d: %s", response.StatusCode, data)
	}
	var payload struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
		Yuuka struct {
			PrefixHit *bool `json:"prefix_hit"`
		} `json:"yuuka"`
	}
	if err := json.NewDecoder(response.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Choices) != 1 || payload.Choices[0].Message.Content == "" {
		t.Fatalf("unexpected payload: %+v", payload)
	}
	if payload.Choices[0].FinishReason != "length" {
		t.Fatalf("finish reason %q", payload.Choices[0].FinishReason)
	}
	if payload.Usage.PromptTokens == 0 || payload.Usage.CompletionTokens != 4 {
		t.Fatalf("usage %+v", payload.Usage)
	}
	if payload.Yuuka.PrefixHit == nil {
		t.Fatal("timing metadata is missing")
	}
}

func TestChatCompletionsStream(t *testing.T) {
	s := newTestServer(t)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	body := `{"model":"yuuka","messages":[{"role":"user","content":"1+1="}],"max_tokens":3,"temperature":0,"stream":true,"stop":["9"]}`
	response, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("status %d", response.StatusCode)
	}
	if response.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("content type %q", response.Header.Get("Content-Type"))
	}
	scanner := bufio.NewScanner(response.Body)
	var sawDone, sawFinish, sawRole bool
	for scanner.Scan() {
		line := scanner.Text()
		if line == "data: [DONE]" {
			sawDone = true
			break
		}
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta        map[string]string `json:"delta"`
				FinishReason *string           `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk); err != nil {
			t.Fatal(err)
		}
		for _, choice := range chunk.Choices {
			if choice.Delta["role"] == "assistant" {
				sawRole = true
			}
			if choice.FinishReason != nil {
				sawFinish = true
			}
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if !sawRole || !sawFinish || !sawDone {
		t.Fatalf("stream role=%v finish=%v done=%v", sawRole, sawFinish, sawDone)
	}
}

func TestServerConcurrentRequests(t *testing.T) {
	s := newTestServer(t)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	var wg sync.WaitGroup
	var mu sync.Mutex
	var failures []string
	for _, text := range []string{"Hello world", "1+1=", "Once upon a time", "The capital of France is"} {
		wg.Add(1)
		go func(text string) {
			defer wg.Done()
			body := `{"messages":[{"role":"user","content":"` + text + `"}],"max_tokens":3,"temperature":0}`
			response, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				failures = append(failures, err.Error())
				return
			}
			defer response.Body.Close()
			if response.StatusCode != http.StatusOK {
				data, _ := io.ReadAll(response.Body)
				failures = append(failures, string(data))
				return
			}
			var payload struct {
				Choices []struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if err := json.NewDecoder(response.Body).Decode(&payload); err != nil {
				failures = append(failures, err.Error())
				return
			}
			if len(payload.Choices) != 1 || payload.Choices[0].Message.Content == "" {
				failures = append(failures, "empty concurrent completion")
			}
		}(text)
	}
	wg.Wait()
	for _, failure := range failures {
		t.Fatal(failure)
	}
	metrics := s.manager.Metrics()
	if metrics.Scheduler.Submissions < 4 || metrics.Scheduler.Completed < 4 {
		t.Fatalf("scheduler metrics: %+v", metrics.Scheduler)
	}
	if metrics.KV.Used != 0 {
		t.Fatalf("KV blocks leaked: %+v", metrics.KV)
	}
}

func TestServerRejectsUnsupportedAndBadRequests(t *testing.T) {
	s := newTestServer(t)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	cases := []struct {
		name   string
		body   string
		status int
		code   string
	}{
		{"empty messages", `{"messages":[]}`, http.StatusBadRequest, "invalid_request"},
		{"unknown field", `{"messages":[{"role":"user","content":"hi"}],"banana":1}`, http.StatusBadRequest, "invalid_request"},
		{"unknown content part field", `{"messages":[{"role":"user","content":[{"type":"text","text":"hi","banana":1}]}],"max_tokens":1}`, http.StatusBadRequest, "invalid_request"},
		{"null content", `{"messages":[{"role":"user","content":null}]}`, http.StatusBadRequest, "invalid_request"},
		{"null stop", `{"messages":[{"role":"user","content":"hi"}],"stop":null}`, http.StatusBadRequest, "invalid_request"},
		{"empty stop", `{"messages":[{"role":"user","content":"hi"}],"stop":""}`, http.StatusBadRequest, "invalid_request"},
		{"trailing json", `{"messages":[{"role":"user","content":"hi"}]} {}`, http.StatusBadRequest, "invalid_request"},
		{"multiple choices", `{"messages":[{"role":"user","content":"hi"}],"n":2}`, http.StatusBadRequest, "unsupported_parameter"},
		{"tools", `{"messages":[{"role":"user","content":"hi"}],"tools":[{}]}`, http.StatusBadRequest, "unsupported_parameter"},
		{"bad model", `{"model":"other","messages":[{"role":"user","content":"hi"}]}`, http.StatusNotFound, "model_not_found"},
		{"bad tokens", `{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}`, http.StatusBadRequest, "invalid_request"},
	}
	for _, tc := range cases {
		response, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(tc.body))
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		var payload struct {
			Error struct {
				Code      string `json:"code"`
				RequestID string `json:"request_id"`
			} `json:"error"`
		}
		_ = json.NewDecoder(response.Body).Decode(&payload)
		response.Body.Close()
		if response.StatusCode != tc.status || payload.Error.Code != tc.code {
			t.Fatalf("%s: status %d code %q", tc.name, response.StatusCode, payload.Error.Code)
		}
		if payload.Error.RequestID == "" {
			t.Fatalf("%s: missing request id", tc.name)
		}
	}
}

func TestServerRejectsOversizedBody(t *testing.T) {
	s := newTestServer(t)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	body := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}` +
		strings.Repeat(" ", maxRequestBody)
	response, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	var payload struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	_ = json.NewDecoder(response.Body).Decode(&payload)
	if response.StatusCode != http.StatusRequestEntityTooLarge || payload.Error.Code != "request_too_large" {
		t.Fatalf("status %d code %q", response.StatusCode, payload.Error.Code)
	}
}

func TestSSEErrorPayloadMatchesHTTPError(t *testing.T) {
	const (
		id      = "chatcmpl-test"
		code    = "insufficient_capacity"
		message = "capacity exhausted"
		status  = http.StatusServiceUnavailable
	)
	var sse bytes.Buffer
	writeSSEError(&sse, id, code, message, status)
	wire := strings.TrimSpace(strings.TrimPrefix(sse.String(), "data: "))
	var ssePayload struct {
		Error map[string]any `json:"error"`
	}
	if err := json.Unmarshal([]byte(wire), &ssePayload); err != nil {
		t.Fatal(err)
	}

	recorder := httptest.NewRecorder()
	writeError(recorder, status, code, message, id)
	var httpPayload struct {
		Error map[string]any `json:"error"`
	}
	if err := json.NewDecoder(recorder.Body).Decode(&httpPayload); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(ssePayload.Error, httpPayload.Error) {
		t.Fatalf("SSE error %v, HTTP error %v", ssePayload.Error, httpPayload.Error)
	}
	if ssePayload.Error["retryable"] != true {
		t.Fatalf("retryable = %v, want true", ssePayload.Error["retryable"])
	}
}

func TestHealthMetricsDegradeOnTeardownError(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.Qwen35, "tiny-server-teardown-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWith(t, closeErrorBackend{Backend: base, err: errors.New("injected close failure")}, tok, model)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	body := `{"model":"yuuka","messages":[{"role":"user","content":"Hello"}],"max_tokens":2,"temperature":0,"enable_thinking":false,"logprobs":false}`
	response, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, response.Body)
	response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d, want 200 despite task teardown error", response.StatusCode)
	}

	health, err := http.Get(httpServer.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	var payload map[string]any
	_ = json.NewDecoder(health.Body).Decode(&payload)
	health.Body.Close()
	if health.StatusCode != http.StatusServiceUnavailable || payload["status"] != "degraded" {
		t.Fatalf("degraded health = status %d payload %+v", health.StatusCode, payload)
	}
	if payload["teardown_errors"] != float64(1) {
		t.Fatalf("health teardown_errors = %v, want 1", payload["teardown_errors"])
	}
	metrics, err := http.Get(httpServer.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(metrics.Body)
	metrics.Body.Close()
	if !strings.Contains(string(data), "yuuka_teardown_errors_total 1") {
		t.Fatalf("metrics missing teardown counter:\n%s", data)
	}
}

type closeErrorBackend struct {
	serving.Backend
	err error
}

func (b closeErrorBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (serving.Sequence, error) {
	seq, err := b.Backend.NewSession(table, capacity, position, state)
	if err != nil {
		return nil, err
	}
	return closeErrorSequence{Sequence: seq, err: b.err}, nil
}

type closeErrorSequence struct {
	serving.Sequence
	err error
}

func (s closeErrorSequence) Close() error {
	return errors.Join(s.Sequence.Close(), s.err)
}

func TestHealthMetricsAndPprof(t *testing.T) {
	s := newTestServer(t)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	health, err := http.Get(httpServer.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	var healthPayload map[string]any
	_ = json.NewDecoder(health.Body).Decode(&healthPayload)
	health.Body.Close()
	if health.StatusCode != http.StatusOK || healthPayload["status"] != "ok" {
		t.Fatalf("health %d %+v", health.StatusCode, healthPayload)
	}
	limits, ok := healthPayload["limits"].(map[string]any)
	if !ok {
		t.Fatalf("health limits missing: %+v", healthPayload)
	}
	if limits["max_active"] != float64(2) || limits["max_queue"] != float64(4) ||
		limits["prefill_chunk"] != float64(16) {
		t.Fatalf("health limits = %+v", limits)
	}

	metrics, err := http.Get(httpServer.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(metrics.Body)
	metrics.Body.Close()
	for _, name := range []string{
		"yuuka_requests_total",
		"yuuka_requests_admitted_total",
		"yuuka_request_queue_depth",
		"yuuka_ttft_seconds{quantile=\"0.95\"}",
		"yuuka_kv_blocks_used",
		"yuuka_prefix_hits_total",
		"yuuka_sampling_seconds_total",
		"yuuka_max_concurrency",
		"yuuka_max_queue",
		"yuuka_prefix_max_entries",
	} {
		if !strings.Contains(string(data), name) {
			t.Fatalf("metrics missing %s:\n%s", name, data)
		}
	}

	profile, err := http.Get(httpServer.URL + "/debug/pprof/")
	if err != nil {
		t.Fatal(err)
	}
	profile.Body.Close()
	if profile.StatusCode != http.StatusNotFound {
		t.Fatalf("business mux pprof status = %d, want 404 (pprof is served only on --pprof-addr)", profile.StatusCode)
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

func waitForScheduler(t *testing.T, s *Server, check func(scheduler.Metrics) bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		metrics := s.manager.Metrics().Scheduler
		if check(metrics) {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("scheduler state not reached: %+v", metrics)
		}
		time.Sleep(time.Millisecond)
	}
}

func TestStreamQueueFullReturnsHTTP429(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.Qwen35, "tiny-queue-full-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWithConfig(t, slowBackend{Backend: base, delay: 50 * time.Millisecond}, tok, model,
		scheduler.Config{
			MaxActive:       1,
			MaxQueue:        1,
			MaxBatch:        1,
			PrefillChunk:    16,
			PrefillPerCycle: 1,
			DecodePerCycle:  1,
			RequestTimeout:  time.Minute,
			QueueTimeout:    5 * time.Second,
		})
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	var wg sync.WaitGroup
	start := func(ctx context.Context) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost,
				httpServer.URL+"/v1/chat/completions", bytes.NewBufferString(
					`{"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"temperature":0,"stream":true}`))
			if err != nil {
				return
			}
			req.Header.Set("Content-Type", "application/json")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				return
			}
			defer resp.Body.Close()
			_, _ = io.Copy(io.Discard, resp.Body)
		}()
	}

	ctx1, cancel1 := context.WithCancel(context.Background())
	defer cancel1()
	start(ctx1)
	waitForScheduler(t, s, func(metrics scheduler.Metrics) bool {
		return metrics.Admitted == 1
	})

	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	start(ctx2)
	waitForScheduler(t, s, func(metrics scheduler.Metrics) bool {
		return metrics.QueueDepth == 1
	})

	resp, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d, want 429: %s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Retry-After"); got != "1" {
		t.Fatalf("Retry-After = %q, want 1", got)
	}
	var payload struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if payload.Error.Code != "server_overloaded" {
		t.Fatalf("error code = %q, want server_overloaded", payload.Error.Code)
	}

	cancel1()
	cancel2()
	stopped := make(chan struct{})
	go func() {
		wg.Wait()
		close(stopped)
	}()
	select {
	case <-stopped:
	case <-time.After(2 * time.Second):
		t.Fatal("streaming requests did not stop")
	}
}

func TestStreamClientCancellationReleasesBlocks(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.Qwen35, "tiny-cancel-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWith(t, slowBackend{Backend: base, delay: 25 * time.Millisecond}, tok, model)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	ctx, cancel := context.WithCancel(context.Background())
	body := `{"messages":[{"role":"user","content":"hello"}],"max_tokens":40,"temperature":0,"stream":true}`
	request, err := http.NewRequestWithContext(ctx, http.MethodPost,
		httpServer.URL+"/v1/chat/completions", bytes.NewBufferString(body))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	reader := bufio.NewReader(response.Body)
	if _, err := reader.ReadString('\n'); err != nil {
		response.Body.Close()
		t.Fatalf("read first chunk: %v", err)
	}
	admitDeadline := time.Now().Add(2 * time.Second)
	for s.manager.Metrics().Scheduler.Admitted == 0 {
		if time.Now().After(admitDeadline) {
			response.Body.Close()
			t.Fatal("request was never admitted")
		}
		time.Sleep(time.Millisecond)
	}
	cancel()
	response.Body.Close()

	deadline := time.Now().Add(3 * time.Second)
	for {
		metrics := s.manager.Metrics()
		if metrics.KV.Used == 0 && metrics.Scheduler.Active == 0 {
			if metrics.Scheduler.Cancelled == 0 {
				t.Fatalf("request was not recorded as cancelled: %+v", metrics.Scheduler)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("cancelled request leaked: %+v", metrics)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestClassifyErrorMapping(t *testing.T) {
	cases := []struct {
		err    error
		status int
		code   string
	}{
		{scheduler.ErrQueueFull, http.StatusTooManyRequests, "server_overloaded"},
		{scheduler.ErrCapacity, http.StatusServiceUnavailable, "insufficient_capacity"},
		{serving.ErrMTPCapacity, http.StatusServiceUnavailable, "insufficient_capacity"},
		{serving.ErrContextLength, http.StatusBadRequest, "context_length_exceeded"},
		{context.DeadlineExceeded, http.StatusGatewayTimeout, "request_timeout"},
		{context.Canceled, 499, "client_closed"},
		{io.ErrUnexpectedEOF, http.StatusInternalServerError, "generation_error"},
	}
	for _, tc := range cases {
		code, _, status := classifyError(tc.err)
		if status != tc.status || code != tc.code {
			t.Fatalf("%v -> %d %q, want %d %q", tc.err, status, code, tc.status, tc.code)
		}
	}
}

func TestQwen4ServerChatCompletionsAndStream(t *testing.T) {
	path := filepath.Join(t.TempDir(), "qwen4exp.gguf")
	if err := fixture.WriteTinyQwen4Exp4Layer(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	model, err := modelload.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	cfg := modelload.ServingBackendConfig{Backend: "cpu", ModelKey: "qwen4-server", Blocks: 48, BlockSize: 16, KVFormat: memory.KVF16}
	backend, err := modelload.NewServingBackend(model, cfg)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServerWith(t, backend, tok, model)
	mux := testMux(s)
	get := func(path string, dst any) {
		t.Helper()
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
		if err := json.NewDecoder(w.Body).Decode(dst); err != nil || w.Code != http.StatusOK {
			t.Fatalf("%s status=%d body=%s error=%v", path, w.Code, w.Body, err)
		}
	}
	assertMeta := func(meta map[string]any) {
		t.Helper()
		if meta["architecture"] != "qwen4exp" || meta["context"] != float64(s.contextSize()) ||
			meta["vocab_size"] != float64(tok.VocabSize()) {
			t.Fatalf("unexpected model metadata %+v", meta)
		}
	}
	var health map[string]any
	get("/healthz", &health)
	assertMeta(health)
	var models struct {
		Data []struct {
			Meta map[string]any
		}
	}
	get("/v1/models", &models)
	if len(models.Data) != 1 {
		t.Fatalf("unexpected model list %+v", models.Data)
	}
	assertMeta(models.Data[0].Meta)

	post := func(stream bool, stop []int32) *httptest.ResponseRecorder {
		t.Helper()
		body, err := json.Marshal(map[string]any{
			"messages":   []map[string]string{{"role": "user", "content": "Hello"}},
			"max_tokens": 3, "temperature": 0, "stream": stream, "stop_token_ids": stop,
		})
		if err != nil {
			t.Fatal(err)
		}
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))
		if w.Code != http.StatusOK {
			t.Fatalf("chat status=%d body=%s", w.Code, w.Body)
		}
		return w
	}
	assertCompletion := func(w *httptest.ResponseRecorder, reason string, count int) {
		t.Helper()
		var reply struct {
			Object  string
			Choices []struct {
				Finish string `json:"finish_reason"`
			}
			Usage struct {
				Prompt int `json:"prompt_tokens"`
				Output int `json:"completion_tokens"`
			}
		}
		if err := json.NewDecoder(w.Body).Decode(&reply); err != nil {
			t.Fatal(err)
		}
		if reply.Object != "chat.completion" || len(reply.Choices) != 1 ||
			reply.Choices[0].Finish != reason || reply.Usage.Prompt <= 0 || reply.Usage.Output != count {
			t.Fatalf("unexpected chat completion %+v", reply)
		}
	}
	assertCompletion(post(false, nil), "length", 3)
	stream := post(true, nil)
	if stream.Header().Get("Content-Type") != "text/event-stream" ||
		!strings.Contains(stream.Body.String(), `"role":"assistant"`) ||
		!strings.Contains(stream.Body.String(), `"finish_reason":"length"`) ||
		!strings.HasSuffix(stream.Body.String(), "data: [DONE]\n\n") {
		t.Fatalf("unexpected SSE response: %s", stream.Body)
	}

	m := model.Qwen4
	eot := int32(m.Config.PLE.EOSTokenID)
	if tok.EOSToken() == eot || !slices.Equal(model.Qwen4.Config.DefaultStopTokens(), []int32{eot}) {
		t.Fatalf("expected distinct tokenizer and PLE stop IDs, got %d and %v", tok.EOSToken(), model.Qwen4.Config.DefaultStopTokens())
	}
	prompt, err := tok.RenderChat([]tokenizer.Message{{Role: "user", Content: "Hello"}},
		tokenizer.ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.EncodePrompt(prompt)
	if err != nil {
		t.Fatal(err)
	}
	for _, stop := range []int32{tok.EOSToken(), eot, 'A'} {
		// Force each stop ID to be the unique positive logit for this prompt.
		h, v := m.Config.HiddenSize, m.Config.VocabSize
		weights := make([]byte, 4*h*v)
		row := weights[int64(stop)*h*4:]
		binary.LittleEndian.PutUint32(row, math.Float32bits(1))
		m.Output = tensor.Matrix{Rows: v, Cols: h, DType: tensor.F32, Data: weights}
		state, err := qwen4ref.NewState(m.Config, s.contextSize())
		if err != nil {
			t.Fatal(err)
		}
		logits, err := qwen4ref.Forward(m, ids, state)
		if err != nil || logits[stop] == 0 {
			t.Fatalf("fixture did not provide a nonzero stop logit: %v", err)
		}
		if logits[stop] < 0 {
			binary.LittleEndian.PutUint32(row, math.Float32bits(-1))
		}
		var requested []int32
		if stop == 'A' {
			requested = []int32{stop}
		}
		assertCompletion(post(false, requested), "stop", 0)
	}
}
