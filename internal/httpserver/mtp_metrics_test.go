package httpserver

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/serving"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"
)

// fakeMTPBackend wraps a CPU backend with the optional serving MTP surface so
// the HTTP observability contract is covered without a HIP device.
type fakeMTPBackend struct {
	serving.Backend
}

func (b *fakeMTPBackend) MTPAvailable() bool              { return true }
func (b *fakeMTPBackend) MTPSessionBytes() uint64         { return 1024 }
func (b *fakeMTPBackend) MTPResumeMutatesLastBlock() bool { return true }
func (b *fakeMTPBackend) MTPPrefixReady(state []byte) bool {
	return strings.HasPrefix(string(state), "FMTP")
}

func (b *fakeMTPBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (serving.Sequence, error) {
	if strings.HasPrefix(string(state), "FMTP") {
		state = state[len("FMTP"):]
	}
	seq, err := b.Backend.NewSession(table, capacity, position, state)
	if err != nil {
		return nil, err
	}
	return &fakeMTPSequence{Sequence: seq}, nil
}

type fakeMTPSequence struct {
	serving.Sequence
}

func (s *fakeMTPSequence) MTPAvailable() bool { return true }

func (s *fakeMTPSequence) SnapshotMTP() ([]byte, error) {
	snapshot, err := s.Snapshot()
	if err != nil {
		return nil, err
	}
	return append([]byte("FMTP"), snapshot...), nil
}

func (s *fakeMTPSequence) PrefillMTPStep(tokens []int32, final bool) ([]float32, error) {
	return s.Sequence.Prefill(tokens, final)
}

func (s *fakeMTPSequence) MTPDecodeCycle(ctx context.Context, anchor int32, limit int) (
	[]int32, int, int, int32, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, 0, 0, err
	}
	emit := make([]int32, 0, limit)
	cur := anchor
	for range limit {
		emit = append(emit, cur)
		logits, err := s.Decode(cur)
		if err != nil {
			return nil, 0, 0, 0, err
		}
		cur = engine.Argmax(logits)
	}
	if limit == 0 {
		return nil, 0, 0, cur, nil
	}
	return emit, limit, limit - 1, cur, nil
}

func TestMTPObservabilityInChatAndMetrics(t *testing.T) {
	_, tok, model := loadTiny(t)
	base, err := servicpu.NewQwen35Backend(model.Qwen35, "tiny-server-mtp-test", 64, 8)
	if err != nil {
		t.Fatal(err)
	}
	backend := &fakeMTPBackend{Backend: base}
	manager, err := serving.NewManager(backend, tok, serving.Options{
		ContextSize:              128,
		MTPCheckpointBudgetBytes: 4096,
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
	s, err := New(Config{
		Manager:   manager,
		Tokenizer: tok,
		ModelArch: model.Arch,
		ModelName: "yuuka",
		MTPDraft:  2,
		Started:   time.Now(),
	})
	if err != nil {
		t.Fatal(err)
	}
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	body, err := json.Marshal(map[string]any{
		"messages":   []map[string]string{{"role": "user", "content": "Hello"}},
		"max_tokens": 4, "temperature": 0, "stream": false,
	})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(httpServer.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(resp.Body)
		t.Fatalf("chat status %d: %s", resp.StatusCode, data)
	}
	var reply struct {
		Yuuka struct {
			DraftTokens   int `json:"draft_tokens"`
			AcceptedDraft int `json:"accepted_draft"`
		} `json:"yuuka"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&reply); err != nil {
		t.Fatal(err)
	}
	if reply.Yuuka.DraftTokens <= 0 || reply.Yuuka.AcceptedDraft < 0 ||
		reply.Yuuka.AcceptedDraft > reply.Yuuka.DraftTokens {
		t.Fatalf("chat yuuka draft/accept = %d/%d", reply.Yuuka.DraftTokens, reply.Yuuka.AcceptedDraft)
	}
	if got := manager.Metrics().MTP; got.DraftTokens != uint64(reply.Yuuka.DraftTokens) ||
		got.AcceptedDraft != uint64(reply.Yuuka.AcceptedDraft) {
		t.Fatalf("manager MTP metrics = %+v, want %d/%d", got, reply.Yuuka.DraftTokens, reply.Yuuka.AcceptedDraft)
	}

	metricsResp, err := http.Get(httpServer.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(metricsResp.Body)
	metricsResp.Body.Close()
	for _, want := range []string{
		"yuuka_mtp_draft_tokens_total 4\n",
		"yuuka_mtp_accepted_draft_tokens_total 2\n",
	} {
		if !strings.Contains(string(data), want) {
			t.Fatalf("metrics missing %q:\n%s", want, data)
		}
	}
}
