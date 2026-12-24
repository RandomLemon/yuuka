package serving

import (
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	qwen35ref "github.com/yuuka-ai/yuuka/model/qwen35/ref"
	"testing"
)

// newTestQwen35Backend builds a real CPU qwen35 reference backend over
// model/qwen35/ref state and pools so core Manager tests can exercise the
// scheduler without importing the concrete serving/cpu package (which would
// create a package import cycle in internal tests).
type testQwen35Backend struct {
	BaseBackend
	model *qwen35.Model
	pool  *qwen35ref.KVPool
}

func newTestQwen35Backend(model *qwen35.Model, key string, blocks, blockSize int) (*testQwen35Backend, error) {
	return newTestQwen35BackendWithFormat(model, key, blocks, blockSize, qwen35.DefaultKVFormat)
}

func newTestQwen35BackendWithFormat(model *qwen35.Model, key string, blocks, blockSize int, format qwen35.KVFormat) (*testQwen35Backend, error) {
	alloc, err := memory.NewAllocator(blocks, blockSize)
	if err != nil {
		return nil, err
	}
	pool, err := qwen35ref.NewKVPoolWithFormat(model.Config, blocks, blockSize, format)
	if err != nil {
		return nil, err
	}
	return &testQwen35Backend{
		BaseBackend: NewBaseBackend(key, model.Config.VocabSize, alloc.BlockSize(), alloc),
		model:       model,
		pool:        pool,
	}, nil
}

func (b *testQwen35Backend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	st, err := qwen35ref.NewPagedState(b.model.Config, b.pool, table, capacity)
	if err != nil {
		return nil, err
	}
	if err := st.SetPos(position); err != nil {
		return nil, err
	}
	if len(state) > 0 {
		if err := st.Restore(state); err != nil {
			return nil, err
		}
	}
	m := b.model
	return &testCPUQwen35Seq{
		prefill: func(toks []int32, fin bool) ([]float32, error) { return qwen35ref.Prefill(m, toks, st, fin) },
		step:    func(tok int32) ([]float32, error) { return qwen35ref.Step(m, tok, st) },
		state:   st,
	}, nil
}

func (b *testQwen35Backend) CopyBlock(dst, src int) error { return b.pool.CopyBlock(dst, src) }
func (b *testQwen35Backend) Close() error                 { return nil }

type testCPUQwen35Seq struct {
	prefill func([]int32, bool) ([]float32, error)
	step    func(int32) ([]float32, error)
	state   *qwen35ref.State
}

func (s *testCPUQwen35Seq) Prefill(tokens []int32, final bool) ([]float32, error) {
	return s.prefill(tokens, final)
}
func (s *testCPUQwen35Seq) Decode(token int32) ([]float32, error) { return s.step(token) }
func (s *testCPUQwen35Seq) Snapshot() ([]byte, error)             { return s.state.Snapshot(), nil }
func (s *testCPUQwen35Seq) Close() error                          { return nil }

func qwen4ServingReleased(t *testing.T, m *Manager) {
	t.Helper()
	stats := m.Metrics()
	if stats.KV.Used != 0 || stats.KV.Allocated != stats.KV.Released || stats.Scheduler.Active != 0 {
		t.Fatalf("request resources remained in use: %+v", stats)
	}
}
