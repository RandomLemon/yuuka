package modelload

import (
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func TestModelloadOpenAndCPUFactories(t *testing.T) {
	p35 := filepath.Join(t.TempDir(), "tiny35.gguf")
	if err := fixture.WriteTinyQwen35(p35); err != nil {
		t.Fatal(err)
	}
	l35, err := Open(p35, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer l35.Close()
	if l35.Arch != qwen35.Architecture || l35.Qwen35 == nil || l35.Qwen4 != nil {
		t.Fatalf("qwen35 union wrong: %+v", l35)
	}
	if l35.ContextLength() <= 0 || l35.VocabSize() <= 0 || len(l35.DefaultStopTokens()) != 0 {
		t.Fatalf("qwen35 metadata wrong: ctx=%d vocab=%d stops=%v", l35.ContextLength(), l35.VocabSize(), l35.DefaultStopTokens())
	}
	f, err := l35.ParseKVFormat("f32")
	if err != nil || f != memory.KVF32 {
		t.Fatalf("ParseKVFormat f32 = %v %v", f, err)
	}
	eng, err := l35.NewCPUEngine(16, nil, memory.KVF32)
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	p4 := filepath.Join(t.TempDir(), "tiny4.gguf")
	if err := fixture.WriteTinyQwen4Exp(p4); err != nil {
		t.Fatal(err)
	}
	l4, err := Open(p4, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer l4.Close()
	if l4.Arch != qwen4exp.Architecture || l4.Qwen4 == nil || l4.Qwen35 != nil {
		t.Fatalf("qwen4 union wrong: %+v", l4)
	}
	if len(l4.DefaultStopTokens()) != 1 || l4.DefaultStopTokens()[0] != int32(l4.Qwen4.Config.PLE.EOSTokenID) {
		t.Fatalf("qwen4 default stops = %v", l4.DefaultStopTokens())
	}
	b, err := NewServingBackend(l4, ServingBackendConfig{
		Backend: "cpu", ModelKey: "test", Blocks: 32, BlockSize: 16, KVFormat: memory.KVF32,
	})
	if err != nil {
		t.Fatalf("NewServingBackend cpu failed: %v", err)
	}
	defer b.Close()
}
