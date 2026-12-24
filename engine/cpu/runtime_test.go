package cpu

import (
	"path/filepath"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func TestCPURuntimeResetAfterClose(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-qwen35.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	model, err := qwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	rt, err := NewRuntime(model, 16, qwen35.DefaultKVFormat)
	if err != nil {
		t.Fatal(err)
	}
	if err := rt.Reset(); err != nil {
		t.Fatalf("open runtime Reset failed: %v", err)
	}
	if err := rt.Close(); err != nil {
		t.Fatal(err)
	}
	if err := rt.Reset(); err == nil {
		t.Fatal("closed CPU runtime Reset returned nil")
	}
	if err := rt.Close(); err != nil {
		t.Fatal("second Close must be idempotent")
	}

}

func TestQwen4CPURuntimeResetAfterClose(t *testing.T) {
	q4Path := filepath.Join(t.TempDir(), "tiny-qwen4.gguf")
	if err := fixture.WriteTinyQwen4Exp(q4Path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(q4Path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	model, err := qwen4exp.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	capacity := int(model.Config.ContextLength)
	if capacity > 16 {
		capacity = 16
	}
	rt, err := NewQwen4Runtime(model, capacity, memory.DefaultKVFormat)
	if err != nil {
		t.Fatal(err)
	}
	if err := rt.Close(); err != nil {
		t.Fatal(err)
	}
	if err := rt.Reset(); err == nil {
		t.Fatal("closed Qwen4 CPU runtime Reset returned nil")
	}
}
