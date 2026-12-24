//go:build hip && linux

package hipbackend

import (
	"github.com/yuuka-ai/yuuka/serving"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

func TestQwen4GPUServing(t *testing.T) {
	device, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	qwen4ServeOK(t, device.Close())
	_, model, tok := qwen4ServingFixture(t)
	testQwen4Serving(t, tok, func(t *testing.T) (serving.Backend, func() int) {
		b, err := NewQwen4ExpGPUBackend(model, "qwen4-gpu-fixture",
			qwen4ServingBlocks, qwen4ServingPage, qwen4ServingChunk, true)
		qwen4ServeOK(t, err)
		return b, b.model.Allocations
	})
}
