//go:build hip && linux

package qwen35

import (
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestDecodeBuildContextIsPerBuild pins that the int8 activation group belongs
// to one plan build: a matvec on a row the build did not quantize fails
// instead of reading stale digits, a prepared row is legal, and a second build
// starts clean instead of inheriting the first build's group through the model.
func TestDecodeBuildContextIsPerBuild(t *testing.T) {
	qwen35RequireHIP(t)
	dev, err := hip.Open(0)
	qwen35OK(t, err)
	t.Cleanup(func() { _ = dev.Close() })

	const nIn, nOut = 512, 256
	alloc := func(bytes uint64) *hip.Buffer {
		t.Helper()
		buf, allocErr := dev.Alloc(bytes)
		qwen35OK(t, allocErr)
		t.Cleanup(func() { _ = buf.Close() })
		return buf
	}
	m := &Model{
		ModelBase:        core.ModelBase{Device: dev},
		int8Matvec:       true,
		prequantizedInt8: true,
		act8: int8Activations{
			qs: alloc(nIn),
			ds: alloc((nIn / 32) * 8),
		},
	}
	if got := route.SelectDecodeGemvPath(tensor.Q8_0, nIn, nOut, true); got != route.DecodeGemvInt8 {
		t.Fatalf("shape %dx%d selects %v, not the int8 route this test pins", nIn, nOut, got)
	}
	w := weight{Buf: alloc(256 << 10), DType: tensor.Q8_0}
	x, out := alloc(nIn*4), alloc(nOut*4)

	plan, err := dev.NewPlan()
	qwen35OK(t, err)
	t.Cleanup(func() { _ = plan.Close() })

	// A build that never quantized the row must fail instead of reading stale
	// digits.
	first := &planBuildContext{}
	err = m.decodeMatmul(first, plan, w, x, out, nIn, nOut)
	if err == nil || !strings.Contains(err.Error(), "not quantized for the group") {
		t.Fatalf("unprepared matvec: err = %v, want the group check", err)
	}

	// Preparing the row for the build makes the same matvec legal.
	qwen35OK(t, m.decodeActGroup(first, plan, x, nIn, tensor.Q8_0))
	qwen35OK(t, m.decodeMatmul(first, plan, w, x, out, nIn, nOut))

	// A second build starts clean: the first build's group does not leak
	// through the model into it.
	second := &planBuildContext{}
	err = m.decodeMatmul(second, plan, w, x, out, nIn, nOut)
	if err == nil || !strings.Contains(err.Error(), "not quantized for the group") {
		t.Fatalf("second build inherited the first build's group: err = %v", err)
	}

	// A different row in the same build is not the prepared row either.
	other := alloc(nIn * 4)
	err = m.decodeMatmul(first, plan, w, other, out, nIn, nOut)
	if err == nil || !strings.Contains(err.Error(), "not quantized for the group") {
		t.Fatalf("matvec on another row: err = %v, want the group check", err)
	}
}
