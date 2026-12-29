//go:build hip && linux

package hip

import (
	"fmt"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// The Go planner and the native validator each compute the tiled-Q8 layout
// bytes and the KV row bytes on their own. Neither value is exposed through the
// C ABI, so these tests compare them at the boundary instead: a buffer sized
// exactly by the Go formula must be accepted by yuuka_plan_add, and a buffer
// one byte smaller must be rejected. Each case also pins the Go formula against
// an independently written expectation, so a change on either side fails here.
// The operations are built from generated specs rather than through a builder,
// so no Go pre-check can reject the case before the native validator sees it.

func allocBytes(t *testing.T, dev *Device, bytes uint64) *Buffer {
	t.Helper()
	buf, err := dev.Alloc(bytes)
	if err != nil {
		t.Fatalf("alloc %d bytes: %v", bytes, err)
	}
	t.Cleanup(func() { _ = buf.Close() })
	return buf
}

func newTestPlan(t *testing.T, dev *Device) *Plan {
	t.Helper()
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatalf("new plan: %v", err)
	}
	t.Cleanup(func() { _ = plan.Close() })
	return plan
}

// TestTiledQ8LayoutBytesMatchNativeValidator pins Q8TiledLayoutBytes against
// the native yuuka_q8_tiled_bytes through the tiled Q8_1 quantizer spans.
func TestTiledQ8LayoutBytesMatchNativeValidator(t *testing.T) {
	dev := openTestDevice(t)
	cases := []struct {
		rows, width int64
		want        uint64
	}{
		{1, 128, 4 * 576},      // one token still occupies a whole 16-token tile
		{16, 128, 4 * 576},     // exactly one tile of four 32-value blocks
		{17, 128, 2 * 4 * 576}, // the second tile holds a single token
		{64, 256, 4 * 8 * 576},
		{96, 384, 6 * 12 * 576},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("rows%d_width%d", tc.rows, tc.width), func(t *testing.T) {
			got, err := Q8TiledLayoutBytes(tc.rows, tc.width)
			if err != nil {
				t.Fatalf("Q8TiledLayoutBytes(%d, %d): %v", tc.rows, tc.width, err)
			}
			if got != tc.want {
				t.Fatalf("Q8TiledLayoutBytes(%d, %d) = %d, want %d",
					tc.rows, tc.width, got, tc.want)
			}
			inputBytes := uint64(tc.rows) * uint64(tc.width) * 4
			scaleBytes := uint64(tc.rows) * uint64(tc.width/32) * 8
			spec := func(qs *Buffer) QuantQ8_1Spec {
				return QuantQ8_1Spec{
					Width: uint64(tc.width),
					Rows:  uint64(tc.rows),
					Flags: QuantFlagQ8TiledOut,
					Slots: [3]BufferSlot{
						{Buf: allocBytes(t, dev, inputBytes)},
						{Buf: qs},
						{Buf: allocBytes(t, dev, scaleBytes)},
					},
				}
			}
			if err := newTestPlan(t, dev).AddOp(spec(allocBytes(t, dev, got))); err != nil {
				t.Fatalf("native rejected a %d-byte tiled destination sized by the Go formula: %v",
					got, err)
			}
			short := allocBytes(t, dev, got-1)
			if err := newTestPlan(t, dev).AddOp(spec(short)); err == nil {
				t.Fatalf("native accepted %d bytes for a %d-byte tiled destination",
					got-1, got)
			}
		})
	}
}

// TestKVRowBytesMatchNativeValidator pins KVRowBytes against the native
// kv_row_bytes through the paged KV write pool spans.
func TestKVRowBytesMatchNativeValidator(t *testing.T) {
	dev := openTestDevice(t)
	cases := []struct {
		dtype     tensor.DType
		kvDim     int64
		blockSize uint32
		capacity  uint32
		want      uint64
	}{
		{tensor.F32, 64, 16, 32, 64 * 4},
		{tensor.F32, 96, 8, 8, 96 * 4},
		{tensor.F16, 64, 16, 32, 64 * 2},
		{tensor.Q8_0, 64, 16, 32, 2 * 34},
		{tensor.Q8_0, 33, 16, 16, 2 * 34}, // a partial block still costs a whole block
		{tensor.Q8_0, 96, 4, 4, 3 * 34},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("%s_dim%d", tc.dtype, tc.kvDim), func(t *testing.T) {
			got, err := KVRowBytes(tc.dtype, tc.kvDim)
			if err != nil {
				t.Fatalf("KVRowBytes(%s, %d): %v", tc.dtype, tc.kvDim, err)
			}
			if got != tc.want {
				t.Fatalf("KVRowBytes(%s, %d) = %d, want %d", tc.dtype, tc.kvDim, got, tc.want)
			}
			blocks := (uint64(tc.capacity) + uint64(tc.blockSize) - 1) / uint64(tc.blockSize)
			poolBytes := blocks * uint64(tc.blockSize) * got
			tableBytes := blocks * 4
			sourceBytes := uint64(tc.kvDim) * 4
			spec := func(kPool *Buffer) KVWritePagedSpec {
				return KVWritePagedSpec{
					KvDim:     uint64(tc.kvDim),
					BlockSize: tc.blockSize,
					Capacity:  tc.capacity,
					PoolDtype: tc.dtype,
					Slots: [5]BufferSlot{
						{Buf: allocBytes(t, dev, sourceBytes)},
						{Buf: allocBytes(t, dev, sourceBytes)},
						{Buf: kPool},
						{Buf: allocBytes(t, dev, poolBytes)},
						{Buf: allocBytes(t, dev, tableBytes)},
					},
				}
			}
			if err := newTestPlan(t, dev).AddOp(spec(allocBytes(t, dev, poolBytes))); err != nil {
				t.Fatalf("native rejected a %d-byte KV pool sized by the Go formula: %v",
					poolBytes, err)
			}
			short := allocBytes(t, dev, poolBytes-1)
			if err := newTestPlan(t, dev).AddOp(spec(short)); err == nil {
				t.Fatalf("native accepted %d bytes for a %d-byte KV pool",
					poolBytes-1, poolBytes)
			}
		})
	}
}
