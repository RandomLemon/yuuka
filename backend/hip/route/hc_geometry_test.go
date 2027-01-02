//go:build hip && linux

package route

import "testing"

func TestPackedHCDownCapabilityTable(t *testing.T) {
	caps := PackedHCDownCapabilities()
	if len(caps) != 1 {
		t.Fatalf("capabilities = %+v, want one declared cell", caps)
	}
	if cap, ok := PackedHCDownSupported(2560, 4, 320); !ok ||
		cap.Hidden != 2560 || cap.Streams != 4 || cap.LowRank != 320 || cap.PackedInputRows != 512 {
		t.Fatalf("supported cell = %+v, %v", cap, ok)
	}
	for _, tc := range []struct{ hidden, streams, low int64 }{
		{2560, 4, 321}, {2560, 8, 320}, {1280, 4, 320}, {0, 4, 320},
	} {
		if _, ok := PackedHCDownSupported(tc.hidden, tc.streams, tc.low); ok {
			t.Errorf("PackedHCDownSupported(%d, %d, %d) accepted an unsupported cell", tc.hidden, tc.streams, tc.low)
		}
	}
	if !PackedHCDownShapeSupported(10240, 320) || PackedHCDownShapeSupported(10240, 640) ||
		PackedHCDownShapeSupported(5120, 320) {
		t.Fatal("PackedHCDownShapeSupported disagreed with the capability table")
	}
}
