package qwen4exp

import "testing"

// TestKVPageGeometry pins the shared page alignment: pages cover at least
// sixteen positions rounded up to the least common multiple of the compression
// ratios.
func TestKVPageGeometry(t *testing.T) {
	m := fixture4(t)
	for _, tc := range []struct {
		capacity, blockSize, blocks int
	}{
		{1, 4, 1},
		{16, 16, 1},
		{17, 16, 2},
		{32, 16, 2},
		{33, 16, 3},
	} {
		blockSize, blocks, err := m.Config.KVPageGeometry(tc.capacity)
		if err != nil {
			t.Fatalf("capacity %d: %v", tc.capacity, err)
		}
		if blockSize != tc.blockSize || blocks != tc.blocks {
			t.Fatalf("capacity %d: got blockSize %d blocks %d, want %d/%d",
				tc.capacity, blockSize, blocks, tc.blockSize, tc.blocks)
		}
	}
	if _, _, err := m.Config.KVPageGeometry(0); err == nil {
		t.Fatal("zero capacity was accepted")
	}
}
