//go:build hip && linux

package core

import (
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/memory"
)

// TestPageBlocksForCapacity pins the page count a capacity needs, including the
// degenerate inputs that map no pages.
func TestPageBlocksForCapacity(t *testing.T) {
	for _, tc := range []struct {
		capacity, blockSize, want int
	}{
		{1, 16, 1},
		{16, 16, 1},
		{17, 16, 2},
		{64, 8, 8},
		{0, 16, 0},
		{16, 0, 0},
		{-4, 16, 0},
	} {
		if got := PageBlocksForCapacity(tc.capacity, tc.blockSize); got != tc.want {
			t.Errorf("PageBlocksForCapacity(%d, %d) = %d, want %d",
				tc.capacity, tc.blockSize, got, tc.want)
		}
	}
}

// TestBindPageTableRejections pins every rejection the helper owns: a missing
// table, a table from another allocator, a table that maps fewer pages than the
// capacity needs, and a page that is out of range or repeated. Each rejection
// must happen before any device allocation.
func TestBindPageTableRejections(t *testing.T) {
	alloc, err := memory.NewAllocator(16, 8)
	if err != nil {
		t.Fatal(err)
	}
	other, err := memory.NewAllocator(16, 8)
	if err != nil {
		t.Fatal(err)
	}
	allocated := 0
	allocFn := func(uint64) (*hip.Buffer, error) {
		allocated++
		return nil, nil
	}

	fresh := memory.NewTable(alloc)
	if err := fresh.Cover(32); err != nil {
		t.Fatal(err)
	}
	defer fresh.Release()

	foreign := memory.NewTable(other)
	if err := foreign.Cover(32); err != nil {
		t.Fatal(err)
	}
	defer foreign.Release()

	short := memory.NewTable(alloc)
	if err := short.Cover(16); err != nil {
		t.Fatal(err)
	}
	defer short.Release()

	repeatedID, err := alloc.Acquire()
	if err != nil {
		t.Fatal(err)
	}
	if err := alloc.Retain(repeatedID); err != nil {
		t.Fatal(err)
	}
	repeated := memory.NewTable(alloc)
	if err := repeated.Share([]int{repeatedID, repeatedID}); err != nil {
		t.Fatal(err)
	}
	defer repeated.Release()

	for _, tc := range []struct {
		name    string
		table   *memory.Table
		want    string
		blocks  int
		size    int
		capRows int
	}{
		{"missing table", nil, "block table is required", 16, 8, 16},
		{"foreign allocator", foreign, "model allocator", 16, 8, 16},
		{"too few pages", short, "maps 2 blocks, need 4", 16, 8, 32},
		{"repeated page", repeated, "repeated page", 16, 8, 16},
		{"page out of range", fresh, "invalid or repeated page", 1, 8, 16},
		{"no pages", fresh, "maps no pages", 16, 8, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			allocated = 0
			buf, err := BindPageTable(nil, tc.table, alloc, tc.blocks, tc.size, tc.capRows, allocFn)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("BindPageTable error = %v, want one containing %q", err, tc.want)
			}
			if buf != nil {
				t.Fatal("a rejected binding returned a buffer")
			}
			if allocated != 0 {
				t.Fatalf("a rejected binding allocated %d buffers", allocated)
			}
		})
	}
}
