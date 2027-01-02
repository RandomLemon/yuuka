package memory

import (
	"errors"
	"strings"
	"sync"
	"testing"
)

func TestAllocatorReferenceCounting(t *testing.T) {
	a, err := NewAllocator(2, 4)
	if err != nil {
		t.Fatal(err)
	}
	first, err := a.Acquire()
	if err != nil {
		t.Fatal(err)
	}
	second, err := a.Acquire()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Acquire(); !errors.Is(err, ErrOutOfBlocks) {
		t.Fatalf("third acquire error = %v, want ErrOutOfBlocks", err)
	}
	if err := a.Retain(first); err != nil {
		t.Fatal(err)
	}
	if refs := a.Refs(first); refs != 2 {
		t.Fatalf("refs = %d, want 2", refs)
	}
	if err := a.Release(first); err != nil {
		t.Fatal(err)
	}
	if refs := a.Refs(first); refs != 1 {
		t.Fatalf("refs after one release = %d, want 1", refs)
	}
	if err := a.Release(second); err != nil {
		t.Fatal(err)
	}
	if err := a.Release(second); err == nil {
		t.Fatal("double release must fail")
	}
	if err := a.Release(first); err != nil {
		t.Fatal(err)
	}
	stats := a.Stats()
	if stats.Free != 2 || stats.Used != 0 || stats.Shared != 0 {
		t.Fatalf("stats after release = %+v", stats)
	}
}

func TestAllocatorConcurrent(t *testing.T) {
	a, err := NewAllocator(8, 4)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 200 {
				id, err := a.Acquire()
				if err != nil {
					t.Errorf("acquire: %v", err)
					return
				}
				if err := a.Retain(id); err != nil {
					t.Errorf("retain: %v", err)
					return
				}
				if err := a.Release(id); err != nil {
					t.Errorf("release: %v", err)
					return
				}
				if err := a.Release(id); err != nil {
					t.Errorf("release: %v", err)
					return
				}
			}
		}()
	}
	wg.Wait()
	stats := a.Stats()
	if stats.Used != 0 || stats.Free != 8 {
		t.Fatalf("allocator leaked blocks: %+v", stats)
	}
}

func TestTableCoverMapAndShare(t *testing.T) {
	a, err := NewAllocator(8, 4)
	if err != nil {
		t.Fatal(err)
	}
	table := NewTable(a)
	if err := table.Cover(9); err != nil {
		t.Fatal(err)
	}
	if table.Len() != 3 {
		t.Fatalf("blocks = %d, want 3", table.Len())
	}
	block, offset, err := table.Map(5)
	if err != nil {
		t.Fatal(err)
	}
	if block != table.Blocks()[1] || offset != 1 {
		t.Fatalf("map(5) = (%d,%d), blocks %v", block, offset, table.Blocks())
	}
	if _, _, err := table.Map(12); err == nil {
		t.Fatal("unmapped position must fail")
	}

	// Simulate a cache match: retain one block for the caller, transfer it.
	shared := table.Blocks()[2]
	if err := a.Retain(shared); err != nil {
		t.Fatal(err)
	}
	other := NewTable(a)
	if err := other.Share([]int{shared}); err != nil {
		t.Fatal(err)
	}
	if got := a.Refs(shared); got != 2 {
		t.Fatalf("shared refs = %d, want 2", got)
	}
	table.Release()
	if got := a.Refs(shared); got != 1 {
		t.Fatalf("refs after first table release = %d, want 1", got)
	}
	other.Release()
	if got := a.Refs(shared); got != 0 {
		t.Fatalf("refs after second table release = %d, want 0", got)
	}
	stats := a.Stats()
	if stats.Used != 0 {
		t.Fatalf("leaked blocks: %+v", stats)
	}
}

func TestTableReleaseReportsAggregatedReleaseErrors(t *testing.T) {
	a, err := NewAllocator(4, 4)
	if err != nil {
		t.Fatal(err)
	}
	table := NewTable(a)
	if err := table.Cover(4); err != nil {
		t.Fatal(err)
	}
	id := table.Blocks()[0]
	// Force the allocator invariant violation externally: the table still
	// believes it owns the block, so its teardown must report the double
	// release instead of silently dropping it.
	if err := a.Release(id); err != nil {
		t.Fatal(err)
	}
	err = table.Release()
	if err == nil || !strings.Contains(err.Error(), "Release of free block") {
		t.Fatalf("table release error = %v, want aggregated double-release failure", err)
	}
	if err := table.Release(); err != nil {
		t.Fatalf("repeated table release must remain idempotent: %v", err)
	}
}

func TestTableSplitPrefixCopiesPartialBlock(t *testing.T) {
	a, err := NewAllocator(6, 4)
	if err != nil {
		t.Fatal(err)
	}
	table := NewTable(a)
	if err := table.Cover(12); err != nil {
		t.Fatal(err)
	}
	contents := map[int]string{}
	for _, id := range table.Blocks() {
		contents[id] = "block-" + string(rune('a'+id))
	}
	prefix, err := table.SplitPrefix(5, func(dst, src int) error {
		contents[dst] = contents[src]
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(prefix) != 2 {
		t.Fatalf("prefix blocks = %v, want two", prefix)
	}
	// SplitPrefix keeps the table's absolute logical mapping intact (12 positions).
	if table.Len() != 3 || table.Bytes() != 12 {
		t.Fatalf("table mapping changed size: len=%d bytes=%d, want 3/12", table.Len(), table.Bytes())
	}
	// Map positions 0..3 to the shared prefix[0] block; positions 4..7 to the table's
	// private copy of the partial block; positions 8..11 to the untouched suffix block.
	for pos := 0; pos < 12; pos++ {
		b, off, err := table.Map(pos)
		if err != nil || off != pos%4 {
			t.Fatalf("Map(%d) = (%d, %d, %v)", pos, b, off, err)
		}
	}
	bMap4, _, _ := table.Map(4)
	bMap8, _, _ := table.Map(8)
	bMap11, _, _ := table.Map(11)
	if bMap4 == prefix[1] {
		t.Fatal("table partial tail block still aliases cached prefix block")
	}
	if contents[bMap4] != contents[prefix[1]] {
		t.Fatalf("partial block was not copied: cached %q table %q",
			contents[prefix[1]], contents[bMap4])
	}
	if bMap8 != table.Blocks()[2] || bMap11 != table.Blocks()[2] || bMap8 == prefix[0] {
		t.Fatalf("suffix positions not mapped to original suffix block: %d", bMap8)
	}
	for _, id := range prefix {
		if err := a.Release(id); err != nil {
			t.Fatal(err)
		}
	}
	table.Release()
	if stats := a.Stats(); stats.Used != 0 {
		t.Fatalf("leaked blocks after split: %+v", stats)
	}
}

func TestTableSplitPrefixAligned(t *testing.T) {
	a, err := NewAllocator(4, 4)
	if err != nil {
		t.Fatal(err)
	}
	table := NewTable(a)
	if err := table.Cover(16); err != nil {
		t.Fatal(err)
	}
	all := table.Blocks()
	prefix, err := table.SplitPrefix(8, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(prefix) != 2 || table.Len() != 4 {
		t.Fatalf("prefix %v, table blocks %v (table must keep absolute mapping)", prefix, table.Blocks())
	}
	if prefix[0] != all[0] || prefix[1] != all[1] {
		t.Fatalf("prefix %v does not match original head %v", prefix, all)
	}
	for pos := 0; pos < 16; pos++ {
		b, off, err := table.Map(pos)
		if err != nil || b != all[pos/4] || off != pos%4 {
			t.Fatalf("Map(%d) = (%d, %d, %v), want original block %d offset %d", pos, b, off, err, all[pos/4], pos%4)
		}
	}
	for _, id := range prefix {
		if err := a.Release(id); err != nil {
			t.Fatal(err)
		}
	}
	table.Release()
	if stats := a.Stats(); stats.Used != 0 {
		t.Fatalf("leaked blocks: %+v", stats)
	}
}

func TestTableGrowFailureRollsBack(t *testing.T) {
	a, err := NewAllocator(2, 4)
	if err != nil {
		t.Fatal(err)
	}
	table := NewTable(a)
	if err := table.Grow(1); err != nil {
		t.Fatal(err)
	}
	if err := table.Grow(3); !errors.Is(err, ErrOutOfBlocks) {
		t.Fatalf("grow error = %v, want ErrOutOfBlocks", err)
	}
	if table.Len() != 1 {
		t.Fatalf("failed grow changed table: %v", table.Blocks())
	}
	if stats := a.Stats(); stats.Used != 1 {
		t.Fatalf("failed grow leaked blocks: %+v", stats)
	}
	table.Release()
}
