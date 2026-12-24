package memory

import (
	"bytes"
	"errors"
	"fmt"
	"testing"
)

// assertPoolIntact proves every block in the pool is free and unique by
// acquiring all of them and releasing them cleanly.
func assertPoolIntact(t *testing.T, a *Allocator) {
	t.Helper()
	all := make([]int, 0, a.Blocks())
	for i := 0; i < a.Blocks(); i++ {
		id, err := a.Acquire()
		if err != nil {
			t.Fatalf("pool damaged: failed to acquire all %d blocks at %d: %v (stats %+v)", a.Blocks(), i, err, a.Stats())
		}
		all = append(all, id)
	}
	seen := map[int]bool{}
	for _, id := range all {
		if seen[id] {
			t.Fatalf("duplicate block %d in free list", id)
		}
		seen[id] = true
	}
	for _, id := range all {
		if err := a.Release(id); err != nil {
			t.Fatalf("Release(%d): %v", id, err)
		}
	}
	if st := a.Stats(); st.Used != 0 || st.Free != a.Blocks() {
		t.Fatalf("pool stats not clean: %+v", st)
	}
}

func TestEvictBlocksSharedBlocksNotMiscounted(t *testing.T) {
	a, err := NewAllocator(12, 4)
	if err != nil {
		t.Fatal(err)
	}
	cache := NewPrefixCache(a, PrefixConfig{Key: "model", MaxBlocks: 12})
	tokA := []int32{1, 1, 1, 1, 2, 2, 2, 2} // 8 tokens = 2 blocks
	tokB := []int32{3, 3, 3, 3, 4, 4, 4, 4}

	blocksA := acquireBlocks(t, a, 2)
	if err := cache.Insert(tokA, blocksA, []byte("A"), nil); err != nil {
		t.Fatal(err)
	}
	// Active request holds all of A's cached blocks (refs become 2 each).
	for _, id := range blocksA {
		if err := a.Retain(id); err != nil {
			t.Fatal(err)
		}
	}
	blocksB := acquireBlocks(t, a, 2)
	if err := cache.Insert(tokB, blocksB, []byte("B"), nil); err != nil {
		t.Fatal(err)
	}
	// Touch B so B is MRU and A is oldest LRU.
	m := cache.Lookup(tokB)
	if m == nil {
		t.Fatal("B lookup failed")
	}
	m.Release(a)

	freed := cache.EvictBlocks(2)
	if freed != 2 {
		t.Fatalf("EvictBlocks(2) returned %d, want actual freed block count 2", freed)
	}
	if m := cache.Lookup(tokA); m == nil {
		t.Fatal("shared entry A was needlessly evicted when unshared B satisfied the need")
	} else {
		m.Release(a)
	}
	if m := cache.Lookup(tokB); m != nil {
		m.Release(a)
		t.Fatal("unshared entry B should have been evicted to free 2 blocks")
	}
	for _, id := range blocksA {
		if err := a.Release(id); err != nil { // drop active-request hold; cache still holds 1 ref
			t.Fatal(err)
		}
	}
	cache.Purge()
	assertPoolIntact(t, a)
}

func TestAcquireOutOfBlocksDoesNotCascadeSharedOnlyCache(t *testing.T) {
	a, err := NewAllocator(6, 4)
	if err != nil {
		t.Fatal(err)
	}
	cache := NewPrefixCache(a, PrefixConfig{Key: "model", MaxBlocks: 6})
	cached := acquireBlocks(t, a, 4) // 4 blocks in cache
	if err := cache.Insert(tokens(16), cached, []byte("s"), nil); err != nil {
		t.Fatal(err)
	}
	// Active request retains ALL 4 cached blocks so none can hit refcount 0 right now.
	for _, id := range cached {
		if err := a.Retain(id); err != nil {
			t.Fatal(err)
		}
	}
	held := acquireBlocks(t, a, 2) // consumes remaining 2 free blocks -> pool 100% full
	// A direct Acquire must return ErrOutOfBlocks without falsely reporting
	// success or wiping the 2 cached entries (their 4 shared blocks are still live).
	if _, err := a.Acquire(); !errors.Is(err, ErrOutOfBlocks) {
		t.Fatalf("Acquire on fully shared pool error = %v, want ErrOutOfBlocks", err)
	}
	if st := cache.Stats(); st.Entries != 1 {
		t.Fatalf("shared-only cache entry was evicted during a failing Acquire: %+v", st)
	}
	for _, id := range held {
		if err := a.Release(id); err != nil {
			t.Fatal(err)
		}
	}
	for _, id := range cached {
		if err := a.Release(id); err != nil { // active-request refs
			t.Fatal(err)
		}
	}
	cache.Purge()
	assertPoolIntact(t, a)
}

func TestPrefixInsertFailureKeepsExistingAndOthers(t *testing.T) {
	a, err := NewAllocator(16, 4)
	if err != nil {
		t.Fatal(err)
	}
	cache := NewPrefixCache(a, PrefixConfig{Key: "model", MaxEntries: 3, MaxBlocks: 5})
	p1 := tokens(8) // 2 blocks
	b1 := acquireBlocks(t, a, 2)
	if err := cache.Insert(p1, b1, []byte("old-state"), []byte("old-logits")); err != nil {
		t.Fatal(err)
	}
	p2 := tokens(4)
	p2[0] = 999 // distinct from p1 prefix
	b2 := acquireBlocks(t, a, 1)
	if err := cache.Insert(p2, b2, []byte("p2"), nil); err != nil {
		t.Fatal(err)
	}

	// Oversized insert (> maxBlocks) must fail without evicting p1 or p2.
	tooBig := tokens(24) // 6 blocks > maxBlocks 5
	bigBlocks := acquireBlocks(t, a, 6)
	if err := cache.Insert(tooBig, bigBlocks, []byte("big"), nil); !errors.Is(err, ErrCacheFull) {
		t.Fatalf("oversized insert error = %v, want ErrCacheFull", err)
	}
	if m := cache.Lookup(p1); m == nil || string(m.State) != "old-state" || !bytes.Equal(m.Logits, []byte("old-logits")) {
		t.Fatalf("existing entry p1 lost or corrupted after rejected insert: %+v", m)
	} else {
		m.Release(a)
	}
	if m := cache.Lookup(p2); m == nil {
		t.Fatal("unrelated entry p2 evicted by an oversized insert that should fail")
	} else {
		m.Release(a)
	}

	// Same-key invalid block slice rejection must also leave existing p1 intact.
	if err := cache.Insert(p1, b1[:1], []byte("bad"), nil); err == nil {
		t.Fatal("insert with wrong block count succeeded")
	}
	if m := cache.Lookup(p1); m == nil || string(m.State) != "old-state" {
		t.Fatal("same-key rejected insert destroyed previous entry")
	} else {
		m.Release(a)
	}

	// Successful replacement of p1 still works and updates state.
	nb := acquireBlocks(t, a, 2)
	if err := cache.Insert(p1, nb, []byte("new-state"), nil); err != nil {
		t.Fatalf("replacement insert failed: %v", err)
	}
	if m := cache.Lookup(p1); m == nil || string(m.State) != "new-state" {
		t.Fatal("replacement insert did not update state")
	} else {
		m.Release(a)
	}

	// Rejected oversized insert left ownership of bigBlocks with the caller.
	for _, id := range bigBlocks {
		if a.Refs(id) != 1 {
			t.Fatalf("rejected oversized insert touched caller block %d refs (want 1, got %d)", id, a.Refs(id))
		}
		if err := a.Release(id); err != nil {
			t.Fatal(err)
		}
	}
	cache.Purge()
	assertPoolIntact(t, a)
}

func TestLookupFilteredAndTaggedCoexistence(t *testing.T) {
	a, err := NewAllocator(20, 4)
	if err != nil {
		t.Fatal(err)
	}
	cache := NewPrefixCache(a, PrefixConfig{Key: "model", MaxEntries: 8, MaxBlocks: 20})

	shortTokens := tokens(4)
	longTokens := append(append([]int32(nil), shortTokens...), 50, 51, 52, 53) // len 8

	// Insert short MTP-tagged entry and long plain entry.
	if err := cache.InsertTagged("mtp", shortTokens, acquireBlocks(t, a, 1), []byte("MTP-state"), nil); err != nil {
		t.Fatal(err)
	}
	if err := cache.Insert(longTokens, acquireBlocks(t, a, 2), []byte("plain-state"), nil); err != nil {
		t.Fatal(err)
	}

	// LookupFiltered with accept predicate skips the longer plain state and finds
	// the shorter MTP-ready prefix.
	m := cache.LookupFiltered(longTokens, func(st []byte) bool { return string(st) == "MTP-state" })
	if m == nil || len(m.Tokens) != 4 || string(m.State) != "MTP-state" {
		t.Fatalf("LookupFiltered match = %+v, want 4-token MTP-state prefix", m)
	}
	m.Release(a)

	// Untagged Lookup returns the longest prefix (plain-state, len 8).
	if m := cache.Lookup(longTokens); m == nil || len(m.Tokens) != 8 || string(m.State) != "plain-state" {
		t.Fatalf("Lookup longest = %+v", m)
	} else {
		m.Release(a)
	}

	// Inserting the same shortTokens untagged must NOT overwrite the MTP-tagged entry.
	if err := cache.Insert(shortTokens, acquireBlocks(t, a, 1), []byte("plain-short"), nil); err != nil {
		t.Fatal(err)
	}
	m2 := cache.LookupFiltered(shortTokens, func(st []byte) bool { return string(st) == "MTP-state" })
	if m2 == nil || len(m2.Tokens) != 4 {
		t.Fatal("plain same-token insert clobbered the MTP-tagged entry")
	}
	m2.Release(a)

	cache.Purge()
	assertPoolIntact(t, a)
}

func TestTableSplitPrefixKeepsAbsoluteMapAndRefs(t *testing.T) {
	for _, positions := range []int{8, 6} { // aligned and non-aligned on blockSize=4
		t.Run(fmt.Sprint(positions), func(t *testing.T) {
			a, err := NewAllocator(12, 4)
			if err != nil {
				t.Fatal(err)
			}
			cache := NewPrefixCache(a, PrefixConfig{Key: "model", MaxBlocks: 12})
			table := NewTable(a)
			if err := table.Cover(20); err != nil { // 5 blocks
				t.Fatal(err)
			}
			origBlocks := table.Blocks()
			prefix, err := table.SplitPrefix(positions, func(dst, src int) error { return nil })
			if err != nil {
				t.Fatal(err)
			}
			if len(prefix) != (positions+3)/4 {
				t.Fatalf("prefix len = %d", len(prefix))
			}
			// Table must keep full absolute mapping capacity (5 blocks -> 20 positions).
			if table.Len() != 5 || table.Bytes() != 20 {
				t.Fatalf("table shrank after SplitPrefix: len=%d bytes=%d, want 5/20", table.Len(), table.Bytes())
			}
			for pos := 0; pos < 20; pos++ {
				b, off, err := table.Map(pos)
				if err != nil {
					t.Fatalf("Map(%d) failed after SplitPrefix(%d): %v", pos, positions, err)
				}
				if off != pos%4 {
					t.Fatalf("Map(%d) offset = %d, want %d", pos, off, pos%4)
				}
				// Every mapped position must belong to a live referenced block.
				if a.Refs(b) <= 0 {
					t.Fatalf("Map(%d) points at free block %d", pos, b)
				}
				// Suffix positions beyond the partial block map to the exact original
				// blocks; positions inside the partial block tail map to the private copy.
				if pos >= positions {
					idx := pos / 4
					if idx >= (positions+3)/4 {
						if b != origBlocks[idx] {
							t.Fatalf("suffix Map(%d) block = %d, want original block %d", pos, b, origBlocks[idx])
						}
					} else if b != table.Blocks()[idx] || b == prefix[idx] {
						t.Fatalf("partial-tail Map(%d) block = %d, want private copy %v (not cached %d)", pos, b, table.Blocks()[idx], prefix[idx])
					}
				}
			}
			// Table must remain usable to grow further positions.
			if err := table.Cover(24); err != nil {
				t.Fatalf("Cover after SplitPrefix failed: %v", err)
			}
			if _, _, err := table.Map(23); err != nil {
				t.Fatalf("Map(23) after Cover failed: %v", err)
			}

			// Path 1: cache takes prefix ownership, then table releases its own refs.
			prompt := tokens(positions)
			if err := cache.Insert(prompt, prefix, []byte("s"), nil); err != nil {
				t.Fatalf("cache.Insert: %v", err)
			}
			table.Release()
			m := cache.Lookup(prompt)
			if m == nil {
				t.Fatal("cached prefix missing after table release")
			}
			m.Release(a)
			cache.Purge()
			assertPoolIntact(t, a)

			// Path 2: non-cache use where caller releases returned prefix blocks
			// directly and keeps using table, then releases table.
			table2 := NewTable(a)
			if err := table2.Cover(16); err != nil {
				t.Fatal(err)
			}
			p2, err := table2.SplitPrefix(6, func(dst, src int) error { return nil })
			if err != nil {
				t.Fatal(err)
			}
			for _, id := range p2 {
				if err := a.Release(id); err != nil {
					t.Fatalf("release returned prefix ref: %v", err)
				}
			}
			for pos := 0; pos < 16; pos++ {
				if _, _, err := table2.Map(pos); err != nil {
					t.Fatalf("table2 Map(%d) after releasing prefix refs failed: %v", pos, err)
				}
			}
			table2.Release()
			assertPoolIntact(t, a)
		})
	}
}
