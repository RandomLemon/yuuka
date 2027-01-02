package memory

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sync"
)

// ErrCacheFull reports that a prefix entry does not fit the configured cache
// limits. Ownership of the rejected blocks and state remains with the caller.
var ErrCacheFull = errors.New("memory: prefix cache is full")

// PrefixConfig defines the identity and capacity of a prefix cache.
type PrefixConfig struct {
	// Key identifies the model and every setting that affects KV values. Two
	// models or tokenizer configurations must not share a Key.
	Key string
	// MaxEntries bounds the number of cached prefixes. Zero uses 64.
	MaxEntries int
	// MaxBlocks bounds the number of blocks held by cached prefixes. Zero is
	// bounded only by the allocator.
	MaxBlocks int
	// MaxStateBytes bounds the aggregate host memory retained by cached
	// snapshot state and logits (len(state)+len(logits) per entry). Zero means
	// unlimited.
	MaxStateBytes int64
}

// CacheStats reports prefix-cache effectiveness and occupancy.
type CacheStats struct {
	Entries       int    `json:"entries"`
	Blocks        int    `json:"blocks"`
	Hits          uint64 `json:"hits"`
	Misses        uint64 `json:"misses"`
	Inserts       uint64 `json:"inserts"`
	Evictions     uint64 `json:"evictions"`
	Rejected      uint64 `json:"rejected"`
	ReleaseErrors uint64 `json:"release_errors"`
	BlockSize     int    `json:"block_size"`
	MaxEntries    int    `json:"max_entries"`
	MaxBlocks     int    `json:"max_blocks"`
	StateBytes    int64  `json:"state_bytes"`
	MaxStateBytes int64  `json:"max_state_bytes"`
}

type entryKey struct {
	hash [32]byte
	tag  string
}

type prefixEntry struct {
	key    entryKey
	tokens []int32
	blocks []int
	state  []byte
	logits []byte
	elem   *list.Element
}

// PrefixCache stores complete prompt prefixes. Lookup returns the longest
// cached token prefix of a prompt together with retained block references and
// the model state snapshot at that prefix length. It is safe for concurrent
// use.
type PrefixCache struct {
	alloc         *Allocator
	keyPrefix     []byte
	maxEntry      int
	maxBlocks     int
	maxStateBytes int64

	mu            sync.Mutex
	entries       map[entryKey]*prefixEntry
	order         *list.List // most recently used at the front
	blocks        int
	stateBytes    int64
	hits          uint64
	misses        uint64
	inserts       uint64
	evicted       uint64
	rejected      uint64
	releaseErrors uint64
}

// NewPrefixCache installs a cache as the allocator's eviction source.
func NewPrefixCache(a *Allocator, cfg PrefixConfig) *PrefixCache {
	if cfg.MaxEntries <= 0 {
		cfg.MaxEntries = 64
	}
	c := &PrefixCache{
		alloc:         a,
		keyPrefix:     []byte(cfg.Key),
		maxEntry:      cfg.MaxEntries,
		maxBlocks:     cfg.MaxBlocks,
		maxStateBytes: cfg.MaxStateBytes,
		entries:       make(map[entryKey]*prefixEntry),
		order:         list.New(),
	}
	a.SetEvictor(c.EvictBlocks)
	return c
}

// BlockSize returns the allocator block size.
func (c *PrefixCache) BlockSize() int { return c.alloc.BlockSize() }

// Key hashes a token prefix together with the configured model identity. The
// hash selects an insertion slot; Lookup also compares the full token slice so
// collisions cannot produce incorrect reuse.
func (c *PrefixCache) Key(tokens []int32) [32]byte {
	h := sha256.New()
	var scratch [8]byte
	h.Write([]byte("yuuka/prefix/v1\x00"))
	binary.LittleEndian.PutUint32(scratch[:4], uint32(c.alloc.BlockSize()))
	h.Write(scratch[:4])
	binary.LittleEndian.PutUint64(scratch[:], uint64(len(c.keyPrefix)))
	h.Write(scratch[:])
	h.Write(c.keyPrefix)
	binary.LittleEndian.PutUint64(scratch[:], uint64(len(tokens)))
	h.Write(scratch[:])
	for _, token := range tokens {
		binary.LittleEndian.PutUint32(scratch[:4], uint32(token))
		h.Write(scratch[:4])
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

// Match is a retained prefix snapshot. The cache holds the token and state
// slices; callers receive copies of the token and block lists and must either
// TakeBlocks for a table or Release the match.
type Match struct {
	Tokens []int32
	Blocks []int
	State  []byte
	Logits []byte
	taken  bool
}

// TakeBlocks transfers the cached block references to the caller. The match no
// longer releases them.
func (m *Match) TakeBlocks() []int {
	if m == nil || m.taken {
		return nil
	}
	m.taken = true
	return m.Blocks
}

// Release drops unused retained block references. It is a no-op after
// TakeBlocks. Release failures are aggregated.
func (m *Match) Release(a *Allocator) error {
	if m == nil || m.taken {
		return nil
	}
	var errs []error
	for _, id := range m.Blocks {
		if err := a.Release(id); err != nil {
			errs = append(errs, fmt.Errorf("memory: match release block %d: %w", id, err))
		}
	}
	m.Blocks = nil
	m.taken = true
	return errors.Join(errs...)
}

// Lookup returns the longest cached token prefix of prompt across all entry
// tags. The returned match holds retained block references that the caller
// must take or release.
func (c *PrefixCache) Lookup(prompt []int32) *Match {
	return c.LookupFiltered(prompt, nil)
}

// LookupFiltered returns the longest cached token prefix of prompt for which
// accept(state) is true (or any entry when accept is nil). This lets callers
// that require a specific snapshot capability (such as an MTP-ready envelope)
// fall back to a shorter acceptable cached prefix instead of missing on a
// longer incompatible entry. On equal token lengths, untagged entries are
// preferred deterministically. The returned match holds retained block
// references that the caller must take or release.
func (c *PrefixCache) LookupFiltered(prompt []int32, accept func(state []byte) bool) *Match {
	c.mu.Lock()
	defer c.mu.Unlock()
	var best *prefixEntry
	for _, entry := range c.entries {
		if len(entry.tokens) == 0 || len(entry.tokens) > len(prompt) {
			continue
		}
		if best != nil {
			if len(entry.tokens) < len(best.tokens) ||
				(len(entry.tokens) == len(best.tokens) && entry.key.tag != "") {
				continue
			}
		}
		if slices.Equal(entry.tokens, prompt[:len(entry.tokens)]) &&
			(accept == nil || accept(entry.state)) {
			best = entry
		}
	}
	if best == nil {
		c.misses++
		return nil
	}
	blocks := make([]int, len(best.blocks))
	for i, id := range best.blocks {
		if err := c.alloc.Retain(id); err != nil {
			for _, retained := range blocks[:i] {
				if rerr := c.alloc.Release(retained); rerr != nil {
					c.releaseErrors++
				}
			}
			c.misses++
			return nil
		}
		blocks[i] = id
	}
	c.hits++
	c.order.MoveToFront(best.elem)
	return &Match{
		Tokens: append([]int32(nil), best.tokens...),
		Blocks: blocks,
		State:  best.state,
		Logits: best.logits,
	}
}

// Insert adds an untagged prefix covering len(tokens) token positions. blocks
// must hold exactly the references covering those positions; ownership
// transfers to the cache on success and remains with the caller on error.
// state is the model snapshot at len(tokens) and logits is the serialized model
// output for the same position. Both are retained by the cache without copying.
func (c *PrefixCache) Insert(tokens []int32, blocks []int, state, logits []byte) error {
	return c.InsertTagged("", tokens, blocks, state, logits)
}

// InsertTagged inserts a prefix under a caller-supplied capability tag (for
// example "" for plain snapshots and "mtp" for MTP draft envelopes) so entries
// for identical token sequences with different snapshot capabilities coexist
// rather than overwriting each other. Rejection is transactional: capacity
// checks and LRU victim selection run before any entry (including an existing
// entry for the same key+tag) is removed, so a rejected insert never destroys
// an existing cache entry or its contents.
func (c *PrefixCache) InsertTagged(tag string, tokens []int32, blocks []int, state, logits []byte) error {
	if len(tokens) == 0 {
		return fmt.Errorf("memory: prefix tokens must not be empty")
	}
	want := (len(tokens) + c.alloc.BlockSize() - 1) / c.alloc.BlockSize()
	if len(blocks) != want {
		return fmt.Errorf("memory: prefix of %d tokens needs %d blocks, got %d",
			len(tokens), want, len(blocks))
	}
	for _, id := range blocks {
		if c.alloc.Refs(id) <= 0 {
			return fmt.Errorf("memory: prefix block %d is not referenced", id)
		}
	}
	key := entryKey{hash: c.Key(tokens), tag: tag}
	entryBytes := int64(len(state) + len(logits))

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.maxBlocks > 0 && len(blocks) > c.maxBlocks {
		c.rejected++
		return ErrCacheFull
	}
	if c.maxStateBytes > 0 && entryBytes > c.maxStateBytes {
		c.rejected++
		return ErrCacheFull
	}
	existing := c.entries[key]
	simCount := len(c.entries)
	simBlocks := c.blocks
	simStateBytes := c.stateBytes
	if existing != nil {
		simCount--
		simBlocks -= len(existing.blocks)
		simStateBytes -= entryStateBytes(existing)
	}
	var victims []*prefixEntry
	for el := c.order.Back(); el != nil; el = el.Prev() {
		if simCount+1 <= c.maxEntry &&
			(c.maxBlocks <= 0 || simBlocks+len(blocks) <= c.maxBlocks) &&
			(c.maxStateBytes <= 0 || simStateBytes+entryBytes <= c.maxStateBytes) {
			break
		}
		cand := el.Value.(*prefixEntry)
		if cand == existing {
			continue
		}
		victims = append(victims, cand)
		simCount--
		simBlocks -= len(cand.blocks)
		simStateBytes -= entryStateBytes(cand)
	}
	if simCount+1 > c.maxEntry ||
		(c.maxBlocks > 0 && simBlocks+len(blocks) > c.maxBlocks) ||
		(c.maxStateBytes > 0 && simStateBytes+entryBytes > c.maxStateBytes) {
		c.rejected++
		return ErrCacheFull
	}
	// Commit phase: capacity fit is guaranteed from here on.
	for _, v := range victims {
		c.removeLocked(v, true)
	}
	if existing != nil {
		c.removeLocked(existing, false)
	}
	entry := &prefixEntry{
		key:    key,
		tokens: append([]int32(nil), tokens...),
		blocks: blocks,
		state:  state,
		logits: logits,
	}
	entry.elem = c.order.PushFront(entry)
	c.entries[key] = entry
	c.blocks += len(blocks)
	c.stateBytes += entryBytes
	c.inserts++
	return nil
}

func entryStateBytes(entry *prefixEntry) int64 {
	return int64(len(entry.state) + len(entry.logits))
}

// EvictBlocks releases least-recently-used entries and returns the number of
// blocks whose reference count actually reached zero (and were returned to the
// allocator free list). Entries with no immediately releasable block (no block
// with Refs(id) == 1, e.g. every block is also held by an active request) are
// skipped so they are not evicted without freeing memory. It is the allocator eviction hook and is safe to call with
// need <= 0 (returns 0).
func (c *PrefixCache) EvictBlocks(need int) int {
	if need <= 0 {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	// Snapshot LRU order oldest-first so skipping shared-only entries visits
	// each current entry at most once.
	ordered := make([]*prefixEntry, 0, c.order.Len())
	for el := c.order.Back(); el != nil; el = el.Prev() {
		ordered = append(ordered, el.Value.(*prefixEntry))
	}
	freedBlocks := 0
	for _, entry := range ordered {
		if freedBlocks >= need {
			break
		}
		canFree := false
		for _, id := range entry.blocks {
			if c.alloc.Refs(id) == 1 {
				canFree = true
				break
			}
		}
		if !canFree {
			continue
		}
		freed, _ := c.removeLocked(entry, true)
		freedBlocks += freed
	}
	return freedBlocks
}

// Purge releases every cached prefix entry and aggregates any block release
// failures. Entries are removed even when a release fails.
func (c *PrefixCache) Purge() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	var errs []error
	for c.order.Len() > 0 {
		entry := c.order.Back().Value.(*prefixEntry)
		if _, err := c.removeLocked(entry, true); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// Stats returns the current cache view.
func (c *PrefixCache) Stats() CacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return CacheStats{
		Entries:       len(c.entries),
		Blocks:        c.blocks,
		Hits:          c.hits,
		Misses:        c.misses,
		Inserts:       c.inserts,
		Evictions:     c.evicted,
		Rejected:      c.rejected,
		ReleaseErrors: c.releaseErrors,
		BlockSize:     c.alloc.BlockSize(),
		MaxEntries:    c.maxEntry,
		MaxBlocks:     c.maxBlocks,
		StateBytes:    c.stateBytes,
		MaxStateBytes: c.maxStateBytes,
	}
}

// removeLocked removes entry from the cache maps/order and releases the
// cache's reference on each block, returning the number of blocks that
// actually reached refcount zero and any release failures. The entry is
// removed even if a release fails; releaseErrors counts failed blocks.
func (c *PrefixCache) removeLocked(entry *prefixEntry, eviction bool) (int, error) {
	if c.entries[entry.key] != entry {
		return 0, nil
	}
	if entry.elem != nil {
		c.order.Remove(entry.elem)
		entry.elem = nil
	}
	delete(c.entries, entry.key)
	freed := 0
	var errs []error
	for _, id := range entry.blocks {
		didFree, err := c.alloc.releaseBlock(id)
		if err != nil {
			c.releaseErrors++
			errs = append(errs, fmt.Errorf("memory: prefix release block %d: %w", id, err))
			continue
		}
		if didFree {
			freed++
		}
	}
	c.blocks -= len(entry.blocks)
	c.stateBytes -= entryStateBytes(entry)
	if eviction {
		c.evicted++
	}
	return freed, errors.Join(errs...)
}
