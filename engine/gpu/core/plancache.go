//go:build hip && linux

package core

import (
	"errors"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// PlanCache stores built plans under a caller-defined comparable key and
// invalidates them as one set when the model generation advances. A key must
// name every input that selects a distinct plan topology or bound buffer, so
// two plans that differ in any of them can never alias one entry.
//
// The cache owns the plans it holds: Sync and Close close them, and the caller
// must not close a plan it received from Get, GetOrBuild, or Range. A plan the
// caller built itself stays the caller's until Put takes it.
//
// A PlanCache is not safe for concurrent use; the owning session serializes
// every access with its model lock.
type PlanCache[K comparable] struct {
	plans  map[K]*hip.Plan
	gen    uint64
	synced bool
}

// Sync closes every cached plan when gen differs from the generation the cache
// last saw, records gen, and returns the joined cleanup error. It is the
// generation-based invalidation: a model that resized its workspace or changed
// a route advances its generation, and every session drops its cached plans on
// its next submission.
func (c *PlanCache[K]) Sync(gen uint64) error {
	if c.synced && c.gen == gen {
		return nil
	}
	err := c.Close()
	c.gen, c.synced = gen, true
	return err
}

// Get returns the cached plan for key, or nil when the key is absent.
func (c *PlanCache[K]) Get(key K) *hip.Plan { return c.plans[key] }

// GetOrBuild returns the cached plan for key, and builds and caches it on a
// miss. A build error is returned unchanged and nothing is cached.
func (c *PlanCache[K]) GetOrBuild(key K, build func() (*hip.Plan, error)) (*hip.Plan, error) {
	if plan := c.plans[key]; plan != nil {
		return plan, nil
	}
	plan, err := build()
	if err != nil {
		return nil, err
	}
	if plan == nil {
		return nil, errors.New("gpu: plan builder returned no plan and no error")
	}
	c.Put(key, plan)
	return plan, nil
}

// Put caches plan under key and takes ownership of it. A plan already cached
// under that key is replaced and stays the caller's to close.
func (c *PlanCache[K]) Put(key K, plan *hip.Plan) {
	if c.plans == nil {
		c.plans = make(map[K]*hip.Plan)
	}
	c.plans[key] = plan
}

// Len returns the number of cached plans.
func (c *PlanCache[K]) Len() int { return len(c.plans) }

// Range calls fn for every cached plan. The iteration order is unspecified; a
// caller that needs a stable order collects the keys and sorts them.
func (c *PlanCache[K]) Range(fn func(key K, plan *hip.Plan)) {
	for key, plan := range c.plans {
		fn(key, plan)
	}
}

// Close closes every cached plan and empties the cache, joining all cleanup
// errors.
func (c *PlanCache[K]) Close() error {
	var err error
	for _, plan := range c.plans {
		if plan != nil {
			err = errors.Join(err, plan.Close())
		}
	}
	c.plans = nil
	return err
}

// PlanCacheSet pairs a production plan cache with an isolated diagnostic cache
// under one generation. A diagnostic build never reads or writes the production
// cache, so a measurement switch can neither alias nor evict a production
// plan, and one Sync invalidates both.
type PlanCacheSet[K, D comparable] struct {
	production PlanCache[K]
	diagnostic PlanCache[D]
}

// Production returns the production cache.
func (s *PlanCacheSet[K, D]) Production() *PlanCache[K] { return &s.production }

// Diagnostic returns the isolated diagnostic cache.
func (s *PlanCacheSet[K, D]) Diagnostic() *PlanCache[D] { return &s.diagnostic }

// Sync invalidates both caches when gen advanced and returns the joined
// cleanup error.
func (s *PlanCacheSet[K, D]) Sync(gen uint64) error {
	return errors.Join(s.production.Sync(gen), s.diagnostic.Sync(gen))
}

// Close closes both caches and returns the joined cleanup error.
func (s *PlanCacheSet[K, D]) Close() error {
	return errors.Join(s.production.Close(), s.diagnostic.Close())
}
