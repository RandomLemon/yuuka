package engine

import (
	"context"
	"errors"
)

// TokenDelivery is the shared accepted-token delivery loop used by the MTP
// paths in engine, serving, and the HIP runtime bridge. It applies one
// cancellation, stop, budget, and accounting order: checkpoint before each
// token, emit, record a delivered token, stop on a stop token or callback stop,
// and only then check the output budget.
type TokenDelivery struct {
	// Ctx is checked before each token when Checkpoint is nil.
	Ctx context.Context
	// Emit delivers one accepted token. stop=true ends the loop cleanly.
	Emit func(token int32) (stop bool, err error)
	// Checkpoint runs before Emit for every token; nil checks Ctx.
	Checkpoint func(token int32) error
	// OnDelivered runs after Emit returns without error and before the stop and
	// budget checks.
	OnDelivered func(token int32)
	// Limit reports whether the output budget is full.
	Limit func() bool
	// Stopped records a stop token, filter stop, or callback stop.
	Stopped bool
	// LimitHit records that Limit became true after delivering a token.
	LimitHit bool
}

// NewTokenDelivery creates a delivery loop for ctx and emit.
func NewTokenDelivery(ctx context.Context, emit func(token int32) (stop bool, err error)) *TokenDelivery {
	return &TokenDelivery{Ctx: ctx, Emit: emit}
}

// Deliver delivers one accepted token. It returns stop=true when a stop token,
// callback stop, or the output budget ends delivery; callers distinguish the
// two through Stopped and LimitHit.
func (d *TokenDelivery) Deliver(token int32) (bool, error) {
	if d == nil || d.Emit == nil {
		return false, errors.New("engine: token delivery is not configured")
	}
	if d.Stopped || d.LimitHit {
		return true, nil
	}
	if d.Checkpoint != nil {
		if err := d.Checkpoint(token); err != nil {
			return false, err
		}
	} else if d.Ctx != nil {
		if err := d.Ctx.Err(); err != nil {
			return false, err
		}
	}
	stop, err := d.Emit(token)
	if err != nil {
		if d.Ctx != nil {
			if ctxErr := d.Ctx.Err(); ctxErr != nil {
				return false, ctxErr
			}
		}
		return false, err
	}
	if d.OnDelivered != nil {
		d.OnDelivered(token)
	}
	if stop {
		d.Stopped = true
		return true, nil
	}
	if d.Limit != nil && d.Limit() {
		d.LimitHit = true
		return true, nil
	}
	return false, nil
}

// DeliverAll delivers a verified token band in order and stops on the first
// stop, budget hit, or error.
func (d *TokenDelivery) DeliverAll(tokens []int32) error {
	for _, token := range tokens {
		stop, err := d.Deliver(token)
		if err != nil {
			return err
		}
		if stop {
			return nil
		}
	}
	return nil
}
