package engine

import (
	"context"
	"errors"
	"testing"
)

func TestTokenDeliveryOrderAndTerminalStates(t *testing.T) {
	t.Run("all delivered until limit", func(t *testing.T) {
		var got []int32
		d := NewTokenDelivery(context.Background(), func(token int32) (bool, error) {
			got = append(got, token)
			return false, nil
		})
		d.OnDelivered = func(int32) {}
		d.Limit = func() bool { return len(got) >= 2 }
		if err := d.DeliverAll([]int32{1, 2, 3}); err != nil {
			t.Fatal(err)
		}
		if d.Stopped || !d.LimitHit || len(got) != 2 {
			t.Fatalf("got=%v stopped=%v limit=%v", got, d.Stopped, d.LimitHit)
		}
	})

	t.Run("stop token wins over limit", func(t *testing.T) {
		var got []int32
		d := NewTokenDelivery(context.Background(), func(token int32) (bool, error) {
			got = append(got, token)
			return token == 2, nil
		})
		d.Limit = func() bool { return len(got) >= 2 }
		if err := d.DeliverAll([]int32{1, 2}); err != nil {
			t.Fatal(err)
		}
		if !d.Stopped || d.LimitHit || len(got) != 2 {
			t.Fatalf("got=%v stopped=%v limit=%v", got, d.Stopped, d.LimitHit)
		}
	})

	t.Run("context before token", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		called := false
		d := NewTokenDelivery(ctx, func(int32) (bool, error) {
			called = true
			return false, nil
		})
		if err := d.DeliverAll([]int32{1}); !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if called {
			t.Fatal("Emit ran after cancellation")
		}
	})

	t.Run("context wins over emit error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		emitErr := errors.New("emit failed")
		d := NewTokenDelivery(ctx, func(int32) (bool, error) {
			cancel()
			return false, emitErr
		})
		if err := d.DeliverAll([]int32{1}); !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
	})

	t.Run("checkpoint runs before emit", func(t *testing.T) {
		var order []string
		d := NewTokenDelivery(context.Background(), func(token int32) (bool, error) {
			order = append(order, "emit")
			return false, nil
		})
		d.Checkpoint = func(int32) error {
			order = append(order, "check")
			return nil
		}
		if err := d.DeliverAll([]int32{1}); err != nil {
			t.Fatal(err)
		}
		if len(order) != 2 || order[0] != "check" || order[1] != "emit" {
			t.Fatalf("order = %v", order)
		}
	})
}
