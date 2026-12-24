package main

import (
	"context"
	"errors"
	"fmt"
	"testing"
)

func TestWrapRunGenerateError(t *testing.T) {
	if wrapRunGenerateError(nil) != nil {
		t.Fatal("nil error must stay nil")
	}
	if err := wrapRunGenerateError(fmt.Errorf("decode: %w", context.Canceled)); !errors.Is(err, context.Canceled) {
		t.Fatalf("wrapped context.Canceled lost identity: %v", err)
	}
	other := errors.New("device failure")
	if wrapRunGenerateError(other) != other {
		t.Fatal("non-cancellation error must pass through unchanged")
	}
}
