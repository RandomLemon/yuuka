//go:build hip && linux

package qwen35

import (
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
)

// qwen35OK is the shared fatal assertion under this package's name. The
// implementation is gputest.OK: a model-open, weight-upload, allocation, or ABI
// failure fails the test instead of skipping it.
func qwen35OK(t *testing.T, err error) { gputest.OK(t, err) }

// qwen35RequireHIP is the shared device probe under this package's name. The
// implementation is gputest.RequireHIP, the only place a GPU test may skip on
// an error.
func qwen35RequireHIP(t *testing.T) { gputest.RequireHIP(t) }
