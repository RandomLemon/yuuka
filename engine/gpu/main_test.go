//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"os"
	"testing"
)

// moePrefillBenchmarkText is the fixed benchmark stream the prefill comparison
// driver tokenizes, so the attribution covers the same prefixes the release
// score uses. It is repeated rather than loaded from the driver's token file so
// the profile stays self-contained; the prefixes are identical because BPE
// encoding is deterministic for a leading token prefix.
const moePrefillBenchmarkText = "The quick brown fox jumps over the lazy dog. "

// sharedQwen4Real is the lazily loaded real-model fixture shared by the opt-in
// correctness and profiling tests in this package.
var sharedQwen4Real qwen4SharedRealModel

// TestMain closes the shared real-model fixture after every test file in the
// package has finished.
func TestMain(m *testing.M) {
	code := m.Run()
	if err := sharedQwen4Real.close(); err != nil {
		fmt.Fprintf(os.Stderr, "close shared qwen4exp GPU model: %v\n", err)
		if code == 0 {
			code = 1
		}
	}
	os.Exit(code)
}

func (s *qwen4SharedRealModel) close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var err error
	if s.model != nil {
		err = errors.Join(err, s.model.Close())
		s.model = nil
	}
	if s.reader != nil {
		err = errors.Join(err, s.reader.Close())
		s.reader = nil
	}
	s.spec = nil
	s.path = ""
	s.capacity = 0
	s.rowLimit = 0
	s.hcNormBF16 = false
	return err
}
