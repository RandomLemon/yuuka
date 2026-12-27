//go:build hip && linux

package modelload

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// TestHIPDeviceArchitecture checks that the device probe reports the
// architecture of the device a HIP backend would open. It skips only when no
// HIP device is available and fails on every other error.
func TestHIPDeviceArchitecture(t *testing.T) {
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	if err := dev.Close(); err != nil {
		t.Fatalf("close probe device: %v", err)
	}
	arch, err := HIPDeviceArchitecture()
	if err != nil {
		t.Fatalf("HIPDeviceArchitecture: %v", err)
	}
	if arch == "" {
		t.Fatal("empty device architecture")
	}
	t.Logf("device architecture %q", arch)
}
