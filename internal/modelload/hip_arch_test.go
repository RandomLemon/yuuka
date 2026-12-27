//go:build hip && linux

package modelload

import "testing"

// TestHIPDeviceArchitecture checks that the device probe reports the
// architecture of the device a HIP backend would open. It skips only when no
// HIP device is available.
func TestHIPDeviceArchitecture(t *testing.T) {
	arch, err := HIPDeviceArchitecture()
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	if arch == "" {
		t.Fatal("empty device architecture")
	}
	t.Logf("device architecture %q", arch)
}
