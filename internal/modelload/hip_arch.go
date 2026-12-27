//go:build hip && linux

package modelload

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// HIPDeviceArchitecture returns the GCN architecture of the device a HIP
// backend would open, for example "gfx1151". It probes device 0 and closes it
// again, so a caller can resolve measured geometry before a backend exists.
// It is not a substitute for opening the backend: it reports the device, not
// the model.
func HIPDeviceArchitecture() (string, error) {
	dev, err := hip.Open(0)
	if err != nil {
		return "", fmt.Errorf("open HIP device 0: %w", err)
	}
	arch := dev.Info().GCNArch
	if err := dev.Close(); err != nil {
		return "", fmt.Errorf("close HIP device 0: %w", err)
	}
	return arch, nil
}
