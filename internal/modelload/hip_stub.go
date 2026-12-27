//go:build !hip || !linux

package modelload

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/serving"
)

// NewHIPRuntime reports that the binary was built without HIP support.
func NewHIPRuntime(l *Loaded, capacity int, cfg HIPRuntimeConfig) (engine.Runtime, error) {
	return nil, fmt.Errorf("HIP backend is not built; use 'go build -tags hip'")
}

func newHIPServingBackend(l *Loaded, cfg ServingBackendConfig) (serving.Backend, error) {
	return nil, fmt.Errorf("HIP backend is not built; use 'go build -tags hip'")
}

// HIPDeviceArchitecture reports that the binary was built without HIP support.
func HIPDeviceArchitecture() (string, error) {
	return "", fmt.Errorf("HIP backend is not built; use 'go build -tags hip'")
}
