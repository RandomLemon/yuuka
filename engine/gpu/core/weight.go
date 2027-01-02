//go:build hip && linux

package core

import (
	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Weight binds one packed device weight buffer to its tensor dtype.
type Weight struct {
	Buf   *hip.Buffer
	DType tensor.DType
}
