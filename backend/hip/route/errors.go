//go:build hip && linux

package route

import "errors"

// ErrUnsupported reports a capability limit in a forced route request.
//
// The backend package re-exports this sentinel so errors.Is keeps classifying
// route rejections as hip.ErrUnsupported across the package boundary.
var ErrUnsupported = errors.New("hip: unsupported")
