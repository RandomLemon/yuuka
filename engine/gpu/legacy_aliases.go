//go:build hip && linux

package gpu

import (
	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/tensor"
)

// Temporary shared-contract aliases kept only while the qwen4exp files are
// moved out of the legacy gpu package. The following commit removes this file.
type Options = core.Options
type SessionOptions = core.SessionOptions
type GraphMode = core.GraphMode

const (
	DefaultKVType       = core.DefaultKVType
	defaultPrefillChunk = core.DefaultPrefillChunk
	maxSpecDraft        = core.MaxSpecDraft
	maxPrefillChunk     = core.MaxPrefillChunk

	GraphModeInherit  = core.GraphModeInherit
	GraphModeForceOn  = core.GraphModeForceOn
	GraphModeForceOff = core.GraphModeForceOff
)

func resolveSessionGraphMode(modelGraph bool, opts SessionOptions) (bool, error) {
	return core.ResolveSessionGraphMode(modelGraph, opts)
}

type weight struct {
	buf   *hip.Buffer
	dtype tensor.DType
}

type qwen4ModelOptions struct {
	Options
	Qwen4ExpOptions
}

type prefillOutput uint8

const (
	prefillLastLogit prefillOutput = iota
	prefillAllLogits
	prefillLastLogitFullFFN
	prefillTailLogit
)
