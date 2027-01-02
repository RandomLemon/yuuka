//go:build hip && linux

package qwen35

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"fmt"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
)

// validateModelSupport rejects unsupported dtypes and row widths before any
// device allocation. The planner never silently substitutes another path.
func validateModelSupport(model *modelqwen35.Model) error {
	if model == nil || model.Config == nil {
		return fmt.Errorf("nil model")
	}
	cfg := model.Config
	if err := core.ValidateMatrix(tensorname.TokenEmbedding, model.Embedding); err != nil {
		return err
	}
	if err := core.ValidateMatrix(tensorname.Output, model.Output); err != nil {
		return err
	}
	for i := range model.Layers {
		layer := &model.Layers[i]
		prefix := tensorname.LayerPrefix(i)
		if layer.Full != nil {
			for name, matrix := range map[string]tensor.Matrix{
				prefix + tensorname.AttnQ:      layer.Full.Q,
				prefix + tensorname.AttnK:      layer.Full.K,
				prefix + tensorname.AttnV:      layer.Full.V,
				prefix + tensorname.AttnOutput: layer.Full.O,
			} {
				if err := core.ValidateMatrix(name, matrix); err != nil {
					return err
				}
			}
		} else if layer.Rec != nil {
			for name, matrix := range map[string]tensor.Matrix{
				prefix + tensorname.AttnQKV:  layer.Rec.QKV,
				prefix + tensorname.AttnGate: layer.Rec.Gate,
				prefix + tensorname.SSMOut:   layer.Rec.Out,
				prefix + tensorname.SSMBeta:  layer.Rec.Beta,
				prefix + tensorname.SSMAlpha: layer.Rec.Alpha,
			} {
				if err := core.ValidateMatrix(name, matrix); err != nil {
					return err
				}
			}
		}
		if cfg.IsMoE() {
			moe := layer.MoE
			if moe == nil {
				return fmt.Errorf("blk.%d: MoE model layer has no expert tensors", i)
			}
			for name, matrix := range map[string]tensor.Matrix{
				prefix + tensorname.FFNGateSHEXP: moe.SharedGateMat,
				prefix + tensorname.FFNUpSHEXP:   moe.SharedUp,
				prefix + tensorname.FFNDownSHEXP: moe.SharedDown,
				prefix + tensorname.FFNGateInp:   moe.Router,
			} {
				if err := core.ValidateMatrix(name, matrix); err != nil {
					return err
				}
			}
			for name, matrix := range map[string]tensor.Matrix{
				prefix + tensorname.FFNGateExps: moe.GateExps,
				prefix + tensorname.FFNUpExps:   moe.UpExps,
				prefix + tensorname.FFNDownExps: moe.DownExps,
			} {
				if err := core.ValidateMoEMatrix(name, matrix); err != nil {
					return err
				}
			}
			continue
		}
		for name, matrix := range map[string]tensor.Matrix{
			prefix + tensorname.FFNGate: layer.FFN.Gate,
			prefix + tensorname.FFNUp:   layer.FFN.Up,
			prefix + tensorname.FFNDown: layer.FFN.Down,
		} {
			if err := core.ValidateMatrix(name, matrix); err != nil {
				return err
			}
		}
	}
	return nil
}
