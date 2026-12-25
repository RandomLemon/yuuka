//go:build hip && linux

package qwen35

import (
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
	if err := core.ValidateMatrix("token_embd.weight", model.Embedding); err != nil {
		return err
	}
	if err := core.ValidateMatrix("output.weight", model.Output); err != nil {
		return err
	}
	for i := range model.Layers {
		layer := &model.Layers[i]
		prefix := fmt.Sprintf("blk.%d.", i)
		if layer.Full != nil {
			for name, matrix := range map[string]tensor.Matrix{
				prefix + "attn_q.weight":      layer.Full.Q,
				prefix + "attn_k.weight":      layer.Full.K,
				prefix + "attn_v.weight":      layer.Full.V,
				prefix + "attn_output.weight": layer.Full.O,
			} {
				if err := core.ValidateMatrix(name, matrix); err != nil {
					return err
				}
			}
		} else if layer.Rec != nil {
			for name, matrix := range map[string]tensor.Matrix{
				prefix + "attn_qkv.weight":  layer.Rec.QKV,
				prefix + "attn_gate.weight": layer.Rec.Gate,
				prefix + "ssm_out.weight":   layer.Rec.Out,
				prefix + "ssm_beta.weight":  layer.Rec.Beta,
				prefix + "ssm_alpha.weight": layer.Rec.Alpha,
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
				prefix + "ffn_gate_shexp.weight": moe.SharedGateMat,
				prefix + "ffn_up_shexp.weight":   moe.SharedUp,
				prefix + "ffn_down_shexp.weight": moe.SharedDown,
				prefix + "ffn_gate_inp.weight":   moe.Router,
			} {
				if err := core.ValidateMatrix(name, matrix); err != nil {
					return err
				}
			}
			for name, matrix := range map[string]tensor.Matrix{
				prefix + "ffn_gate_exps.weight": moe.GateExps,
				prefix + "ffn_up_exps.weight":   moe.UpExps,
				prefix + "ffn_down_exps.weight": moe.DownExps,
			} {
				if err := core.ValidateMoEMatrix(name, matrix); err != nil {
					return err
				}
			}
			continue
		}
		for name, matrix := range map[string]tensor.Matrix{
			prefix + "ffn_gate.weight": layer.FFN.Gate,
			prefix + "ffn_up.weight":   layer.FFN.Up,
			prefix + "ffn_down.weight": layer.FFN.Down,
		} {
			if err := core.ValidateMatrix(name, matrix); err != nil {
				return err
			}
		}
	}
	return nil
}
