package qwen4exp

import (
	"fmt"
	"slices"

	"github.com/yuuka-ai/yuuka/model/binding"
	"github.com/yuuka-ai/yuuka/tensor"
)

// buildQwen4Bindings builds the model-owned logical GPU weight bindings from
// the loaded model fields. Fused physical tensors contribute explicit logical
// view keys backed by their row-view byte slices; vectors retain both their raw
// packed GGUF bytes/dtype and the decoded float32 slice.
func buildQwen4Bindings(m *Model, vecRefs map[string]vectorRef) ([]binding.Binding, error) {
	out := make([]binding.Binding, 0, 64*len(m.Layers))
	seen := make(map[string]bool)
	var bErr error
	addMat := func(name string, mat tensor.Matrix) {
		if bErr != nil {
			return
		}
		if mat.Rows <= 0 || mat.Cols <= 0 || len(mat.Data) == 0 {
			bErr = fmt.Errorf("qwen4exp: empty logical matrix binding %q", name)
			return
		}
		if seen[name] {
			bErr = fmt.Errorf("qwen4exp: duplicate weight binding %q", name)
			return
		}
		seen[name] = true
		out = append(out, binding.Binding{
			Name: name, Kind: binding.KindPacked, DType: mat.DType,
			Packed: mat.Data, Rows: mat.Rows, Cols: mat.Cols,
		})
	}
	addVec := func(name, physical string, floats []float32) error {
		vr, ok := vecRefs[physical]
		if !ok || len(floats) == 0 || len(vr.packed) == 0 {
			return fmt.Errorf("qwen4exp: missing vector source binding %q (from %q)", name, physical)
		}
		if seen[name] {
			return fmt.Errorf("qwen4exp: duplicate weight binding %q", name)
		}
		seen[name] = true
		out = append(out, binding.Binding{
			Name: name, Kind: binding.KindVector, DType: vr.dtype,
			Packed: vr.packed, Rows: vr.rows, Cols: vr.cols, Floats: floats,
		})
		return nil
	}
	addHC := func(prefix string, h HyperConnection, inject bool) error {
		if bErr != nil {
			return bErr
		}
		if err := addVec(prefix+"norm.weight", prefix+"norm.weight", h.Norm); err != nil {
			return err
		}
		addMat(prefix+"down.weight", h.Down)
		addMat(prefix+"up.weight", h.Up)
		if inject {
			addMat(prefix+"inject.weight", h.Inject)
		}
		return bErr
	}
	addQSA := func(p string, q, k, v, o, iq, ik tensor.Matrix, qn, kn, iqn, ikn []float32) error {
		addMat(p+"attn_q.weight", q)
		addMat(p+"attn_k.weight", k)
		addMat(p+"attn_v.weight", v)
		addMat(p+"attn_output.weight", o)
		addMat(p+"indexer.q_proj.weight", iq)
		addMat(p+"indexer.k_proj.weight", ik)
		for _, v := range []struct {
			suffix string
			vals   []float32
		}{{"attn_q_norm.weight", qn}, {"attn_k_norm.weight", kn}, {"indexer.q_norm.weight", iqn}, {"indexer.k_norm.weight", ikn}} {
			if err := addVec(p+v.suffix, p+v.suffix, v.vals); err != nil {
				return err
			}
		}
		return bErr
	}
	addMoE := func(p string, router, sgMat, su, sd, ge, ue, de tensor.Matrix, sg []float32) error {
		addMat(p+"ffn_gate_inp.weight", router)
		addMat(p+"ffn_gate_shexp.weight", sgMat)
		addMat(p+"ffn_up_shexp.weight", su)
		addMat(p+"ffn_down_shexp.weight", sd)
		addMat(p+"ffn_gate_exps.weight", ge)
		addMat(p+"ffn_up_exps.weight", ue)
		addMat(p+"ffn_down_exps.weight", de)
		return addVec(p+"ffn_gate_inp_shexp.weight", p+"ffn_gate_inp_shexp.weight", sg)
	}

	addMat("token_embd.weight", m.Embedding)
	if !m.outputTied {
		addMat("output.weight", m.Output)
	}
	if err := addHC("output_hc_", m.OutputHC, false); err != nil {
		return nil, err
	}
	for i, layer := range m.Layers {
		p := fmt.Sprintf("blk.%d.", i)
		if err := addHC(p+"hc_attn_", layer.AttnHC, true); err != nil {
			return nil, err
		}
		if err := addHC(p+"hc_ffn_", layer.FFNHC, true); err != nil {
			return nil, err
		}
		if w := layer.PLE; w != nil {
			addMat(p+"ple_key.weight", w.Key)
			addMat(p+"ple_value.weight", w.Value)
			for _, v := range []struct {
				suffix string
				vals   []float32
			}{{"ple_norm_key.weight", w.NormKey}, {"ple_norm_query.weight", w.NormQuery}, {"ple_norm_conv.weight", w.NormConv}} {
				if err := addVec(p+v.suffix, p+v.suffix, v.vals); err != nil {
					return nil, err
				}
			}
			if err := addVec(p+"ple_conv1d.weight", p+"ple_conv1d.weight", w.Conv); err != nil {
				return nil, err
			}
		}
		if w := layer.Recurrent; w != nil {
			addMat(p+"attn_qkv.weight", w.QKV)
			addMat(p+"attn_gate.weight", w.Gate)
			addMat(p+"ssm_out.weight", w.Out)
			addMat(p+"ssm_alpha.weight", w.Alpha)
			addMat(p+"ssm_beta.weight", w.Beta)
			for _, v := range []struct {
				suffix string
				vals   []float32
			}{{"ssm_conv1d.weight", w.Conv}, {"ssm_dt.bias", w.DT}, {"ssm_a", w.A}, {"ssm_norm.weight", w.Norm}} {
				if err := addVec(p+v.suffix, p+v.suffix, v.vals); err != nil {
					return nil, err
				}
			}
		} else if layer.QSA != nil {
			w := layer.QSA
			if err := addQSA(p, w.Q, w.K, w.V, w.O, w.IndexerQ, w.IndexerK, w.QNorm, w.KNorm, w.IndexerQNorm, w.IndexerKNorm); err != nil {
				return nil, err
			}
		}
		w := &layer.MoE
		if err := addMoE(p, w.Router, w.SharedGateMat, w.SharedUp, w.SharedDown,
			w.GateExps, w.UpExps, w.DownExps, w.SharedGate); err != nil {
			return nil, err
		}
	}
	if mtp := m.MTP; mtp != nil {
		p := fmt.Sprintf("blk.%d.", m.Config.BlockCount)
		if err := addHC(p+"hc_attn_", mtp.Block.AttnHC, true); err != nil {
			return nil, err
		}
		if err := addHC(p+"hc_ffn_", mtp.Block.FFNHC, true); err != nil {
			return nil, err
		}
		w := mtp.Block.QSA
		if w == nil {
			return nil, fmt.Errorf("qwen4exp: MTP block missing QSA weights")
		}
		if err := addQSA(p, w.Q, w.K, w.V, w.O, w.IndexerQ, w.IndexerK, w.QNorm, w.KNorm, w.IndexerQNorm, w.IndexerKNorm); err != nil {
			return nil, err
		}
		mw := &mtp.Block.MoE
		if err := addMoE(p, mw.Router, mw.SharedGateMat, mw.SharedUp, mw.SharedDown,
			mw.GateExps, mw.UpExps, mw.DownExps, mw.SharedGate); err != nil {
			return nil, err
		}
		addMat(p+"nextn.eh_proj.weight", mtp.EHProj)
		if err := addVec(p+"nextn.enorm.weight", p+"nextn.enorm.weight", mtp.ENorm); err != nil {
			return nil, err
		}
		if err := addVec(p+"nextn.hnorm.weight", p+"nextn.hnorm.weight", mtp.HNorm); err != nil {
			return nil, err
		}
		if err := addHC(p+"nextn.hc_head_", mtp.HeadHC, false); err != nil {
			return nil, err
		}
	}
	if bErr != nil {
		return nil, bErr
	}
	return out, nil
}

// Bindings returns a copy of the model-owned logical GPU weight bindings.
// Fused tensors appear under their explicit logical view names; unreferenced
// GGUF tensors (such as the host-only PLE table or fused parent containers) are
// not part of this list.
func (m *Model) Bindings() []binding.Binding {
	return slices.Clone(m.bindings)
}

// OutputTied reports whether the LM head shares token_embd.weight (no separate
// output.weight tensor exists in the source GGUF).
func (m *Model) OutputTied() bool {
	return m.outputTied
}

// PLEAdviseRandom returns a closure that applies MADV_RANDOM to the model's
// PLE table host mapping, or nil when the model has no staged PLE mapping.
// The closure calls AdviseRandomRead on the source tensor captured at Load
// time; callers should invoke it at most once (or let Madvise tolerate repeats).
func (m *Model) PLEAdviseRandom() func() error {
	t := m.pleSource
	if t == nil {
		return nil
	}
	return t.AdviseRandomRead
}
