package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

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
		if err := addVec(prefix+tensorname.NormWeight, prefix+tensorname.NormWeight, h.Norm); err != nil {
			return err
		}
		addMat(prefix+tensorname.DownWeight, h.Down)
		addMat(prefix+tensorname.UpWeight, h.Up)
		if inject {
			addMat(prefix+tensorname.InjectWeight, h.Inject)
		}
		return bErr
	}
	addQSA := func(p string, q, k, v, o, iq, ik tensor.Matrix, qn, kn, iqn, ikn []float32) error {
		addMat(p+tensorname.AttnQ, q)
		addMat(p+tensorname.AttnK, k)
		addMat(p+tensorname.AttnV, v)
		addMat(p+tensorname.AttnOutput, o)
		addMat(p+tensorname.IndexerQProj, iq)
		addMat(p+tensorname.IndexerKProj, ik)
		for _, v := range []struct {
			suffix string
			vals   []float32
		}{{tensorname.AttnQNorm, qn}, {tensorname.AttnKNorm, kn}, {tensorname.IndexerQNorm, iqn}, {tensorname.IndexerKNorm, ikn}} {
			if err := addVec(p+v.suffix, p+v.suffix, v.vals); err != nil {
				return err
			}
		}
		return bErr
	}
	addMoE := func(p string, router, sgMat, su, sd, ge, ue, de tensor.Matrix, sg []float32) error {
		addMat(p+tensorname.FFNGateInp, router)
		addMat(p+tensorname.FFNGateSHEXP, sgMat)
		addMat(p+tensorname.FFNUpSHEXP, su)
		addMat(p+tensorname.FFNDownSHEXP, sd)
		addMat(p+tensorname.FFNGateExps, ge)
		addMat(p+tensorname.FFNUpExps, ue)
		addMat(p+tensorname.FFNDownExps, de)
		return addVec(p+tensorname.FFNGateInpSHEXP, p+tensorname.FFNGateInpSHEXP, sg)
	}

	addMat(tensorname.TokenEmbedding, m.Embedding)
	if !m.outputTied {
		addMat(tensorname.Output, m.Output)
	}
	if err := addHC(tensorname.OutputHCPrefix, m.OutputHC, false); err != nil {
		return nil, err
	}
	for i, layer := range m.Layers {
		p := tensorname.LayerPrefix(i)
		if err := addHC(p+tensorname.HCAttnPrefix, layer.AttnHC, true); err != nil {
			return nil, err
		}
		if err := addHC(p+tensorname.HCFFNPrefix, layer.FFNHC, true); err != nil {
			return nil, err
		}
		if w := layer.PLE; w != nil {
			addMat(p+tensorname.PLEKey, w.Key)
			addMat(p+tensorname.PLEValue, w.Value)
			for _, v := range []struct {
				suffix string
				vals   []float32
			}{{tensorname.PLENormKey, w.NormKey}, {tensorname.PLENormQuery, w.NormQuery}, {tensorname.PLENormConv, w.NormConv}} {
				if err := addVec(p+v.suffix, p+v.suffix, v.vals); err != nil {
					return nil, err
				}
			}
			if err := addVec(p+tensorname.PLEConv1D, p+tensorname.PLEConv1D, w.Conv); err != nil {
				return nil, err
			}
		}
		if w := layer.Recurrent; w != nil {
			addMat(p+tensorname.AttnQKV, w.QKV)
			addMat(p+tensorname.AttnGate, w.Gate)
			addMat(p+tensorname.SSMOut, w.Out)
			addMat(p+tensorname.SSMAlpha, w.Alpha)
			addMat(p+tensorname.SSMBeta, w.Beta)
			for _, v := range []struct {
				suffix string
				vals   []float32
			}{{tensorname.SSMConv1D, w.Conv}, {tensorname.SSMTimeStepBias, w.DT}, {tensorname.SSMA, w.A}, {tensorname.SSMNorm, w.Norm}} {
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
		p := tensorname.LayerPrefix(int(m.Config.BlockCount))
		if err := addHC(p+tensorname.HCAttnPrefix, mtp.Block.AttnHC, true); err != nil {
			return nil, err
		}
		if err := addHC(p+tensorname.HCFFNPrefix, mtp.Block.FFNHC, true); err != nil {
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
		addMat(p+tensorname.NextNEHProj, mtp.EHProj)
		if err := addVec(p+tensorname.NextNENorm, p+tensorname.NextNENorm, mtp.ENorm); err != nil {
			return nil, err
		}
		if err := addVec(p+tensorname.NextNHNorm, p+tensorname.NextNHNorm, mtp.HNorm); err != nil {
			return nil, err
		}
		if err := addHC(p+tensorname.NextNHCHeadPrefix, mtp.HeadHC, false); err != nil {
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
