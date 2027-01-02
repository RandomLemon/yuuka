//go:build hip && linux

package qwen4exp

import (
	"fmt"
	"math"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/model/binding"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

type qwen4WeightSpec struct {
	name          string
	dtype         tensor.DType
	packed        []byte
	floats        []float32
	cols, rows    int64
	matrix        bool
	expert        bool
	prefillMatrix bool
	packHCDown    bool
	reencode      bool
	reencodeBytes uint64
}

func (w qwen4WeightSpec) bytes() uint64 {
	return uint64(len(w.packed)) + uint64(len(w.floats))*4
}

// qwen4ReencodeEligible reports whether a weight spec would get a Q8_0 prefill
// copy when ReencodePrefillQ8 is enabled: a packed, block-quantized matrix
// other than Q8_0 itself that has a HIP route, covering routed experts and
// dense prefill projections. Hyper-connection parameters and the router keep
// their original arithmetic because they are consumed by dedicated kernels or
// choose expert assignments.
func qwen4ReencodeEligible(w qwen4WeightSpec) bool {
	if !w.matrix || len(w.packed) == 0 {
		return false
	}
	traits := route.DTypeTraits(w.dtype)
	if traits.Block.Bytes == 0 || traits.Decode == route.DecodeDense || w.dtype == tensor.Q8_0 {
		return false
	}
	if w.expert {
		return traits.HIPMoE
	}
	if !w.prefillMatrix || strings.HasPrefix(w.name, "output_hc_") ||
		strings.Contains(w.name, "hc_attn_") || strings.Contains(w.name, "hc_ffn_") ||
		strings.Contains(w.name, "hc_head_") || strings.Contains(w.name, "ffn_gate_inp") {
		return false
	}
	return traits.HIPDense
}

// q8ReencodeGeometry returns the resident byte size, row byte size, and row
// count of the Q8_0 prefill copy.
func (w qwen4WeightSpec) q8ReencodeGeometry() (uint64, uint64, int64, error) {
	if w.rows <= 0 || w.cols <= 0 || w.cols%32 != 0 {
		return 0, 0, 0, fmt.Errorf("gpu: tensor %q width %d cannot be re-encoded to Q8_0",
			w.name, w.cols)
	}
	rowBytes := uint64(w.cols/32) * 34
	if uint64(w.rows) > math.MaxUint64/rowBytes {
		return 0, 0, 0, fmt.Errorf("gpu: tensor %q Q8_0 re-encode size overflows", w.name)
	}
	return uint64(w.rows) * rowBytes, rowBytes, w.rows, nil
}

// qwen4Weights describes the exact device uploads. A single list drives
// capability checks, admission, and residency.
func qwen4Weights(model *modelqwen4exp.Model, blockSize int) ([]qwen4WeightSpec, error) {
	if model == nil || model.Config == nil || blockSize <= 0 || blockSize > math.MaxInt32 {
		return nil, fmt.Errorf("gpu: qwen4exp needs a loaded model and positive block size")
	}
	bindings := model.Bindings()
	if len(bindings) == 0 {
		return nil, fmt.Errorf("gpu: model has no weight bindings (must be loaded with modelqwen4exp.Load)")
	}
	bmap := make(map[string]binding.Binding, len(bindings))
	for _, b := range bindings {
		if _, dup := bmap[b.Name]; dup {
			return nil, fmt.Errorf("gpu: duplicate model weight binding %q", b.Name)
		}
		bmap[b.Name] = b
	}
	c := model.Config
	if int64(len(model.Layers)) != c.BlockCount || len(model.Layers) != len(c.CompressRatios) || len(model.Layers) == 0 {
		return nil, fmt.Errorf("gpu: inconsistent qwen4exp layer count")
	}
	if c.ExpertCount <= 0 || c.ExpertCount > 1024 || c.ExpertUsedCount <= 0 || c.ExpertUsedCount > min(32, c.ExpertCount) {
		return nil, fmt.Errorf("gpu: invalid qwen4exp router geometry %d/%d", c.ExpertUsedCount, c.ExpertCount)
	}
	if len(c.PLE.Layers) > 1 {
		return nil, fmt.Errorf("gpu: qwen4exp decode supports one PLE staging layer")
	}
	for i, ratio := range c.CompressRatios {
		if ratio < 0 || ratio == 1 || (ratio > 0 && int64(blockSize)%ratio != 0) {
			return nil, fmt.Errorf("gpu: block size %d does not support layer %d compression ratio %d", blockSize, i, ratio)
		}
		layer := &model.Layers[i]
		if (layer.QSA != nil) != (ratio > 0) || (layer.Recurrent != nil) != (ratio == 0) {
			return nil, fmt.Errorf("gpu: layer %d mixer does not match its compression ratio", i)
		}
		wantPLE := len(c.PLE.Layers) == 1 && c.PLE.Layers[0] == int64(i)
		if (layer.PLE != nil) != wantPLE {
			return nil, fmt.Errorf("gpu: layer %d PLE presence does not match metadata", i)
		}
	}
	switch model.PLETable.DType {
	case tensor.IQ4NL, tensor.BF16, tensor.F16, tensor.F32, tensor.Q8_0:
	default:
		return nil, fmt.Errorf("gpu: unsupported PLE table dtype %s", model.PLETable.DType)
	}
	if model.PLETable.Cols != c.PLE.HeadDim {
		return nil, fmt.Errorf("gpu: PLE table columns do not match PLE head width")
	}
	stride, err := model.PLETable.DType.RowBytes(c.PLE.HeadDim)
	if err != nil {
		return nil, fmt.Errorf("gpu: PLE table row: %w", err)
	}
	if model.PLETable.Rows <= 0 || uint64(len(model.PLETable.Data))%stride != 0 ||
		uint64(len(model.PLETable.Data))/stride != uint64(model.PLETable.Rows) {
		return nil, fmt.Errorf("gpu: invalid PLE table byte range")
	}

	var weights []qwen4WeightSpec
	var weightErr error
	addRaw := func(name string, data []byte, dtype tensor.DType) {
		weights = append(weights, qwen4WeightSpec{name: name, packed: data, dtype: dtype})
	}
	addPackedMatrix := func(name string, matrix tensor.Matrix, expert bool) {
		if weightErr != nil {
			return
		}
		if expert {
			weightErr = core.ValidateMoEMatrix(name, matrix)
		} else {
			weightErr = core.ValidateMatrix(name, matrix)
		}
		if weightErr != nil {
			return
		}
		b, ok := bmap[name]
		if !ok || b.Kind != binding.KindPacked {
			weightErr = fmt.Errorf("gpu: logical weight binding %q is missing or not packed", name)
			return
		}
		if matrix.Rows <= 0 || b.DType != matrix.DType || b.Rows != matrix.Rows ||
			b.Cols != matrix.Cols || !sameByteView(b.Packed, matrix.Data) {
			weightErr = fmt.Errorf("gpu: tensor %q does not match model weight binding", name)
			return
		}
		addRaw(name, b.Packed, b.DType)
		spec := &weights[len(weights)-1]
		spec.cols, spec.rows, spec.matrix, spec.expert = matrix.Cols, matrix.Rows, true, expert
		spec.prefillMatrix = !expert && name != "token_embd.weight" && name != "output.weight"
	}
	addMatrix := addPackedMatrix
	// addView uploads a logical row view of a fused parent (or a standalone
	// matrix) from its model-owned packed binding bytes.
	addView := addPackedMatrix
	addSpecial := func(name string, alternates []tensor.DType, cols, rows int64) {
		if weightErr != nil {
			return
		}
		b, ok := bmap[name]
		if !ok || b.Kind != binding.KindVector || len(b.Packed) == 0 {
			weightErr = fmt.Errorf("gpu: missing tensor %q packed vector binding", name)
			return
		}
		if b.Cols != cols || b.Rows != rows {
			weightErr = fmt.Errorf("gpu: tensor %q does not match qwen4exp shape %d x %d", name, rows, cols)
			return
		}
		allowed := b.DType == tensor.F32
		for _, dtype := range alternates {
			if b.DType == dtype {
				allowed = true
			}
		}
		if !allowed {
			weightErr = fmt.Errorf("gpu: tensor %q uses unsupported HIP dtype %s", name, b.DType)
			return
		}
		addRaw(name, b.Packed, b.DType)
	}
	addFloats := func(name string, values []float32) {
		if weightErr != nil {
			return
		}
		if len(values) == 0 {
			weightErr = fmt.Errorf("gpu: missing decoded parameters %q", name)
			return
		}
		b, ok := bmap[name]
		if !ok || b.Kind != binding.KindVector || len(b.Floats) != len(values) || &b.Floats[0] != &values[0] {
			weightErr = fmt.Errorf("gpu: decoded parameters %q do not match model vector binding", name)
			return
		}
		weights = append(weights, qwen4WeightSpec{name: name, floats: values, dtype: tensor.F32})
	}
	packedCap, packedSupported := route.PackedHCDownSupported(model.Config.HiddenSize, model.Config.HCCount, model.Config.HCLowRank)
	addHC := func(prefix string, h modelqwen4exp.HyperConnection, inject, packDown bool) {
		addFloats(prefix+"norm.weight", h.Norm)
		before := len(weights)
		addView(prefix+"down.weight", h.Down, false)
		if len(weights) > before {
			weights[before].packHCDown = packDown && packedSupported && h.Down.DType == tensor.BF16 && h.Up.DType == tensor.BF16 &&
				h.Down.Cols == packedCap.Hidden*packedCap.Streams && h.Down.Rows == packedCap.LowRank
		}
		addMatrix(prefix+"up.weight", h.Up, false)
		if inject {
			addView(prefix+"inject.weight", h.Inject, false)
		}
	}
	addMatrix("token_embd.weight", model.Embedding, false)
	if !model.OutputTied() {
		addMatrix("output.weight", model.Output, false)
	}
	addHC("output_hc_", model.OutputHC, false, false)
	for i, layer := range model.Layers {
		p := fmt.Sprintf("blk.%d.", i)
		addHC(p+"hc_attn_", layer.AttnHC, true, true)
		// The final sparse-attention FFN runs one row at a time with or without crop.
		batchedFFN := i != len(model.Layers)-1 || layer.QSA == nil || layer.PLE != nil
		addHC(p+"hc_ffn_", layer.FFNHC, true, batchedFFN)
		if w := layer.PLE; w != nil {
			addMatrix(p+"ple_key.weight", w.Key, false)
			addMatrix(p+"ple_value.weight", w.Value, false)
			addFloats(p+"ple_norm_key.weight", w.NormKey)
			addFloats(p+"ple_norm_query.weight", w.NormQuery)
			addFloats(p+"ple_norm_conv.weight", w.NormConv)
			addSpecial(p+"ple_conv1d.weight", []tensor.DType{tensor.F16, tensor.BF16}, c.PLE.ConvKernel, c.HCCount*c.HiddenSize)
		}
		if w := layer.Recurrent; w != nil {
			addView(p+"attn_qkv.weight", w.QKV, false)
			addView(p+"attn_gate.weight", w.Gate, false)
			addMatrix(p+"ssm_out.weight", w.Out, false)
			addView(p+"ssm_alpha.weight", w.Alpha, false)
			addView(p+"ssm_beta.weight", w.Beta, false)
			addFloats(p+"ssm_conv1d.weight", w.Conv)
			addFloats(p+"ssm_dt.bias", w.DT)
			addFloats(p+"ssm_a", w.A)
			addFloats(p+"ssm_norm.weight", w.Norm)
		} else {
			w := layer.QSA
			addMatrix(p+"attn_q.weight", w.Q, false)
			addMatrix(p+"attn_k.weight", w.K, false)
			addMatrix(p+"attn_v.weight", w.V, false)
			addMatrix(p+"attn_output.weight", w.O, false)
			addMatrix(p+"indexer.q_proj.weight", w.IndexerQ, false)
			addMatrix(p+"indexer.k_proj.weight", w.IndexerK, false)
			addFloats(p+"attn_q_norm.weight", w.QNorm)
			addFloats(p+"attn_k_norm.weight", w.KNorm)
			addFloats(p+"indexer.q_norm.weight", w.IndexerQNorm)
			addFloats(p+"indexer.k_norm.weight", w.IndexerKNorm)
		}
		w := layer.MoE
		addMatrix(p+"ffn_gate_inp.weight", w.Router, false)
		addMatrix(p+"ffn_gate_shexp.weight", w.SharedGateMat, false)
		addMatrix(p+"ffn_up_shexp.weight", w.SharedUp, false)
		addMatrix(p+"ffn_down_shexp.weight", w.SharedDown, false)
		addMatrix(p+"ffn_gate_exps.weight", w.GateExps, true)
		addMatrix(p+"ffn_up_exps.weight", w.UpExps, true)
		addMatrix(p+"ffn_down_exps.weight", w.DownExps, true)
		addSpecial(p+"ffn_gate_inp_shexp.weight", []tensor.DType{tensor.BF16}, c.HiddenSize, 1)
		if weightErr != nil {
			return nil, weightErr
		}
		if w.GateExps.DType != w.UpExps.DType {
			return nil, fmt.Errorf("gpu: %s expert gate and up dtypes differ", p)
		}
	}
	if mtp := model.MTP; mtp != nil {
		p := fmt.Sprintf("blk.%d.", c.BlockCount)
		addHC(p+"hc_attn_", mtp.Block.AttnHC, true, true)
		addHC(p+"hc_ffn_", mtp.Block.FFNHC, true, true)
		w := mtp.Block.QSA
		addMatrix(p+"attn_q.weight", w.Q, false)
		addMatrix(p+"attn_k.weight", w.K, false)
		addMatrix(p+"attn_v.weight", w.V, false)
		addMatrix(p+"attn_output.weight", w.O, false)
		addMatrix(p+"indexer.q_proj.weight", w.IndexerQ, false)
		addMatrix(p+"indexer.k_proj.weight", w.IndexerK, false)
		addFloats(p+"attn_q_norm.weight", w.QNorm)
		addFloats(p+"attn_k_norm.weight", w.KNorm)
		addFloats(p+"indexer.q_norm.weight", w.IndexerQNorm)
		addFloats(p+"indexer.k_norm.weight", w.IndexerKNorm)
		moe := mtp.Block.MoE
		addMatrix(p+"ffn_gate_inp.weight", moe.Router, false)
		addMatrix(p+"ffn_gate_shexp.weight", moe.SharedGateMat, false)
		addMatrix(p+"ffn_up_shexp.weight", moe.SharedUp, false)
		addMatrix(p+"ffn_down_shexp.weight", moe.SharedDown, false)
		addMatrix(p+"ffn_gate_exps.weight", moe.GateExps, true)
		addMatrix(p+"ffn_up_exps.weight", moe.UpExps, true)
		addMatrix(p+"ffn_down_exps.weight", moe.DownExps, true)
		addSpecial(p+"ffn_gate_inp_shexp.weight", []tensor.DType{tensor.BF16}, c.HiddenSize, 1)
		addMatrix(p+"nextn.eh_proj.weight", mtp.EHProj, false)
		addFloats(p+"nextn.enorm.weight", mtp.ENorm)
		addFloats(p+"nextn.hnorm.weight", mtp.HNorm)
		addHC(p+"nextn.hc_head_", mtp.HeadHC, false, false)
		if weightErr != nil {
			return nil, weightErr
		}
		if moe.GateExps.DType != moe.UpExps.DType {
			return nil, fmt.Errorf("gpu: %s expert gate and up dtypes differ", p)
		}
	}
	if weightErr != nil {
		return nil, weightErr
	}
	if len(weights) != len(bmap) {
		return nil, fmt.Errorf("gpu: emitted %d weight specs but model has %d bindings", len(weights), len(bmap))
	}
	return weights, nil
}

func sameByteView(a, b []byte) bool {
	return len(a) == len(b) && (len(a) == 0 || &a[0] == &b[0])
}
