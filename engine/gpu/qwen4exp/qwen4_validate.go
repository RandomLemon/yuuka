//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"fmt"
	"math"
	"strings"

	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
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
	if !w.prefillMatrix || strings.HasPrefix(w.name, tensorname.OutputHCPrefix) ||
		strings.Contains(w.name, tensorname.HCAttnPrefix) || strings.Contains(w.name, tensorname.HCFFNPrefix) ||
		strings.Contains(w.name, tensorname.HCHeadPrefix) || strings.Contains(w.name, tensorname.FFNGateInpPrefix) {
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
		spec.prefillMatrix = !expert && name != tensorname.TokenEmbedding && name != tensorname.Output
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
		addFloats(prefix+tensorname.NormWeight, h.Norm)
		before := len(weights)
		addView(prefix+tensorname.DownWeight, h.Down, false)
		if len(weights) > before {
			weights[before].packHCDown = packDown && packedSupported && h.Down.DType == tensor.BF16 && h.Up.DType == tensor.BF16 &&
				h.Down.Cols == packedCap.Hidden*packedCap.Streams && h.Down.Rows == packedCap.LowRank
		}
		addMatrix(prefix+tensorname.UpWeight, h.Up, false)
		if inject {
			addView(prefix+tensorname.InjectWeight, h.Inject, false)
		}
	}
	addMatrix(tensorname.TokenEmbedding, model.Embedding, false)
	if !model.OutputTied() {
		addMatrix(tensorname.Output, model.Output, false)
	}
	addHC(tensorname.OutputHCPrefix, model.OutputHC, false, false)
	for i, layer := range model.Layers {
		p := tensorname.LayerPrefix(i)
		addHC(p+tensorname.HCAttnPrefix, layer.AttnHC, true, true)
		// The final sparse-attention FFN runs one row at a time with or without crop.
		batchedFFN := i != len(model.Layers)-1 || layer.QSA == nil || layer.PLE != nil
		addHC(p+tensorname.HCFFNPrefix, layer.FFNHC, true, batchedFFN)
		if w := layer.PLE; w != nil {
			addMatrix(p+tensorname.PLEKey, w.Key, false)
			addMatrix(p+tensorname.PLEValue, w.Value, false)
			addFloats(p+tensorname.PLENormKey, w.NormKey)
			addFloats(p+tensorname.PLENormQuery, w.NormQuery)
			addFloats(p+tensorname.PLENormConv, w.NormConv)
			addSpecial(p+tensorname.PLEConv1D, []tensor.DType{tensor.F16, tensor.BF16}, c.PLE.ConvKernel, c.HCCount*c.HiddenSize)
		}
		if w := layer.Recurrent; w != nil {
			addView(p+tensorname.AttnQKV, w.QKV, false)
			addView(p+tensorname.AttnGate, w.Gate, false)
			addMatrix(p+tensorname.SSMOut, w.Out, false)
			addView(p+tensorname.SSMAlpha, w.Alpha, false)
			addView(p+tensorname.SSMBeta, w.Beta, false)
			addFloats(p+tensorname.SSMConv1D, w.Conv)
			addFloats(p+tensorname.SSMTimeStepBias, w.DT)
			addFloats(p+tensorname.SSMA, w.A)
			addFloats(p+tensorname.SSMNorm, w.Norm)
		} else {
			w := layer.QSA
			addMatrix(p+tensorname.AttnQ, w.Q, false)
			addMatrix(p+tensorname.AttnK, w.K, false)
			addMatrix(p+tensorname.AttnV, w.V, false)
			addMatrix(p+tensorname.AttnOutput, w.O, false)
			addMatrix(p+tensorname.IndexerQProj, w.IndexerQ, false)
			addMatrix(p+tensorname.IndexerKProj, w.IndexerK, false)
			addFloats(p+tensorname.AttnQNorm, w.QNorm)
			addFloats(p+tensorname.AttnKNorm, w.KNorm)
			addFloats(p+tensorname.IndexerQNorm, w.IndexerQNorm)
			addFloats(p+tensorname.IndexerKNorm, w.IndexerKNorm)
		}
		w := layer.MoE
		addMatrix(p+tensorname.FFNGateInp, w.Router, false)
		addMatrix(p+tensorname.FFNGateSHEXP, w.SharedGateMat, false)
		addMatrix(p+tensorname.FFNUpSHEXP, w.SharedUp, false)
		addMatrix(p+tensorname.FFNDownSHEXP, w.SharedDown, false)
		addMatrix(p+tensorname.FFNGateExps, w.GateExps, true)
		addMatrix(p+tensorname.FFNUpExps, w.UpExps, true)
		addMatrix(p+tensorname.FFNDownExps, w.DownExps, true)
		addSpecial(p+tensorname.FFNGateInpSHEXP, []tensor.DType{tensor.BF16}, c.HiddenSize, 1)
		if weightErr != nil {
			return nil, weightErr
		}
		if w.GateExps.DType != w.UpExps.DType {
			return nil, fmt.Errorf("gpu: %s expert gate and up dtypes differ", p)
		}
	}
	if mtp := model.MTP; mtp != nil {
		p := tensorname.LayerPrefix(int(c.BlockCount))
		addHC(p+tensorname.HCAttnPrefix, mtp.Block.AttnHC, true, true)
		addHC(p+tensorname.HCFFNPrefix, mtp.Block.FFNHC, true, true)
		w := mtp.Block.QSA
		addMatrix(p+tensorname.AttnQ, w.Q, false)
		addMatrix(p+tensorname.AttnK, w.K, false)
		addMatrix(p+tensorname.AttnV, w.V, false)
		addMatrix(p+tensorname.AttnOutput, w.O, false)
		addMatrix(p+tensorname.IndexerQProj, w.IndexerQ, false)
		addMatrix(p+tensorname.IndexerKProj, w.IndexerK, false)
		addFloats(p+tensorname.AttnQNorm, w.QNorm)
		addFloats(p+tensorname.AttnKNorm, w.KNorm)
		addFloats(p+tensorname.IndexerQNorm, w.IndexerQNorm)
		addFloats(p+tensorname.IndexerKNorm, w.IndexerKNorm)
		moe := mtp.Block.MoE
		addMatrix(p+tensorname.FFNGateInp, moe.Router, false)
		addMatrix(p+tensorname.FFNGateSHEXP, moe.SharedGateMat, false)
		addMatrix(p+tensorname.FFNUpSHEXP, moe.SharedUp, false)
		addMatrix(p+tensorname.FFNDownSHEXP, moe.SharedDown, false)
		addMatrix(p+tensorname.FFNGateExps, moe.GateExps, true)
		addMatrix(p+tensorname.FFNUpExps, moe.UpExps, true)
		addMatrix(p+tensorname.FFNDownExps, moe.DownExps, true)
		addSpecial(p+tensorname.FFNGateInpSHEXP, []tensor.DType{tensor.BF16}, c.HiddenSize, 1)
		addMatrix(p+tensorname.NextNEHProj, mtp.EHProj, false)
		addFloats(p+tensorname.NextNENorm, mtp.ENorm)
		addFloats(p+tensorname.NextNHNorm, mtp.HNorm)
		addHC(p+tensorname.NextNHCHeadPrefix, mtp.HeadHC, false, false)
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
