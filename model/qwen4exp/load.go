package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"fmt"
	"github.com/yuuka-ai/yuuka/tensor/quant"
	"strconv"
	"strings"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/binding"
	"github.com/yuuka-ai/yuuka/tensor"
)

const pleTableName = tensorname.PLETable

// HyperConnection holds the weights for mixing residual streams and injecting
// a sublayer result. The final output mix has no injection weights.
type HyperConnection struct {
	Norm             []float32
	Down, Up, Inject tensor.Matrix
}

// PLE holds the projections, norms, and depthwise convolution of one PLE layer.
type PLE struct {
	Key, Value                   tensor.Matrix
	NormKey, NormQuery, NormConv []float32
	Conv                         []float32
}

// Recurrent holds the Gated DeltaNet weights of a recurrent layer.
type Recurrent struct {
	QKV, Gate, Out, Alpha, Beta tensor.Matrix
	Conv, DT, A, Norm           []float32
}

// QSA holds the sparse attention projections, norms, and indexer weights.
type QSA struct {
	Q, K, V, O                 tensor.Matrix
	QNorm, KNorm               []float32
	IndexerQ, IndexerK         tensor.Matrix
	IndexerQNorm, IndexerKNorm []float32
}

// MoE holds the router, shared expert, and routed experts. The last three
// matrices expose rank-3 storage as contiguous rows grouped by expert. Field
// order is not a contract; CPU conversions map fields by name.
type MoE struct {
	Router                              tensor.Matrix
	SharedGate                          []float32
	SharedGateMat, SharedUp, SharedDown tensor.Matrix
	GateExps, UpExps, DownExps          tensor.Matrix
}

// Layer is one decoder block. Exactly one of QSA and Recurrent is present.
// PLE is present only at the layer indices declared in metadata.
type Layer struct {
	AttnHC, FFNHC HyperConnection
	PLE           *PLE
	QSA           *QSA
	Recurrent     *Recurrent
	MoE           MoE
}

// MTP is the multi-token-prediction draft head that follows the text trunk.
// Block is a full-attention QSA layer that runs on a residual synthesized from
// the target hidden state and the next token embedding. Load binds the block
// and the nextn projections; only an MTP-capable runtime executes them.
type MTP struct {
	Block        Layer
	Ratio        int64
	EHProj       tensor.Matrix
	ENorm, HNorm []float32
	HeadHC       HyperConnection
}

// Model owns decoded vectors and borrows read-only packed matrices from the
// GGUF reader. The caller must keep the reader open while using the model.
type Model struct {
	Config            *Config
	Embedding, Output tensor.Matrix
	OutputHC          HyperConnection
	PLETable          tensor.Matrix
	Layers            []Layer
	MTP               *MTP

	backboneBytes uint64
	outputTied    bool
	bindings      []binding.Binding
	pleSource     *gguf.Tensor
}

// MemoryBudget describes packed weight sizes and F16 cache payloads, excluding
// allocator overhead and partial indexer blocks. IndexerF16BytesByRatio maps
// each compression ratio to the combined bytes of one key per layer using it.
type MemoryBudget struct {
	BackboneBytes, PLETableBytes uint64
	KVF16BytesPerToken           uint64
	IndexerF16BytesByRatio       map[int64]uint64
	IndexerF16BytesPerToken      float64
}

// MemorySummary returns the weight sizes and cache budgets for the topology.
func (m *Model) MemorySummary() MemoryBudget {
	c := m.Config
	budget := MemoryBudget{
		BackboneBytes:          m.backboneBytes,
		PLETableBytes:          uint64(len(m.PLETable.Data)),
		IndexerF16BytesByRatio: make(map[int64]uint64),
	}
	for _, ratio := range c.AllRatios() {
		if ratio > 0 {
			budget.KVF16BytesPerToken += 4 * uint64(c.kvWidth) // Key and value, 2 bytes each.
			budget.IndexerF16BytesByRatio[ratio] += 2 * uint64(c.IndexerHeadDim)
			budget.IndexerF16BytesPerToken += 2 * float64(c.IndexerHeadDim) / float64(ratio)
		}
	}
	return budget
}

// Load validates tensor roles and shapes and binds packed matrices without
// copying them. Only vectors and depthwise convolutions are decoded.
func Load(r *gguf.Reader) (*Model, error) {
	c, err := LoadConfig(r)
	if err != nil {
		return nil, err
	}
	m := &Model{Config: c}
	l := tensorLoader{reader: r, vecRefs: make(map[string]vectorRef)}
	m.Embedding = l.lookup(tensorname.TokenEmbedding, c.HiddenSize, c.VocabSize)
	if _, ok := r.Tensor(tensorname.Output); ok {
		m.Output = l.matrix(tensorname.Output, c.HiddenSize, c.VocabSize)
	} else {
		m.Output = m.Embedding
		m.outputTied = true
	}
	m.OutputHC = l.hyperConnection(c, tensorname.OutputHCPrefix, false)
	var pleRows int64
	if info, ok := r.Tensor(pleTableName); ok {
		pleRows = info.Rows()
	}
	m.PLETable = l.lookup(pleTableName, c.PLE.HeadDim, pleRows)
	if l.err != nil {
		return nil, l.err
	}
	if uint64(m.PLETable.Rows) < c.PLE.minRows {
		return nil, fmt.Errorf("%w: %s has %d rows, needs at least %d", gguf.ErrInvalidModel, pleTableName, m.PLETable.Rows, c.PLE.minRows)
	}

	m.Layers = make([]Layer, c.BlockCount)
	for _, i := range c.PLE.Layers {
		m.Layers[i].PLE = &PLE{}
	}
	for i, ratio := range c.CompressRatios {
		l.prefix = tensorname.LayerPrefix(i)
		layer := &m.Layers[i]
		layer.AttnHC = l.hyperConnection(c, tensorname.HCAttnPrefix, true)
		layer.FFNHC = l.hyperConnection(c, tensorname.HCFFNPrefix, true)
		if layer.PLE != nil {
			*layer.PLE = PLE{
				Key:       l.matrix(tensorname.PLEKey, c.HiddenSize, c.hcWidth),
				Value:     l.matrix(tensorname.PLEValue, c.HiddenSize, c.HiddenSize),
				NormKey:   l.floats(tensorname.PLENormKey, c.hcWidth),
				NormQuery: l.floats(tensorname.PLENormQuery, c.hcWidth),
				NormConv:  l.floats(tensorname.PLENormConv, c.hcWidth),
				Conv:      l.floats(tensorname.PLEConv1D, c.PLE.ConvKernel, c.hcWidth),
			}
		}
		if ratio == 0 {
			layer.Recurrent = l.recurrent(c)
		} else {
			layer.QSA = l.qsa(c)
		}
		layer.MoE = l.moe(c)
		if l.err != nil {
			return nil, l.err
		}
	}
	if c.NextNPredictLayers == 1 {
		l.prefix = tensorname.LayerPrefix(int(c.BlockCount))
		mtp := &MTP{
			Ratio:  c.MTPCompressRatio,
			EHProj: l.matrix(tensorname.NextNEHProj, 2*c.HiddenSize, c.HiddenSize),
			ENorm:  l.floats(tensorname.NextNENorm, c.HiddenSize),
			HNorm:  l.floats(tensorname.NextNHNorm, c.hcWidth),
			HeadHC: l.hyperConnection(c, tensorname.NextNHCHeadPrefix, false),
		}
		mtp.Block.AttnHC = l.hyperConnection(c, tensorname.HCAttnPrefix, true)
		mtp.Block.FFNHC = l.hyperConnection(c, tensorname.HCFFNPrefix, true)
		mtp.Block.QSA = l.qsa(c)
		mtp.Block.MoE = l.moe(c)
		if l.err != nil {
			return nil, l.err
		}
		m.MTP = mtp
	}
	for _, info := range r.Tensors() {
		if info.Name != pleTableName && trunkTensor(info.Name, c.BlockCount) {
			m.backboneBytes += info.Bytes
		}
	}
	if info, ok := r.Tensor(pleTableName); ok && len(c.PLE.Layers) != 0 {
		if data, err := info.Data(); err == nil && len(data) > 0 &&
			len(data) == len(m.PLETable.Data) && &data[0] == &m.PLETable.Data[0] {
			m.pleSource = info
		}
	}
	m.bindings, err = buildQwen4Bindings(m, l.vecRefs)
	if err != nil {
		return nil, err
	}
	return m, nil
}

// qsa binds the sparse-attention projections, norms, and indexer of the
// current layer prefix.
func (l *tensorLoader) qsa(c *Config) *QSA {
	qsa := &QSA{
		Q:            l.matrix(tensorname.AttnQ, c.HiddenSize, c.queryWidth*2),
		K:            l.matrix(tensorname.AttnK, c.HiddenSize, c.kvWidth),
		V:            l.matrix(tensorname.AttnV, c.HiddenSize, c.kvWidth),
		O:            l.matrix(tensorname.AttnOutput, c.queryWidth, c.HiddenSize),
		QNorm:        l.floats(tensorname.AttnQNorm, c.HeadDim),
		KNorm:        l.floats(tensorname.AttnKNorm, c.HeadDim),
		IndexerQ:     l.matrix(tensorname.IndexerQProj, c.HiddenSize, c.indexerWidth),
		IndexerK:     l.matrix(tensorname.IndexerKProj, c.HiddenSize, c.IndexerHeadDim),
		IndexerQNorm: l.floats(tensorname.IndexerQNorm, c.IndexerHeadDim),
		IndexerKNorm: l.floats(tensorname.IndexerKNorm, c.IndexerHeadDim),
	}
	return qsa
}

// moe binds the router, shared expert, and routed experts of the current layer
// prefix and requires the two routed gate/up matrices to share a dtype.
func (l *tensorLoader) moe(c *Config) MoE {
	moe := MoE{
		Router:        l.matrix(tensorname.FFNGateInp, c.HiddenSize, c.ExpertCount),
		SharedGate:    l.floats(tensorname.FFNGateInpSHEXP, c.HiddenSize),
		SharedGateMat: l.matrix(tensorname.FFNGateSHEXP, c.HiddenSize, c.SharedFFNSize),
		SharedUp:      l.matrix(tensorname.FFNUpSHEXP, c.HiddenSize, c.SharedFFNSize),
		SharedDown:    l.matrix(tensorname.FFNDownSHEXP, c.SharedFFNSize, c.HiddenSize),
		GateExps:      l.matrix(tensorname.FFNGateExps, c.HiddenSize, c.ExpertFFNSize, c.ExpertCount),
		UpExps:        l.matrix(tensorname.FFNUpExps, c.HiddenSize, c.ExpertFFNSize, c.ExpertCount),
		DownExps:      l.matrix(tensorname.FFNDownExps, c.ExpertFFNSize, c.HiddenSize, c.ExpertCount),
	}
	if l.err != nil {
		return moe
	}
	if moe.GateExps.DType != moe.UpExps.DType {
		l.err = fmt.Errorf("%w: %sffn_gate_exps.weight and %sffn_up_exps.weight have different dtypes (%s and %s)",
			gguf.ErrInvalidModel, l.prefix, l.prefix, moe.GateExps.DType, moe.UpExps.DType)
	}
	return moe
}

// trunkTensor reports whether a tensor name belongs to one of the executed
// text-trunk blocks. The MTP draft block is bound for the draft head but kept
// out of the trunk backbone budget.
func trunkTensor(name string, blocks int64) bool {
	rest, ok := strings.CutPrefix(name, tensorname.LayerRoot)
	if !ok {
		return true
	}
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return true
	}
	index, err := strconv.ParseInt(rest[:dot], 10, 64)
	return err != nil || index < blocks
}

// splitRows returns rows[start:start+rows] of a packed matrix as a zero-copy
// view over the same storage.
func splitRows(m tensor.Matrix, start, rows int64) (tensor.Matrix, error) {
	rowBytes, err := m.DType.RowBytes(m.Cols)
	if err != nil {
		return tensor.Matrix{}, err
	}
	if start < 0 || rows <= 0 || start > m.Rows-rows {
		return tensor.Matrix{}, fmt.Errorf("row range [%d,%d) exceeds %d rows", start, start+rows, m.Rows)
	}
	first, last := uint64(start)*rowBytes, uint64(start+rows)*rowBytes
	if last > uint64(len(m.Data)) {
		return tensor.Matrix{}, fmt.Errorf("row range [%d,%d) exceeds %d data bytes", start, start+rows, len(m.Data))
	}
	return tensor.Matrix{Data: m.Data[first:last], Rows: rows, Cols: m.Cols, DType: m.DType}, nil
}

// tensorLoader retains the first load error so each layer can bind its
// tensors together without decoding any subsequent tensors after a failure.
type vectorRef struct {
	dtype  tensor.DType
	rows   int64
	cols   int64
	packed []byte
}

type tensorLoader struct {
	reader  *gguf.Reader
	prefix  string
	err     error
	vecRefs map[string]vectorRef
}

func (l *tensorLoader) hyperConnection(c *Config, prefix string, inject bool) HyperConnection {
	hc := HyperConnection{Norm: l.floats(prefix+tensorname.NormWeight, c.hcWidth)}
	if inject && l.exists(prefix+"down_inject.weight") {
		fused := l.matrix(prefix+"down_inject.weight", c.hcWidth, c.HCLowRank+c.HCCount)
		hc.Down = l.split("down_inject.weight", fused, 0, c.HCLowRank)
		hc.Inject = l.split("down_inject.weight", fused, c.HCLowRank, c.HCCount)
	} else {
		hc.Down = l.matrix(prefix+tensorname.DownWeight, c.hcWidth, c.HCLowRank)
		if inject {
			hc.Inject = l.matrix(prefix+tensorname.InjectWeight, c.hcWidth, c.HCCount)
		}
	}
	hc.Up = l.matrix(prefix+tensorname.UpWeight, c.HCLowRank, c.hcWidth)
	return hc
}

// recurrent binds the Gated DeltaNet weights of the current layer. Converters
// that pack the query/gate and beta/alpha projections together store them in
// one tensor, so both layouts are accepted.
func (l *tensorLoader) recurrent(c *Config) *Recurrent {
	rec := &Recurrent{
		Out:  l.matrix(tensorname.SSMOut, c.SSMInnerSize, c.HiddenSize),
		Conv: l.floats(tensorname.SSMConv1D, c.SSMConvKernel, c.convWidth),
		DT:   l.floats(tensorname.SSMTimeStepBias, c.SSMTimeStepRank),
		A:    l.floats(tensorname.SSMA, c.SSMTimeStepRank),
		Norm: l.floats(tensorname.SSMNorm, c.SSMStateSize),
	}
	if l.exists(tensorname.AttnQKVGate) {
		fused := l.matrix(tensorname.AttnQKVGate, c.HiddenSize, c.convWidth+c.SSMInnerSize)
		rec.QKV = l.split(tensorname.AttnQKVGate, fused, 0, c.convWidth)
		rec.Gate = l.split(tensorname.AttnQKVGate, fused, c.convWidth, c.SSMInnerSize)
	} else {
		rec.QKV = l.matrix(tensorname.AttnQKV, c.HiddenSize, c.convWidth)
		rec.Gate = l.matrix(tensorname.AttnGate, c.HiddenSize, c.SSMInnerSize)
	}
	if l.exists(tensorname.SSMBetaAlpha) {
		fused := l.matrix(tensorname.SSMBetaAlpha, c.HiddenSize, 2*c.SSMTimeStepRank)
		rec.Beta = l.split(tensorname.SSMBetaAlpha, fused, 0, c.SSMTimeStepRank)
		rec.Alpha = l.split(tensorname.SSMBetaAlpha, fused, c.SSMTimeStepRank, c.SSMTimeStepRank)
	} else {
		rec.Alpha = l.matrix(tensorname.SSMAlpha, c.HiddenSize, c.SSMTimeStepRank)
		rec.Beta = l.matrix(tensorname.SSMBeta, c.HiddenSize, c.SSMTimeStepRank)
	}
	return rec
}

func (l *tensorLoader) exists(name string) bool {
	if l.err != nil {
		return false
	}
	_, ok := l.reader.Tensor(l.prefix + name)
	return ok
}

func (l *tensorLoader) split(name string, m tensor.Matrix, start, rows int64) tensor.Matrix {
	if l.err != nil {
		return tensor.Matrix{}
	}
	view, err := splitRows(m, start, rows)
	if err != nil {
		l.err = fmt.Errorf("tensor %q row view: %w", l.prefix+name, err)
	}
	return view
}

func (l *tensorLoader) shaped(name string, dims []int64) *gguf.Tensor {
	if l.err != nil {
		return nil
	}
	name = l.prefix + name
	info, ok := l.reader.Tensor(name)
	if !ok {
		l.err = fmt.Errorf("%w: missing tensor %q", gguf.ErrInvalidModel, name)
		return nil
	}
	if len(info.Dimensions) == len(dims) {
		match := true
		for i, dim := range dims {
			if dim <= 0 || uint64(dim) != info.Dimensions[i] {
				match = false
				break
			}
		}
		if match {
			return info
		}
	}
	l.err = fmt.Errorf("%w: tensor %q has shape %s, want %v", gguf.ErrInvalidModel, name, info.ShapeString(), dims)
	return nil
}

func (l *tensorLoader) matrix(name string, dims ...int64) tensor.Matrix {
	info := l.shaped(name, dims)
	if info == nil {
		return tensor.Matrix{}
	}
	return l.packedMatrix(info)
}

func (l *tensorLoader) lookup(name string, dims ...int64) tensor.Matrix {
	info := l.shaped(name, dims)
	if info == nil {
		return tensor.Matrix{}
	}
	if !quant.Supported(info.DType) {
		l.err = fmt.Errorf("tensor %q lookup: %w: %s", info.Name, tensor.ErrUnsupportedDType, info.DType)
		return tensor.Matrix{}
	}
	return l.packedMatrix(info)
}

func (l *tensorLoader) packedMatrix(info *gguf.Tensor) tensor.Matrix {
	m, err := info.Matrix()
	if err == nil {
		if !quant.Supported(m.DType) {
			err = fmt.Errorf("%w: %s", tensor.ErrUnsupportedDType, m.DType)
		} else {
			err = m.Validate()
		}
	}
	if err != nil {
		l.err = fmt.Errorf("tensor %q: %w", info.Name, err)
	}
	return m
}

func (l *tensorLoader) floats(name string, dims ...int64) []float32 {
	info := l.shaped(name, dims)
	if info == nil {
		return nil
	}
	switch info.DType {
	case tensor.F32, tensor.F16, tensor.BF16:
	default:
		l.err = fmt.Errorf("tensor %q requires F32, F16, or BF16: %w: %s", info.Name, tensor.ErrUnsupportedDType, info.DType)
		return nil
	}
	data, err := info.Data()
	if err != nil {
		l.err = err
		return nil
	}
	values := make([]float32, info.Elements())
	if err := quant.DequantizeRow(values, info.DType, data); err != nil {
		l.err = fmt.Errorf("tensor %q: %w", info.Name, err)
		return nil
	}
	l.vecRefs[l.prefix+name] = vectorRef{
		dtype: info.DType, rows: info.Rows(), cols: info.Columns(), packed: data,
	}
	return values
}
