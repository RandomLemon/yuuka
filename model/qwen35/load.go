package qwen35

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"encoding/binary"
	"fmt"
	"github.com/yuuka-ai/yuuka/tensor/quant"
	"math"
	"slices"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/binding"
	"github.com/yuuka-ai/yuuka/tensor"
)

// FullAttention holds one full GQA attention layer.
type FullAttention struct {
	Q     tensor.Matrix
	K     tensor.Matrix
	V     tensor.Matrix
	O     tensor.Matrix
	QNorm []float32
	KNorm []float32
}

// Recurrent holds one gated delta-net linear-attention layer.
type Recurrent struct {
	QKV   tensor.Matrix
	Gate  tensor.Matrix
	Out   tensor.Matrix
	Beta  tensor.Matrix
	Alpha tensor.Matrix
	Conv  []float32
	DT    []float32
	A     []float32
	Norm  []float32
}

// FFN is the dense SwiGLU feed-forward block.
type FFN struct {
	Gate tensor.Matrix
	Up   tensor.Matrix
	Down tensor.Matrix
}

// MoEFFN holds the routed experts and shared expert used by qwen35moe. Field
// order is not a contract; CPU conversions map fields by name.
// GateExps, UpExps, and DownExps are rank-3 packed expert tensors exposed as
// contiguous expert slices.
type MoEFFN struct {
	Router        tensor.Matrix
	SharedGate    []float32
	SharedGateMat tensor.Matrix
	SharedUp      tensor.Matrix
	SharedDown    tensor.Matrix
	GateExps      tensor.Matrix
	UpExps        tensor.Matrix
	DownExps      tensor.Matrix
}

// Layer is one decoder block.
type Layer struct {
	AttnNorm []float32
	PostNorm []float32
	Full     *FullAttention
	Rec      *Recurrent
	FFN      FFN
	MoE      *MoEFFN
}

// Model owns tensor descriptors that borrow the GGUF reader's mappings. The
// reader must stay open for the model's lifetime.
type Model struct {
	Config        *Config
	Embedding     tensor.Matrix
	Output        tensor.Matrix
	OutputNorm    []float32
	Layers        []Layer
	outputIsTied  bool
	embeddingRowB uint64
	bindings      []binding.Binding
}

// Load validates required tensors and builds the model view. It does not copy
// weight bytes; all matrices reference the reader's read-only mapping.
func Load(r *gguf.Reader) (*Model, error) {
	cfg, err := LoadConfig(r)
	if err != nil {
		return nil, err
	}
	m := &Model{Config: cfg}
	var boundNames []string
	lm := func(name string, rows, cols int) (tensor.Matrix, error) {
		boundNames = append(boundNames, name)
		return loadMatrix(r, name, rows, cols)
	}
	lv := func(name string, n int) ([]float32, error) {
		boundNames = append(boundNames, name)
		return loadVector(r, name, n)
	}
	lf := func(name string, n int) ([]float32, error) {
		boundNames = append(boundNames, name)
		return loadF32(r, name, n)
	}
	le := func(name string, rows, cols, e int) (tensor.Matrix, error) {
		boundNames = append(boundNames, name)
		return loadExperts(r, name, rows, cols, e)
	}
	m.Embedding, err = lm(tensorname.TokenEmbedding, cfg.VocabSize, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	m.embeddingRowB, _ = m.Embedding.DType.RowBytes(m.Embedding.Cols)
	if _, ok := r.Tensor(tensorname.Output); ok {
		m.Output, err = lm(tensorname.Output, cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
	} else {
		m.Output = m.Embedding
		m.outputIsTied = true
	}
	m.OutputNorm, err = lv(tensorname.OutputNorm, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	m.Layers = make([]Layer, cfg.BlockCount)
	qDim := cfg.HeadCount * cfg.HeadDim * 2
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	oDim := cfg.HeadCount * cfg.HeadDim
	convDim := 2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize
	for i := range m.Layers {
		layer := &m.Layers[i]
		if layer.AttnNorm, err = lv(tensorname.Layer(i, tensorname.AttnNorm), cfg.HiddenSize); err != nil {
			return nil, err
		}
		if layer.PostNorm, err = lv(tensorname.Layer(i, tensorname.PostAttentionNorm), cfg.HiddenSize); err != nil {
			return nil, err
		}
		if cfg.IsRecurrent(i) {
			rec := &Recurrent{}
			prefix := tensorname.LayerPrefix(i)
			if rec.QKV, err = lm(prefix+tensorname.AttnQKV, convDim, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if rec.Gate, err = lm(prefix+tensorname.AttnGate, cfg.SSMInnerSize, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if rec.Out, err = lm(prefix+tensorname.SSMOut, cfg.HiddenSize, cfg.SSMInnerSize); err != nil {
				return nil, err
			}
			if rec.Beta, err = lm(prefix+tensorname.SSMBeta, cfg.SSMTimeStepRank, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if rec.Alpha, err = lm(prefix+tensorname.SSMAlpha, cfg.SSMTimeStepRank, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if rec.Conv, err = lf(prefix+tensorname.SSMConv1D, cfg.SSMConvKernel*convDim); err != nil {
				return nil, err
			}
			if rec.DT, err = lv(prefix+tensorname.SSMTimeStepBias, cfg.SSMTimeStepRank); err != nil {
				return nil, err
			}
			if rec.A, err = lv(prefix+tensorname.SSMA, cfg.SSMTimeStepRank); err != nil {
				return nil, err
			}
			if rec.Norm, err = lv(prefix+tensorname.SSMNorm, cfg.SSMStateSize); err != nil {
				return nil, err
			}
			layer.Rec = rec
		} else {
			full := &FullAttention{}
			prefix := tensorname.LayerPrefix(i)
			if full.Q, err = lm(prefix+tensorname.AttnQ, qDim, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if full.K, err = lm(prefix+tensorname.AttnK, kvDim, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if full.V, err = lm(prefix+tensorname.AttnV, kvDim, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if full.O, err = lm(prefix+tensorname.AttnOutput, cfg.HiddenSize, oDim); err != nil {
				return nil, err
			}
			if full.QNorm, err = lv(prefix+tensorname.AttnQNorm, cfg.HeadDim); err != nil {
				return nil, err
			}
			if full.KNorm, err = lv(prefix+tensorname.AttnKNorm, cfg.HeadDim); err != nil {
				return nil, err
			}
			layer.Full = full
		}
		prefix := tensorname.LayerPrefix(i)
		if cfg.IsMoE() {
			moe := &MoEFFN{}
			if moe.Router, err = lm(prefix+tensorname.FFNGateInp, cfg.ExpertCount, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if moe.SharedGate, err = lv(prefix+tensorname.FFNGateInpSHEXP, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if moe.SharedGateMat, err = lm(prefix+tensorname.FFNGateSHEXP, cfg.SharedFFNSize, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if moe.SharedUp, err = lm(prefix+tensorname.FFNUpSHEXP, cfg.SharedFFNSize, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if moe.SharedDown, err = lm(prefix+tensorname.FFNDownSHEXP, cfg.HiddenSize, cfg.SharedFFNSize); err != nil {
				return nil, err
			}
			if moe.GateExps, err = le(prefix+tensorname.FFNGateExps,
				cfg.ExpertFFNSize, cfg.HiddenSize, cfg.ExpertCount); err != nil {
				return nil, err
			}
			if moe.UpExps, err = le(prefix+tensorname.FFNUpExps,
				cfg.ExpertFFNSize, cfg.HiddenSize, cfg.ExpertCount); err != nil {
				return nil, err
			}
			if moe.DownExps, err = le(prefix+tensorname.FFNDownExps,
				cfg.HiddenSize, cfg.ExpertFFNSize, cfg.ExpertCount); err != nil {
				return nil, err
			}
			layer.MoE = moe
			continue
		}
		if layer.FFN.Gate, err = lm(prefix+tensorname.FFNGate, cfg.FFNSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if layer.FFN.Up, err = lm(prefix+tensorname.FFNUp, cfg.FFNSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if layer.FFN.Down, err = lm(prefix+tensorname.FFNDown, cfg.HiddenSize, cfg.FFNSize); err != nil {
			return nil, err
		}
	}
	seen := make(map[string]bool, len(boundNames))
	m.bindings = make([]binding.Binding, 0, len(boundNames))
	for _, name := range boundNames {
		if seen[name] {
			continue
		}
		seen[name] = true
		info, ok := r.Tensor(name)
		if !ok {
			return nil, fmt.Errorf("binding tensor %q missing after load", name)
		}
		data, err := info.Data()
		if err != nil {
			return nil, err
		}
		m.bindings = append(m.bindings, binding.Binding{
			Name: name, Kind: binding.KindPacked, DType: info.DType,
			Packed: data, Rows: info.Rows(), Cols: info.Columns(),
		})
	}
	return m, nil
}

// EmbeddingRowBytes returns the packed row byte width of token_embd.weight.
func (m *Model) EmbeddingRowBytes() uint64 { return m.embeddingRowB }

// OutputTied reports whether the LM head shares the token embedding matrix.
func (m *Model) OutputTied() bool { return m.outputIsTied }

// Bindings returns a copy of the model's logical GPU weight binding list.
// Only tensors in this list are uploaded by the GPU runtime; unreferenced GGUF
// tensors are excluded. The slices reference the source GGUF mapping.
func (m *Model) Bindings() []binding.Binding {
	return slices.Clone(m.bindings)
}

func loadMatrix(r *gguf.Reader, name string, rows, cols int) (tensor.Matrix, error) {
	info, ok := r.Tensor(name)
	if !ok {
		return tensor.Matrix{}, fmt.Errorf("missing required tensor %q", name)
	}
	if len(info.Dimensions) != 2 {
		return tensor.Matrix{}, fmt.Errorf("tensor %q has rank %d, want 2", name, len(info.Dimensions))
	}
	if info.Dimensions[0] != uint64(cols) || info.Dimensions[1] != uint64(rows) {
		return tensor.Matrix{}, fmt.Errorf("tensor %q has shape [%d,%d], want [%d,%d]",
			name, info.Dimensions[0], info.Dimensions[1], cols, rows)
	}
	if !quant.Supported(info.DType) {
		return tensor.Matrix{}, fmt.Errorf("tensor %q uses unsupported dtype %s", name, info.DType)
	}
	matrix, err := info.Matrix()
	if err != nil {
		return tensor.Matrix{}, err
	}
	if err := matrix.Validate(); err != nil {
		return tensor.Matrix{}, fmt.Errorf("tensor %q: %w", name, err)
	}
	return matrix, nil
}

// loadExperts validates a rank-3 expert tensor and exposes it as a packed
// matrix with one expert's rows per contiguous expert slice.
func loadExperts(r *gguf.Reader, name string, rows, cols, experts int) (tensor.Matrix, error) {
	info, ok := r.Tensor(name)
	if !ok {
		return tensor.Matrix{}, fmt.Errorf("missing required tensor %q", name)
	}
	if len(info.Dimensions) != 3 ||
		info.Dimensions[0] != uint64(cols) ||
		info.Dimensions[1] != uint64(rows) ||
		info.Dimensions[2] != uint64(experts) {
		return tensor.Matrix{}, fmt.Errorf("tensor %q has shape %s, want [%d,%d,%d]",
			name, info.ShapeString(), cols, rows, experts)
	}
	if !quant.Supported(info.DType) {
		return tensor.Matrix{}, fmt.Errorf("tensor %q uses unsupported dtype %s", name, info.DType)
	}
	block, err := info.DType.BlockLayout()
	if err != nil {
		return tensor.Matrix{}, fmt.Errorf("tensor %q dtype %s: %w", name, info.DType, err)
	}
	if block.Elements > 1 && cols%int(block.Elements) != 0 {
		return tensor.Matrix{}, fmt.Errorf("tensor %q column count %d does not match dtype %s",
			name, cols, info.DType)
	}
	matrix, err := info.Matrix()
	if err != nil {
		return tensor.Matrix{}, err
	}
	if err := matrix.Validate(); err != nil {
		return tensor.Matrix{}, fmt.Errorf("tensor %q: %w", name, err)
	}
	return matrix, nil
}

func loadVector(r *gguf.Reader, name string, length int) ([]float32, error) {
	info, ok := r.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("missing required tensor %q", name)
	}
	if len(info.Dimensions) != 1 || info.Dimensions[0] != uint64(length) {
		return nil, fmt.Errorf("tensor %q has shape %s, want [%d]", name, info.ShapeString(), length)
	}
	data, err := info.Data()
	if err != nil {
		return nil, err
	}
	if info.DType != tensor.F32 {
		return nil, fmt.Errorf("tensor %q uses dtype %s, want F32", name, info.DType)
	}
	out := make([]float32, length)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out, nil
}

func loadF32(r *gguf.Reader, name string, count int) ([]float32, error) {
	info, ok := r.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("missing required tensor %q", name)
	}
	if info.DType != tensor.F32 {
		return nil, fmt.Errorf("tensor %q uses dtype %s, want F32", name, info.DType)
	}
	data, err := info.Data()
	if err != nil {
		return nil, err
	}
	if len(data) != count*4 {
		return nil, fmt.Errorf("tensor %q has %d bytes, want %d", name, len(data), count*4)
	}
	out := make([]float32, count)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out, nil
}
