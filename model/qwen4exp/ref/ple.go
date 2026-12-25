package ref

import (
	"fmt"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"math"

	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tensor/quant"
)

type pleScratch struct {
	rows                        []uint64
	emb, value                  []float32
	key, query, gated, normGate []float32
}

func newPLEScratch(c *qwen4exp.Config) pleScratch {
	if len(c.PLE.Layers) == 0 {
		return pleScratch{}
	}
	return pleScratch{
		rows: make([]uint64, c.PLE.HeadCount),
		emb:  make([]float32, c.HiddenSize), value: make([]float32, c.HiddenSize),
		key: make([]float32, c.HCWidth()), query: make([]float32, c.HCWidth()),
		gated: make([]float32, c.HCWidth()), normGate: make([]float32, c.HCWidth()),
	}
}

func lookupRow(dst []float32, m tensor.Matrix, token uint64, stride uint64) error {
	start := token * stride
	return quant.DequantizeRow(dst, m.DType, m.Data[start:start+stride])
}

func applyPLE(m *qwen4exp.Model, w *qwen4exp.PLE, history *pleState, s *scratch, token int32) error {
	c := m.Config
	p := &s.ple
	dim := int(c.PLE.HeadDim)
	stride, err := m.PLETable.DType.RowBytes(m.PLETable.Cols)
	if err != nil {
		return err
	}
	c.PLE.HashRows(p.rows, token, history.prev)
	for i, row := range p.rows {
		if err := lookupRow(p.emb[i*dim:(i+1)*dim], m.PLETable, row, stride); err != nil {
			return fmt.Errorf("PLE table row %d: %w", row, err)
		}
	}
	if err := cpu.MatVec(w.Key, p.key, p.emb); err != nil {
		return err
	}
	if err := cpu.MatVec(w.Value, p.value, p.emb); err != nil {
		return err
	}

	width := int(c.HiddenSize)
	eps := float32(c.RMSNormEps)
	groupedNorm(p.key, p.key, w.NormKey, width, eps)
	groupedNorm(p.query, s.residual, w.NormQuery, width, eps)
	denom := float32(math.Sqrt(float64(width)))
	for off := 0; off < len(p.key); off += width {
		dot := cpu.Dot(p.key[off:off+width], p.query[off:off+width]) / denom
		gate := pleGate(dot)
		for i, value := range p.value {
			p.gated[off+i] = gate * value
		}
	}
	groupedNorm(p.normGate, p.gated, w.NormConv, width, eps)
	pleConvolve(s.residual, p.gated, p.normGate, w.Conv, history.conv,
		int(c.PLE.ConvKernel), int(c.PLE.NGramSize))
	copy(history.prev, history.prev[1:])
	history.prev[len(history.prev)-1] = token
	return nil
}

func pleGate(dot float32) float32 {
	if dot == 0 {
		return 0.5
	}
	mag := math.Sqrt(max(math.Abs(float64(dot)), 1e-6))
	return cpu.Sigmoid(float32(math.Copysign(mag, float64(dot))))
}

func pleConvolve(res, gated, normalized, weights, history []float32, kernel, dilation int) {
	width := len(res)
	for c, value := range normalized {
		taps := weights[c*kernel : (c+1)*kernel]
		var sum float32
		for t := 0; t < kernel-1; t++ {
			sum += taps[t] * history[t*dilation*width+c]
		}
		sum += taps[kernel-1] * value
		res[c] += gated[c] + cpu.SiLU(sum)
	}
	copy(history, history[width:])
	copy(history[len(history)-width:], normalized)
}
