package ref

import (
	"fmt"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
)

func groupedNorm(dst, src, weight []float32, width int, eps float32) {
	for off := 0; off < len(src); off += width {
		end := off + width
		cpu.RMSNorm(dst[off:end], src[off:end], weight[off:end], eps)
	}
}

func hcMix(s *scratch, c *qwen4exp.Config, hc qwen4exp.HyperConnection, write bool) error {
	n := int(c.HiddenSize)
	inv := 1 / float32(c.HCCount)
	groupedNorm(s.normalized, s.residual, hc.Norm, n, float32(c.RMSNormEps))
	if write {
		if err := cpu.MatVec(hc.Inject, s.inject, s.normalized); err != nil {
			return fmt.Errorf("HC injection: %w", err)
		}
	}
	if err := cpu.MatVec(hc.Down, s.lowRank, s.normalized); err != nil {
		return fmt.Errorf("HC down: %w", err)
	}
	for i := range s.lowRank {
		s.lowRank[i] = cpu.SiLU(s.lowRank[i] * inv)
	}
	if err := cpu.MatVec(hc.Up, s.gate, s.lowRank); err != nil {
		return fmt.Errorf("HC up: %w", err)
	}
	clear(s.in)
	for off := 0; off < len(s.normalized); off += n {
		for i := range s.in {
			s.in[i] += s.normalized[off+i] * cpu.Sigmoid(s.gate[off+i])
		}
	}
	for i := range s.in {
		s.in[i] *= inv
	}
	return nil
}

func hcCombine(s *scratch) {
	width := len(s.out)
	inv := 1 / float32(len(s.inject))
	for stream, logit := range s.inject {
		gate := 2 * cpu.Sigmoid(logit*inv)
		for i, out := range s.out {
			s.residual[stream*width+i] += gate * out
		}
	}
}
