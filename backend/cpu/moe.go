package cpu

import (
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/tensor"
)

// MoEWeights holds the router, routed experts, and sigmoid-gated shared expert.
// Field order is not a contract; callers map fields by name.
type MoEWeights struct {
	Router                              tensor.Matrix
	SharedGate                          []float32
	SharedGateMat, SharedUp, SharedDown tensor.Matrix
	GateExps, UpExps, DownExps          tensor.Matrix
}

// MoEConfig describes the routed and shared expert layout.
type MoEConfig struct {
	HiddenSize, ExpertCount, ExpertUsedCount, ExpertFFNSize, SharedFFNSize int
}

// MoEScratch holds reusable working vectors for one routed token.
type MoEScratch struct {
	router, gate, up, out, weights []float32
	ids                            []int32
}

// NewMoEScratch allocates working vectors sized for the model.
func NewMoEScratch(cfg MoEConfig) MoEScratch {
	width := max(cfg.ExpertFFNSize, cfg.SharedFFNSize)
	return MoEScratch{
		router: make([]float32, cfg.ExpertCount), gate: make([]float32, width),
		up: make([]float32, width), out: make([]float32, cfg.HiddenSize),
		weights: make([]float32, cfg.ExpertUsedCount), ids: make([]int32, cfg.ExpertUsedCount),
	}
}

// MoEStep writes a routed and shared expert result from a prepared input.
// Buffers must match cfg and the caller applies any residual update.
func MoEStep(dst, normIn []float32, w MoEWeights, sc *MoEScratch, cfg MoEConfig) error {
	if err := MatVec(w.Router, sc.router, normIn); err != nil {
		return fmt.Errorf("ffn_gate_inp: %w", err)
	}
	SelectExperts(sc.router, sc.ids, sc.weights)
	clear(dst)
	for slot, id := range sc.ids {
		if id < 0 || int(id) >= cfg.ExpertCount {
			return fmt.Errorf("router selected expert %d outside 0..%d", id, cfg.ExpertCount)
		}
		gate, err := ExpertSlice(w.GateExps, int(id), cfg.ExpertFFNSize)
		if err != nil {
			return err
		}
		up, err := ExpertSlice(w.UpExps, int(id), cfg.ExpertFFNSize)
		if err != nil {
			return err
		}
		down, err := ExpertSlice(w.DownExps, int(id), cfg.HiddenSize)
		if err != nil {
			return err
		}
		if err := MatVec(gate, sc.gate[:cfg.ExpertFFNSize], normIn); err != nil {
			return fmt.Errorf("expert %d ffn_gate: %w", id, err)
		}
		if err := MatVec(up, sc.up[:cfg.ExpertFFNSize], normIn); err != nil {
			return fmt.Errorf("expert %d ffn_up: %w", id, err)
		}
		gateOut := sc.gate[:cfg.ExpertFFNSize]
		upOut := sc.up[:cfg.ExpertFFNSize]
		for i := range gateOut {
			gateOut[i] = SiLU(gateOut[i]) * upOut[i]
		}
		if err := MatVec(down, sc.out, gateOut); err != nil {
			return fmt.Errorf("expert %d ffn_down: %w", id, err)
		}
		weight := sc.weights[slot]
		for i := range dst {
			dst[i] += weight * sc.out[i]
		}
	}

	if err := MatVec(w.SharedGateMat, sc.gate[:cfg.SharedFFNSize], normIn); err != nil {
		return fmt.Errorf("shared expert ffn_gate: %w", err)
	}
	if err := MatVec(w.SharedUp, sc.up[:cfg.SharedFFNSize], normIn); err != nil {
		return fmt.Errorf("shared expert ffn_up: %w", err)
	}
	sharedGateOut := sc.gate[:cfg.SharedFFNSize]
	sharedUpOut := sc.up[:cfg.SharedFFNSize]
	for i := range sharedGateOut {
		sharedGateOut[i] = SiLU(sharedGateOut[i]) * sharedUpOut[i]
	}
	if err := MatVec(w.SharedDown, sc.out, sharedGateOut); err != nil {
		return fmt.Errorf("shared expert ffn_down: %w", err)
	}
	sharedGate := Sigmoid(Dot(w.SharedGate, normIn))
	for i := range dst {
		dst[i] += sharedGate * sc.out[i]
	}
	return nil
}

// SelectExperts chooses the top-k router logits and normalizes their softmax
// weights. ids and weights must have length k and k must not exceed len(logits).
func SelectExperts(logits []float32, ids []int32, weights []float32) {
	k := len(ids)
	for slot := range k {
		best := -1
		for expert := range logits {
			used := false
			for prior := range slot {
				if ids[prior] == int32(expert) {
					used = true
					break
				}
			}
			if used {
				continue
			}
			if best < 0 || logits[expert] > logits[best] {
				best = expert
			}
		}
		if best < 0 {
			ids[slot] = 0
			weights[slot] = 0
			continue
		}
		ids[slot] = int32(best)
	}
	if k == 0 {
		return
	}
	maxLogit := logits[ids[0]]
	for _, id := range ids[1:] {
		if logits[id] > maxLogit {
			maxLogit = logits[id]
		}
	}
	var total float32
	for slot, id := range ids {
		weight := float32(math.Exp(float64(logits[id] - maxLogit)))
		weights[slot] = weight
		total += weight
	}
	if total > 0 {
		for slot := range weights {
			weights[slot] /= total
		}
	}
}

// ExpertSlice exposes one expert's rows of a packed rank-3 expert matrix.
func ExpertSlice(matrix tensor.Matrix, expert, rows int) (tensor.Matrix, error) {
	rowBytes, err := matrix.DType.RowBytes(matrix.Cols)
	if err != nil {
		return tensor.Matrix{}, err
	}
	if expert < 0 || rows <= 0 || int64(rows) > int64(len(matrix.Data))/int64(rowBytes) {
		return tensor.Matrix{}, fmt.Errorf("expert %d rows are outside the packed matrix", expert)
	}
	size := int64(rows) * int64(rowBytes)
	if int64(expert) >= int64(len(matrix.Data))/size {
		return tensor.Matrix{}, fmt.Errorf("expert %d rows are outside the packed matrix", expert)
	}
	start := int64(expert) * size
	end := start + size
	return tensor.Matrix{
		Data:  matrix.Data[start:end],
		Rows:  int64(rows),
		Cols:  matrix.Cols,
		DType: matrix.DType,
	}, nil
}
