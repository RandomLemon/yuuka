package refcommon

import "github.com/yuuka-ai/yuuka/backend/cpu"

// GatedGQAHead evaluates one gated GQA attention head over positions. query
// has headDim values, gate has headDim values, out receives headDim values,
// scores is a scratch slice of at least len(positions), row is the KV decode
// row buffer, and base is the KV head offset inside row. readK and readV fill
// row for one position. The arithmetic order matches both reference
// implementations bit for bit.
func GatedGQAHead(query, gate, out, scores, row []float32, base int,
	positions []int, scale float32, readK, readV func(pos int, row []float32) error) error {
	dim := len(query)
	for i, pos := range positions {
		if err := readK(pos, row); err != nil {
			return err
		}
		scores[i] = cpu.Dot(query, row[base:base+dim]) * scale
	}
	cpu.SoftmaxInPlace(scores[:len(positions)])
	clear(out)
	for i, pos := range positions {
		if err := readV(pos, row); err != nil {
			return err
		}
		weight := scores[i]
		v := row[base : base+dim]
		for d := range out {
			out[d] += weight * v[d]
		}
	}
	for d := range out {
		out[d] *= cpu.Sigmoid(gate[d])
	}
	return nil
}
