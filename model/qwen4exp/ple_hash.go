package qwen4exp

// HashRows writes HeadCount PLE row indices using NGramSize-1 preceding
// tokens in oldest-to-newest order. Use -1 for positions before the sequence.
func (p *PLEConfig) HashRows(dst []uint64, token int32, prev []int32) {
	eos := int32(p.EOSTokenID)
	mixed := uint64(token) * p.LayerMultipliers[0]
	cut := false
	head := 0
	for offset := 1; offset <= len(prev); offset++ {
		id := prev[len(prev)-offset]
		if cut || id < 0 || id == eos {
			id, cut = eos, true
		}
		mixed ^= uint64(id) * p.LayerMultipliers[offset]
		for range p.HeadsPerNGram {
			dst[head] = mixed%p.HeadVocabSizes[head] + p.HeadOffsets[head]
			head++
		}
	}
}
