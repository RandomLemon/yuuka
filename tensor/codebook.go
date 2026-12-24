package tensor

// Read-only views of the GGML I-quant codebook tables for backends that decode
// packed rows. Callers must not mutate the returned slices.

func IQ4NLValues() []int8  { return kvalues_iq4nl[:] }
func IQ2XSSigns() []uint8  { return ksigns_iq2xs[:] }
func IQ2XXSGrid() []uint64 { return iq2xxs_grid[:] }
func IQ2XSGrid() []uint64  { return iq2xs_grid[:] }
func IQ2SGrid() []uint64   { return iq2s_grid[:] }
func IQ3XXSGrid() []uint32 { return iq3xxs_grid[:] }
func IQ3SGrid() []uint32   { return iq3s_grid[:] }
func IQ1SGrid() []uint64   { return iq1s_grid[:] }
