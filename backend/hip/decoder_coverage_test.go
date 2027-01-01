//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// packedValueCoverage mirrors packed_value_supported in kernels/hip/quant.cuh:
// the dtypes the runtime-dtype value decoder covers. The embedding and PLE
// dequant kernels decode through that function, so a validator that accepts a
// dtype outside this set would validate a plan whose kernel then traps (or,
// before the decoder refused to substitute, decoded zeros).
var packedValueCoverage = map[tensor.DType]bool{
	tensor.F32:   true,
	tensor.F16:   true,
	tensor.BF16:  true,
	tensor.IQ4NL: true,
	tensor.IQ4XS: true,
	tensor.Q4_0:  true,
	tensor.Q5_0:  true,
	tensor.Q8_0:  true,
	tensor.Q4_K:  true,
	tensor.Q5_K:  true,
	tensor.Q6_K:  true,
}

// TestValidatorsAcceptOnlyDecodableDTypes pins the host side of the decoder
// contract: for every op whose kernel decodes through packed_value, a dtype the
// native validator accepts must be one the decoder covers. A validator that
// widens its accepted set past the decoder would let a plan validate and then
// fail inside the kernel.
func TestValidatorsAcceptOnlyDecodableDTypes(t *testing.T) {
	dev := openTestDevice(t)
	bufs := make([]*Buffer, 3)
	for i := range bufs {
		buf, err := dev.Alloc(8 << 20)
		if err != nil {
			t.Fatal(err)
		}
		bufs[i] = buf
		t.Cleanup(func() { _ = buf.Close() })
	}

	const cols = 256
	for _, traits := range route.AllQuantTraits() {
		dtype := traits.DType
		rowBytes, rowErr := dtype.RowBytes(cols)
		if rowErr != nil {
			continue
		}
		t.Run(dtype.String(), func(t *testing.T) {
			accepts := func(build func(*Plan) error) bool {
				t.Helper()
				p, err := dev.NewPlan()
				if err != nil {
					t.Fatal(err)
				}
				defer p.Close()
				return build(p) == nil
			}

			embedding := accepts(func(p *Plan) error {
				return p.AddEmbedding(bufs[0], bufs[1], cols, int64(rowBytes), dtype)
			})
			batch := accepts(func(p *Plan) error {
				return p.AddEmbeddingBatchAt(bufs[0], bufs[1], bufs[2], 0, 4, cols, int64(rowBytes), 8, dtype)
			})
			ple := accepts(func(p *Plan) error {
				return p.AddOp(PLEDequantSpec{
					Cols: uint64(cols), Rows: 4, Dtype: dtype,
					Slots: [2]BufferSlot{{Buf: bufs[0]}, {Buf: bufs[1]}},
				})
			})

			if (embedding || batch || ple) && !packedValueCoverage[dtype] {
				t.Fatalf("a validator accepted %s (embedding=%t batch=%t ple=%t) but the value decoder does not cover it",
					dtype, embedding, batch, ple)
			}
		})
	}
}
