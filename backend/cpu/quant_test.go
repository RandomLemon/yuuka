package cpu

import (
	"encoding/binary"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tensor/quant"
)

func putHalf(dst []byte, off int, v float32) {
	binary.LittleEndian.PutUint16(dst[off:], tensor.Float32ToFloat16(v))
}

func TestDequantizeQ4_0(t *testing.T) {
	src := make([]byte, 18)
	putHalf(src, 0, 0.5)
	for i := range 16 {
		src[2+i] = byte((i & 0x0f) | ((15 - i) << 4))
	}
	dst := make([]float32, 32)
	if err := quant.DequantizeRow(dst, tensor.Q4_0, src); err != nil {
		t.Fatal(err)
	}
	for i := range 16 {
		if want := 0.5 * float32(i-8); dst[i] != want {
			t.Fatalf("low index %d: got %v want %v", i, dst[i], want)
		}
		if want := 0.5 * float32(15-i-8); dst[i+16] != want {
			t.Fatalf("high index %d: got %v want %v", i, dst[i+16], want)
		}
	}
}

func TestDequantizeQ5_0(t *testing.T) {
	src := make([]byte, 22)
	putHalf(src, 0, 1)
	// Set the high bit for value 0 and value 1 and leave the rest clear.
	src[2] = 0x03
	for i := range 16 {
		src[6+i] = byte(i & 0x0f)
	}
	dst := make([]float32, 32)
	if err := quant.DequantizeRow(dst, tensor.Q5_0, src); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 0 {
		t.Fatalf("index 0: got %v want 0", dst[0])
	}
	if dst[1] != 1 {
		t.Fatalf("index 1: got %v want 1", dst[1])
	}
	if dst[2] != -14 {
		t.Fatalf("index 2: got %v want -14", dst[2])
	}
	if dst[16] != -16 {
		t.Fatalf("index 16: got %v want -16", dst[16])
	}
}

func TestDequantizeQ8_0(t *testing.T) {
	src := make([]byte, 34)
	putHalf(src, 0, 0.5)
	for i := range 32 {
		src[2+i] = byte(int8(i - 16))
	}
	dst := make([]float32, 32)
	if err := quant.DequantizeRow(dst, tensor.Q8_0, src); err != nil {
		t.Fatal(err)
	}
	for i := range 32 {
		want := 0.5 * float32(i-16)
		if dst[i] != want {
			t.Fatalf("index %d: got %v want %v", i, dst[i], want)
		}
	}
}

func TestDequantizeQ4K(t *testing.T) {
	src := make([]byte, 144)
	putHalf(src, 0, 1)
	putHalf(src, 2, 0)
	// All eight sub-block scales are 1 and all mins are 0.
	for i := range 4 {
		src[4+i] = 1
	}
	for i := 12; i < 16; i++ {
		src[i] = 1
	}
	for i := 16; i < 144; i++ {
		src[i] = 0x01
	}
	dst := make([]float32, 256)
	if err := quant.DequantizeRow(dst, tensor.Q4_K, src); err != nil {
		t.Fatal(err)
	}
	for i := range 256 {
		want := float32(0)
		if i%64 < 32 {
			want = 1
		}
		if dst[i] != want {
			t.Fatalf("index %d: got %v want %v", i, dst[i], want)
		}
	}
}

func TestDequantizeQ5K(t *testing.T) {
	src := make([]byte, 176)
	putHalf(src, 0, 1)
	putHalf(src, 2, 0)
	for i := range 4 {
		src[4+i] = 1
	}
	for i := 12; i < 16; i++ {
		src[i] = 1
	}
	// High-bit lane 0 enables +16 for the first value of every group.
	src[16] = 0x55
	dst := make([]float32, 256)
	if err := quant.DequantizeRow(dst, tensor.Q5_K, src); err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 64, 128, 192} {
		if dst[i] != 16 {
			t.Fatalf("index %d: got %v want 16", i, dst[i])
		}
	}
	if dst[1] != 0 {
		t.Fatalf("index 1: got %v want 0", dst[1])
	}
}

func TestDequantizeQ6K(t *testing.T) {
	src := make([]byte, 210)
	src[0] = 0x0f
	src[128] = 0x02
	src[192] = 1
	putHalf(src, 208, 1)
	dst := make([]float32, 256)
	if err := quant.DequantizeRow(dst, tensor.Q6_K, src); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 15 {
		t.Fatalf("index 0: got %v want 15", dst[0])
	}
	if dst[1] != -32 {
		t.Fatalf("index 1: got %v want -32", dst[1])
	}
}

// iqReferenceBlocks reads the shared native fixture header so the Go and native
// IQ tests decode the same reference bytes.
func iqReferenceBlocks(t *testing.T) map[string]string {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "..", "tests", "hip", "iq_fixture.h"))
	if err != nil {
		t.Fatalf("read shared IQ fixtures: %v", err)
	}
	entry := regexp.MustCompile(`\{"(IQ[^"]+)",([^}]*)\}`)
	quoted := regexp.MustCompile(`"([0-9a-f]+)"`)
	blocks := make(map[string]string)
	for _, match := range entry.FindAllSubmatch(src, -1) {
		var raw string
		for _, chunk := range quoted.FindAllSubmatch(match[2], -1) {
			raw += string(chunk[1])
		}
		blocks[string(match[1])] = raw
	}
	for _, name := range []string{"IQ2_XXS", "IQ3_S", "IQ2_S", "IQ2_XS", "IQ1_M"} {
		if blocks[name] == "" {
			t.Fatalf("shared IQ fixtures lack %s", name)
		}
	}
	return blocks
}

func TestDequantizeIQReference(t *testing.T) {
	// Reference values were produced by ggml's dequantize_row_iq2_xxs,
	// dequantize_row_iq3_s, and dequantize_row_iq2_s on the first block of
	// each type from Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf. The packed bytes live in
	// tests/hip/iq_fixture.h for the native tests as well.
	blocks := iqReferenceBlocks(t)
	cases := []struct {
		name  string
		dtype tensor.DType
		first []float32
		sum   float32
	}{
		{
			name:  "IQ2_XXS",
			dtype: tensor.IQ2XXS,
			first: []float32{0.005362272262573242, 0.005362272262573242, 0.028822213411331177, 0.005362272262573242, -0.005362272262573242, 0.005362272262573242, -0.005362272262573242, 0.005362272262573242},
			sum:   -0.09559527039527893,
		},
		{
			name:  "IQ3_S",
			dtype: tensor.IQ3S,
			first: []float32{-0.0057495832443237305, 0.013415694236755371, 0.0019165277481079102, 0.013415694236755371, 0.0019165277481079102, -0.028747916221618652, 0.0019165277481079102, 0.00958263874053955},
			sum:   -0.0661618709564209,
		},
		{
			name:  "IQ2_S",
			dtype: tensor.IQ2S,
			first: []float32{0.016642197966575623, 0.0030962228775024414, 0.0030962228775024414, -0.0030962228775024414, 0.0030962228775024414, 0.016642197966575623, -0.0030962228775024414, 0.0030962228775024414},
			sum:   -0.14647985994815826,
		},
		{
			name:  "IQ2_XS",
			dtype: tensor.IQ2XS,
			first: []float32{-0.023497641086578369, -0.0075192451477050781, -0.0075192451477050781, 0.0075192451477050781, -0.0075192451477050781, -0.0075192451477050781, -0.023497641086578369, 0.0075192451477050781},
			sum:   -0.2341811,
		},
		{
			name:  "IQ1_M",
			dtype: tensor.IQ1M,
			first: []float32{-0.0059213638305664062, 0.041449546813964844, -0.0059213638305664062, -0.0059213638305664062, 0.041449546813964844, -0.0059213638305664062, -0.053292274475097656, 0.041449546813964844},
			sum:   0.23008728,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := hex.DecodeString(blocks[tc.name])
			if err != nil {
				t.Fatal(err)
			}
			dst := make([]float32, 256)
			if err := quant.DequantizeRow(dst, tc.dtype, raw); err != nil {
				t.Fatal(err)
			}
			for i, want := range tc.first {
				if diff := math.Abs(float64(dst[i] - want)); diff > 1e-6 {
					t.Fatalf("index %d: got %v want %v", i, dst[i], want)
				}
			}
			var sum float32
			for _, value := range dst {
				sum += value
			}
			if diff := math.Abs(float64(sum - tc.sum)); diff > 1e-5 {
				t.Fatalf("sum: got %v want %v", sum, tc.sum)
			}
		})
	}
}

func TestMatMulMatchesDequantizedDot(t *testing.T) {
	const rows, cols = 3, 256
	cases := []tensor.DType{tensor.F32, tensor.F16, tensor.Q4_0, tensor.Q5_0, tensor.Q8_0, tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.IQ2XXS, tensor.IQ2XS, tensor.IQ2S, tensor.IQ3S, tensor.IQ1M}
	for _, dtype := range cases {
		t.Run(dtype.String(), func(t *testing.T) {
			block, err := dtype.BlockLayout()
			if err != nil {
				t.Fatal(err)
			}
			rowBytes := int64(cols) / block.Elements * block.Bytes
			data := make([]byte, int64(rows)*rowBytes)
			for r := range rows {
				row := data[int64(r)*rowBytes:]
				for i := range row {
					row[i] = byte((r*37 + i*11) % 255)
				}
				switch dtype {
				case tensor.F32:
					for i := range cols {
						binary.LittleEndian.PutUint32(row[i*4:], math.Float32bits(float32(i%7)-3))
					}
				case tensor.F16:
					for i := range cols {
						putHalf(row, i*2, float32(i%5)-2)
					}
				case tensor.Q4_0:
					for i := range cols / 32 {
						putHalf(row, i*18, 0.03125)
					}
				case tensor.Q5_0:
					for i := range cols / 32 {
						putHalf(row, i*22, 0.03125)
					}
				case tensor.Q8_0:
					for i := range cols / 32 {
						putHalf(row, i*34, 0.03125)
					}
				case tensor.Q4_K:
					for i := 0; i < len(row); i += 144 {
						putHalf(row, i, 0.25)
						putHalf(row, i+2, 0.125)
					}
				case tensor.Q5_K:
					for i := 0; i < len(row); i += 176 {
						putHalf(row, i, 0.25)
						putHalf(row, i+2, 0.125)
					}
				case tensor.Q6_K:
					for i := 0; i < len(row); i += 210 {
						putHalf(row, i+208, 0.25)
					}
				case tensor.IQ2XXS, tensor.IQ2S, tensor.IQ3S, tensor.IQ2XS, tensor.IQ1M:
					blockBytes, err := dtype.BlockLayout()
					if err != nil {
						t.Fatal(err)
					}
					for i := 0; i < len(row); i += int(blockBytes.Bytes) {
						putHalf(row, i, 0.25)
					}
				}
			}
			m := tensor.Matrix{Data: data, Rows: rows, Cols: cols, DType: dtype}
			x := make([]float32, cols)
			for i := range x {
				x[i] = float32(i%9) - 4
			}
			want := make([]float32, rows)
			for r := range rows {
				decoded := make([]float32, cols)
				row := data[int64(r)*rowBytes : int64(r+1)*rowBytes]
				if err := quant.DequantizeRow(decoded, dtype, row); err != nil {
					t.Fatal(err)
				}
				var sum float32
				for i := range cols {
					sum += decoded[i] * x[i]
				}
				want[r] = sum
			}
			got := make([]float32, rows)
			if err := MatVec(m, got, x); err != nil {
				t.Fatal(err)
			}
			for r := range rows {
				if math.Abs(float64(got[r]-want[r])) > 1e-5 {
					t.Fatalf("row %d: got %v want %v", r, got[r], want[r])
				}
			}
		})
	}
}

func TestQuantizeQ8_0Row(t *testing.T) {
	row := make([]float32, 64)
	for i := range row {
		row[i] = float32(int(i%17)-8) / 4
	}
	for i := 32; i < 64; i++ {
		row[i] = float32(int(i%5)-2) / 4
	}
	row[0] = 2
	row[33] = -1
	dst := make([]byte, len(row)/32*34)
	if err := quant.QuantizeQ8_0Row(dst, row); err != nil {
		t.Fatal(err)
	}
	// The first block stores the FP16 scale 2/127 and the clipped digits of
	// 2, -2, ...; the second stores -1/127 with its own scale.
	if scale := binary.LittleEndian.Uint16(dst[:2]); scale != tensor.Float32ToFloat16(2.0/127.0) {
		t.Fatalf("block 0 scale = %#04x, want %#04x", scale, tensor.Float32ToFloat16(2.0/127.0))
	}
	if got := int8(dst[2]); got != 127 {
		t.Fatalf("block 0 digit 0 = %d, want 127", got)
	}
	if scale := binary.LittleEndian.Uint16(dst[34:36]); scale != tensor.Float32ToFloat16(1.0/127.0) {
		t.Fatalf("block 1 scale = %#04x, want %#04x", scale, tensor.Float32ToFloat16(1.0/127.0))
	}
	decoded := make([]float32, len(row))
	if err := quant.DequantizeRow(decoded, tensor.Q8_0, dst); err != nil {
		t.Fatal(err)
	}
	for i := range row {
		if diff := math.Abs(float64(decoded[i] - row[i])); diff > 2.0/127.0+1e-6 {
			t.Fatalf("element %d: quantized %.6g, want %.6g", i, decoded[i], row[i])
		}
	}
	if err := quant.QuantizeQ8_0Row(make([]byte, 33), row[:32]); err == nil {
		t.Fatal("accepted a short destination")
	}
	if err := quant.QuantizeQ8_0Row(make([]byte, 34), row[:31]); err == nil {
		t.Fatal("accepted a non-32-aligned width")
	}
	row[0] = float32(math.NaN())
	if err := quant.QuantizeQ8_0Row(dst, row); err == nil {
		t.Fatal("accepted a NaN input")
	}
}

func TestPackedCPUDecodersAndMatMul(t *testing.T) {
	for _, dtype := range []tensor.DType{tensor.BF16, tensor.Q2_0, tensor.IQ4NL, tensor.IQ4XS, tensor.IQ3XXS, tensor.IQ2XXS, tensor.IQ2XS, tensor.IQ2S, tensor.IQ3S, tensor.IQ1M} {
		t.Run(dtype.String(), func(t *testing.T) {
			layout, err := dtype.BlockLayout()
			if err != nil {
				t.Fatal(err)
			}
			width, size := int(layout.Elements), int(layout.Bytes)
			const rows, batch = 2, 3
			for _, blocks := range []int{1, 3} {
				cols := blocks * width
				m := tensor.Matrix{Data: make([]byte, rows*blocks*size), Rows: rows, Cols: int64(cols), DType: dtype}
				x := make([]float32, batch*cols)
				for i := range x {
					x[i] = float32((i*3)%11-5) / 8
				}
				want := make([]float32, batch*rows)
				for row := range rows {
					packed := m.Data[row*blocks*size : (row+1)*blocks*size]
					for i := range packed {
						packed[i] = byte(i*37 + row*17)
					}
					singles := make([]float32, cols)
					for i := range blocks {
						if dtype == tensor.BF16 {
							binary.LittleEndian.PutUint16(packed[i*size:], uint16(0x3f80+row*32+i*16))
						} else {
							putHalf(packed, i*size, float32(1+row+i)/32)
						}
						if err := quant.DequantizeRow(singles[i*width:(i+1)*width], dtype, packed[i*size:(i+1)*size]); err != nil {
							t.Fatal(err)
						}
					}
					decoded := make([]float32, cols)
					if err := quant.DequantizeRow(decoded, dtype, packed); err != nil {
						t.Fatal(err)
					}
					for i, v := range decoded {
						if v != singles[i] {
							t.Fatalf("row %d element %d: whole row %v, one block %v", row, i, v, singles[i])
						}
						for b := range batch {
							want[b*rows+row] += v * x[b*cols+i]
						}
					}
				}
				got := make([]float32, batch*rows)
				if err := MatMul(m, got, x, batch); err != nil {
					t.Fatal(err)
				}
				for i := range got {
					if got[i] != want[i] {
						t.Fatalf("%d blocks, output %d: got %v, want %v", blocks, i, got[i], want[i])
					}
				}
				if err := MatVec(m, got[:rows], x[cols:2*cols]); err != nil {
					t.Fatal(err)
				}
				for row := range rows {
					if got[row] != want[rows+row] {
						t.Fatalf("MatVec row %d: got %v, want %v", row, got[row], want[rows+row])
					}
				}
			}

			if err := quant.DequantizeRow(make([]float32, width), dtype, make([]byte, size-1)); err == nil {
				t.Error("accepted truncated packed row")
			}
			if err := quant.DequantizeRow(make([]float32, width-1), dtype, make([]byte, size)); err == nil {
				t.Error("accepted destination with the wrong width")
			}
			if width > 1 {
				m := tensor.Matrix{Data: make([]byte, size), Rows: 1, Cols: int64(width - 1), DType: dtype}
				if err := MatVec(m, make([]float32, 1), make([]float32, width-1)); err == nil {
					t.Error("accepted unaligned packed matrix width")
				}
			}
		})
	}
}
