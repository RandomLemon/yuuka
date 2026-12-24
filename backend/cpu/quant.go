package cpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/yuuka-ai/yuuka/tensor"
)

const kQuantBlock = 256

// DequantizeRow expands one packed row into dst. dst must hold dstLen elements,
// which must equal the dtype's elements for len(src).
func DequantizeRow(dst []float32, dtype tensor.DType, src []byte) error {
	block, err := dtype.BlockLayout()
	if err != nil {
		return err
	}
	if block.Elements == 0 || len(src)%int(block.Bytes) != 0 {
		return fmt.Errorf("packed row length %d is not a multiple of %s block size %d",
			len(src), dtype, block.Bytes)
	}
	want := len(src) / int(block.Bytes) * int(block.Elements)
	if len(dst) != want {
		return fmt.Errorf("destination length %d, want %d", len(dst), want)
	}
	switch dtype {
	case tensor.F32:
		if len(src)%4 != 0 {
			return fmt.Errorf("F32 row length %d is not divisible by 4", len(src))
		}
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
		}
	case tensor.F16:
		for i := range dst {
			dst[i] = tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[i*2:]))
		}
	case tensor.BF16:
		for i := range dst {
			dst[i] = tensor.BFloat16ToFloat32(binary.LittleEndian.Uint16(src[i*2:]))
		}
	case tensor.Q2_0:
		dequantizeQ2_0(dst, src)
	case tensor.IQ4NL:
		dequantizeIQ4NL(dst, src)
	case tensor.IQ4XS:
		dequantizeIQ4XS(dst, src)
	case tensor.IQ3XXS:
		dequantizeIQ3XXS(dst, src)
	case tensor.Q8_0:
		dequantizeQ8_0(dst, src)
	case tensor.Q4_0:
		dequantizeQ4_0(dst, src)
	case tensor.Q5_0:
		dequantizeQ5_0(dst, src)
	case tensor.Q4_K:
		dequantizeQ4K(dst, src)
	case tensor.Q5_K:
		dequantizeQ5K(dst, src)
	case tensor.Q6_K:
		dequantizeQ6K(dst, src)
	case tensor.IQ2XXS:
		for off, si := 0, 0; off < len(dst); off, si = off+256, si+66 {
			dequantizeIQ2XXSBlock(dst[off:off+256], src[si:si+66])
		}
	case tensor.IQ2S:
		for off, si := 0, 0; off < len(dst); off, si = off+256, si+82 {
			dequantizeIQ2SBlock(dst[off:off+256], src[si:si+82])
		}
	case tensor.IQ2XS:
		for off, si := 0, 0; off < len(dst); off, si = off+256, si+74 {
			dequantizeIQ2XSBlock(dst[off:off+256], src[si:si+74])
		}
	case tensor.IQ3S:
		for off, si := 0, 0; off < len(dst); off, si = off+256, si+110 {
			dequantizeIQ3SBlock(dst[off:off+256], src[si:si+110])
		}
	case tensor.IQ1M:
		for off, si := 0, 0; off < len(dst); off, si = off+256, si+56 {
			dequantizeIQ1MBlock(dst[off:off+256], src[si:si+56])
		}
	default:
		return fmt.Errorf("%w: %s", tensor.ErrUnsupportedDType, dtype)
	}
	return nil
}

// QuantizeQ8_0Row encodes one FP32 row into GGML Q8_0 blocks. src width must
// be a positive multiple of 32 and dst must hold width/32 blocks of 34 bytes.
// Each block stores the FP16 scale amax/127 and the rounded, clamped int8
// digits, matching the layout DequantizeRow and the Q8_0 kernels decode.
func QuantizeQ8_0Row(dst []byte, src []float32) error {
	if len(src) == 0 || len(src)%32 != 0 {
		return fmt.Errorf("Q8_0 row width %d is not a positive multiple of 32", len(src))
	}
	want := len(src) / 32 * 34
	if len(dst) != want {
		return fmt.Errorf("Q8_0 destination length %d, want %d", len(dst), want)
	}
	for base := 0; base < len(src); base += 32 {
		block := src[base : base+32]
		var amax float32
		for _, value := range block {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return fmt.Errorf("Q8_0 row contains a non-finite value")
			}
			if a := float32(math.Abs(float64(value))); a > amax {
				amax = a
			}
		}
		scale := tensor.Float32ToFloat16(amax / 127)
		if scale&0x7c00 == 0x7c00 {
			return fmt.Errorf("Q8_0 block scale overflows binary16")
		}
		out := dst[base/32*34:]
		binary.LittleEndian.PutUint16(out, scale)
		inv := float32(0)
		if amax > 0 {
			inv = 127 / amax
		}
		for i, value := range block {
			q := int(math.Round(float64(value * inv)))
			if q < -127 {
				q = -127
			} else if q > 127 {
				q = 127
			}
			out[2+i] = byte(int8(q))
		}
	}
	return nil
}

func dequantizeQ2_0(dst []float32, src []byte) {
	for off, si := 0, 0; si < len(src); off, si = off+64, si+18 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		for j := range 64 {
			q := (src[si+2+j/4] >> (2 * (j % 4))) & 3
			dst[off+j] = float32(int(q)-1) * d
		}
	}
}

func dequantizeIQ4NL(dst []float32, src []byte) {
	for off, si := 0, 0; si < len(src); off, si = off+32, si+18 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		dequantizeIQ4Nibbles(dst[off:off+32], src[si+2:si+18], d)
	}
}

func dequantizeIQ4XS(dst []float32, src []byte) {
	for off, si := 0, 0; si < len(src); off, si = off+256, si+136 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		scalesH := binary.LittleEndian.Uint16(src[si+2:])
		for sub := range 8 {
			lo := (src[si+4+sub/2] >> (4 * (sub % 2))) & 15
			hi := (scalesH >> (2 * sub)) & 3
			scale := d * float32((int(lo)|int(hi)<<4)-32)
			out, packed := off+sub*32, si+8+sub*16
			dequantizeIQ4Nibbles(dst[out:out+32], src[packed:packed+16], scale)
		}
	}
}

func dequantizeIQ4Nibbles(dst []float32, qs []byte, scale float32) {
	for j, q := range qs {
		dst[j] = scale * float32(tensor.IQ4NLValues()[q&15])
		dst[j+16] = scale * float32(tensor.IQ4NLValues()[q>>4])
	}
}

func dequantizeIQ3XXS(dst []float32, src []byte) {
	for off, si := 0, 0; si < len(src); off, si = off+256, si+98 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		for sub := range 8 {
			aux := binary.LittleEndian.Uint32(src[si+66+4*sub:])
			scale := d * (0.5 + float32(aux>>28)) * 0.5
			for group := range 4 {
				signs := tensor.IQ2XSSigns()[(aux>>(7*group))&127]
				out := off + sub*32 + group*8
				for half := range 2 {
					grid := tensor.IQ3XXSGrid()[src[si+2+8*sub+2*group+half]]
					for j := range 4 {
						sign := float32(1)
						i := half*4 + j
						if signs&(1<<i) != 0 {
							sign = -1
						}
						dst[out+i] = scale * float32(uint8(grid>>(8*j))) * sign
					}
				}
			}
		}
	}
}

// dequantizeIQ2XSBlock expands one 256-value IQ2_XS block. Each index word
// carries the low nine bits of the codebook index and a seven-bit sign pattern.
func dequantizeIQ2XSBlock(dst []float32, src []byte) {
	d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src))
	for ib32 := 0; ib32 < 8; ib32++ {
		s := src[66+ib32]
		db := [2]float32{
			d * (0.5 + float32(s&0x0f)) * 0.25,
			d * (0.5 + float32(s>>4)) * 0.25,
		}
		for l := 0; l < 4; l++ {
			qs := binary.LittleEndian.Uint16(src[2+2*(4*ib32+l):])
			grid := tensor.IQ2XSGrid()[qs&511]
			signs := tensor.IQ2XSSigns()[qs>>9]
			out := ib32*32 + l*8
			for j := 0; j < 8; j++ {
				sign := float32(1)
				if signs&(1<<uint(j)) != 0 {
					sign = -1
				}
				dst[out+j] = db[l/2] * float32(uint8(grid>>(8*j))) * sign
			}
		}
	}
}

// dequantizeIQ1MBlock expands one 256-value IQ1_M block. The four 16-bit scale
// words hold the shared FP16 scale in their high nibbles and the per-group
// 3-bit scales in the low twelve bits.
func dequantizeIQ1MBlock(dst []float32, src []byte) {
	var sc [4]uint16
	for i := range sc {
		sc[i] = binary.LittleEndian.Uint16(src[48+2*i:])
	}
	scale := (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)
	d := tensor.Float16ToFloat32(scale)
	for ib := 0; ib < 8; ib++ {
		dl1 := d * (2*float32((sc[ib/2]>>(6*(ib%2)+0))&0x7) + 1)
		dl2 := d * (2*float32((sc[ib/2]>>(6*(ib%2)+3))&0x7) + 1)
		qh0, qh1 := src[32+2*ib], src[32+2*ib+1]
		idx := [4]uint16{
			uint16(src[4*ib]) | (uint16(qh0) << 8 & 0x700),
			uint16(src[4*ib+1]) | (uint16(qh0) << 4 & 0x700),
			uint16(src[4*ib+2]) | (uint16(qh1) << 8 & 0x700),
			uint16(src[4*ib+3]) | (uint16(qh1) << 4 & 0x700),
		}
		delta := [4]float32{0.125, 0.125, 0.125, 0.125}
		if qh0&0x08 != 0 {
			delta[0] = -0.125
		}
		if qh0&0x80 != 0 {
			delta[1] = -0.125
		}
		if qh1&0x08 != 0 {
			delta[2] = -0.125
		}
		if qh1&0x80 != 0 {
			delta[3] = -0.125
		}
		for l := 0; l < 4; l++ {
			grid := tensor.IQ1SGrid()[idx[l]]
			dl := dl1
			if l >= 2 {
				dl = dl2
			}
			out := ib*32 + l*8
			for j := 0; j < 8; j++ {
				v := int8(grid >> (8 * j))
				dst[out+j] = dl * (float32(v) + delta[l])
			}
		}
	}
}

func dequantizeQ4_0(dst []float32, src []byte) {
	for off, si := 0, 0; si+18 <= len(src); off, si = off+32, si+18 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		for j := range 16 {
			dst[off+j] = d * float32(int(src[si+2+j]&0x0f)-8)
			dst[off+j+16] = d * float32(int(src[si+2+j]>>4)-8)
		}
	}
}

func dequantizeQ5_0(dst []float32, src []byte) {
	for off, si := 0, 0; si+22 <= len(src); off, si = off+32, si+22 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		qh := binary.LittleEndian.Uint32(src[si+2:])
		for j := range 16 {
			xh0 := uint8(((qh >> uint(j)) << 4) & 0x10)
			xh1 := uint8((qh >> uint(j+12)) & 0x10)
			dst[off+j] = d * float32(int(src[si+6+j]&0x0f|xh0)-16)
			dst[off+j+16] = d * float32(int(src[si+6+j]>>4|xh1)-16)
		}
	}
}

func dequantizeQ8_0(dst []float32, src []byte) {
	for off, si := 0, 0; si+34 <= len(src); off, si = off+32, si+34 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		for i := 0; i < 32; i++ {
			dst[off+i] = d * float32(int8(src[si+2+i]))
		}
	}
}

func getScaleMinK4(j int, q []byte) (uint8, uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	d := (q[j+4] & 0x0f) | ((q[j-4] >> 6) << 4)
	m := (q[j+4] >> 4) | ((q[j] >> 6) << 4)
	return d, m
}

func dequantizeQ4K(dst []float32, src []byte) {
	for off, si := 0, 0; si+144 <= len(src); off, si = off+256, si+144 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		dm := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si+2:]))
		scales := src[si+4 : si+16]
		qs := src[si+16 : si+144]
		is := 0
		for j := 0; j < 256; j += 64 {
			s0, m0 := getScaleMinK4(is, scales)
			s1, m1 := getScaleMinK4(is+1, scales)
			d1, min1 := d*float32(s0), dm*float32(m0)
			d2, min2 := d*float32(s1), dm*float32(m1)
			for l := 0; l < 32; l++ {
				dst[off+j+l] = d1*float32(qs[l]&0x0f) - min1
				dst[off+j+32+l] = d2*float32(qs[l]>>4) - min2
			}
			qs = qs[32:]
			is += 2
		}
	}
}

func dequantizeQ5K(dst []float32, src []byte) {
	for off, si := 0, 0; si+176 <= len(src); off, si = off+256, si+176 {
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
		dm := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si+2:]))
		scales := src[si+4 : si+16]
		qh := src[si+16 : si+48]
		ql := src[si+48 : si+176]
		is := 0
		for j := 0; j < 256; j += 64 {
			s0, m0 := getScaleMinK4(is, scales)
			s1, m1 := getScaleMinK4(is+1, scales)
			d1, min1 := d*float32(s0), dm*float32(m0)
			d2, min2 := d*float32(s1), dm*float32(m1)
			bit0 := uint8(1) << (2 * (j / 64))
			bit1 := bit0 << 1
			for l := 0; l < 32; l++ {
				q0 := ql[l] & 0x0f
				if qh[l]&bit0 != 0 {
					q0 += 16
				}
				q1 := ql[l] >> 4
				if qh[l]&bit1 != 0 {
					q1 += 16
				}
				dst[off+j+l] = d1*float32(q0) - min1
				dst[off+j+32+l] = d2*float32(q1) - min2
			}
			ql = ql[32:]
			is += 2
		}
	}
}

// dequantizeIQ2XXSBlock expands one 256-value IQ2_XXS block. The codebook and sign
// tables are shared with the ggml reference implementation.
func dequantizeIQ2XXSBlock(dst []float32, src []byte) {
	d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src))
	for ib32 := 0; ib32 < 8; ib32++ {
		base := 2 + 8*ib32
		aux0 := binary.LittleEndian.Uint32(src[base:])
		aux1 := binary.LittleEndian.Uint32(src[base+4:])
		db := d * (0.5 + float32(aux1>>28)) * 0.25
		for l := 0; l < 4; l++ {
			grid := tensor.IQ2XXSGrid()[(aux0>>(8*l))&0xff]
			signs := tensor.IQ2XSSigns()[(aux1>>(7*l))&127]
			out := ib32*32 + l*8
			for j := 0; j < 8; j++ {
				sign := float32(1)
				if signs&(1<<uint(j)) != 0 {
					sign = -1
				}
				dst[out+j] = db * float32(uint8(grid>>(8*j))) * sign
			}
		}
	}
}

// dequantizeIQ2SBlock expands one 256-value IQ2_S block.
func dequantizeIQ2SBlock(dst []float32, src []byte) {
	d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src))
	qs := src[2:66]
	qh := src[66:74]
	scales := src[74:82]
	signs := qs[32:64]
	for ib32 := 0; ib32 < 8; ib32++ {
		db0 := d * (0.5 + float32(scales[ib32]&0xf)) * 0.25
		db1 := d * (0.5 + float32(scales[ib32]>>4)) * 0.25
		for l := 0; l < 4; l++ {
			idx := uint16(qs[4*ib32+l]) | ((uint16(qh[ib32]) << (8 - 2*l)) & 0x300)
			grid := tensor.IQ2SGrid()[idx]
			signsByte := signs[4*ib32+l]
			db := db0
			if l >= 2 {
				db = db1
			}
			out := ib32*32 + l*8
			for j := 0; j < 8; j++ {
				sign := float32(1)
				if signsByte&(1<<uint(j)) != 0 {
					sign = -1
				}
				dst[out+j] = db * float32(uint8(grid>>(8*j))) * sign
			}
		}
	}
}

// dequantizeIQ3SBlock expands one 256-value IQ3_S block.
func dequantizeIQ3SBlock(dst []float32, src []byte) {
	d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src))
	qs := src[2:66]
	qh := src[66:74]
	signs := src[74:106]
	scales := src[106:110]
	for ib32 := 0; ib32 < 8; ib32 += 2 {
		db1 := d * (1 + 2*float32(scales[ib32/2]&0xf))
		db2 := d * (1 + 2*float32(scales[ib32/2]>>4))
		qsOff := ib32 * 8
		signsOff := ib32 * 4
		qhOff := ib32
		for half := 0; half < 2; half++ {
			db := db1
			if half == 1 {
				db = db2
			}
			for l := 0; l < 4; l++ {
				idx1 := uint16(qs[qsOff+2*l]) | ((uint16(qh[qhOff]) << (8 - 2*l)) & 256)
				idx2 := uint16(qs[qsOff+2*l+1]) | ((uint16(qh[qhOff]) << (7 - 2*l)) & 256)
				grid1 := tensor.IQ3SGrid()[idx1]
				grid2 := tensor.IQ3SGrid()[idx2]
				signsByte := signs[signsOff+l]
				out := ib32*32 + half*32 + l*8
				for j := 0; j < 4; j++ {
					sign := float32(1)
					if signsByte&(1<<uint(j)) != 0 {
						sign = -1
					}
					dst[out+j] = db * float32(uint8(grid1>>(8*j))) * sign
				}
				for j := 0; j < 4; j++ {
					sign := float32(1)
					if signsByte&(1<<uint(j+4)) != 0 {
						sign = -1
					}
					dst[out+j+4] = db * float32(uint8(grid2>>(8*j))) * sign
				}
			}
			qhOff++
			qsOff += 8
			signsOff += 4
		}
	}
}

func dequantizeQ6K(dst []float32, src []byte) {
	for off, si := 0, 0; si+210 <= len(src); off, si = off+256, si+210 {
		ql := src[si : si+128]
		qh := src[si+128 : si+192]
		sc := src[si+192 : si+208]
		d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si+208:]))
		for n := 0; n < 2; n++ {
			qlN := ql[n*64:]
			qhN := qh[n*32:]
			scN := sc[n*8:]
			base := off + n*128
			for l := 0; l < 32; l++ {
				is := l / 16
				q1 := int8((qlN[l]&0x0f)|(((qhN[l]>>0)&3)<<4)) - 32
				q2 := int8((qlN[l+32]&0x0f)|(((qhN[l]>>2)&3)<<4)) - 32
				q3 := int8((qlN[l]>>4)|(((qhN[l]>>4)&3)<<4)) - 32
				q4 := int8((qlN[l+32]>>4)|(((qhN[l]>>6)&3)<<4)) - 32
				dst[base+l] = d * float32(int8(scN[is+0])) * float32(q1)
				dst[base+l+32] = d * float32(int8(scN[is+2])) * float32(q2)
				dst[base+l+64] = d * float32(int8(scN[is+4])) * float32(q3)
				dst[base+l+96] = d * float32(int8(scN[is+6])) * float32(q4)
			}
		}
	}
}

// MatVec computes dst = M * x. dst must hold Rows values and x must hold Cols.
func MatVec(m tensor.Matrix, dst, x []float32) error {
	if int64(len(x)) != m.Cols {
		return fmt.Errorf("input length %d, want %d", len(x), m.Cols)
	}
	if int64(len(dst)) != m.Rows {
		return fmt.Errorf("output length %d, want %d", len(dst), m.Rows)
	}
	return matmul(m, dst, x, 1)
}

// MatMul computes dst[b, :] = M * x[b, :] for batch rows. x is laid out as
// batch contiguous Cols-wide rows, and dst as batch contiguous Rows-wide rows.
func MatMul(m tensor.Matrix, dst, x []float32, batch int) error {
	if batch <= 0 {
		return fmt.Errorf("invalid batch %d", batch)
	}
	if int64(len(x)) != int64(batch)*m.Cols {
		return fmt.Errorf("input length %d, want %d", len(x), int64(batch)*m.Cols)
	}
	if int64(len(dst)) != int64(batch)*m.Rows {
		return fmt.Errorf("output length %d, want %d", len(dst), int64(batch)*m.Rows)
	}
	return matmul(m, dst, x, batch)
}

func matmul(m tensor.Matrix, dst, x []float32, batch int) error {
	if !Supported(m.DType) {
		return fmt.Errorf("%w: %s", tensor.ErrUnsupportedDType, m.DType)
	}
	if err := m.Validate(); err != nil {
		return err
	}
	rowBytes, _ := m.DType.RowBytes(m.Cols)
	workers := 1
	if int64(len(m.Data)) >= 64*1024 {
		workers = runtime.GOMAXPROCS(0)
		if int64(workers) > m.Rows {
			workers = int(m.Rows)
		}
	}
	if workers <= 1 {
		matmulRows(m, dst, x, batch, 0, m.Rows, rowBytes)
		return nil
	}
	var wg sync.WaitGroup
	chunk := (m.Rows + int64(workers) - 1) / int64(workers)
	for w := 0; w < workers; w++ {
		start := int64(w) * chunk
		if start >= m.Rows {
			break
		}
		end := start + chunk
		if end > m.Rows {
			end = m.Rows
		}
		wg.Add(1)
		go func(start, end int64) {
			defer wg.Done()
			matmulRows(m, dst, x, batch, start, end, rowBytes)
		}(start, end)
	}
	wg.Wait()
	return nil
}

func matmulRows(m tensor.Matrix, dst, x []float32, batch int, rowStart, rowEnd int64, rowBytes uint64) {
	cols := int(m.Cols)
	layout, _ := m.DType.BlockLayout()
	for row := rowStart; row < rowEnd; row++ {
		src := m.Data[int64(row)*int64(rowBytes):]
		switch m.DType {
		case tensor.F32:
			rowPtr := src[:cols*4]
			for b := 0; b < batch; b++ {
				xb := x[b*cols : (b+1)*cols]
				out := dst[b*int(m.Rows)+int(row)]
				var sum float32
				for i := 0; i < cols; i++ {
					sum += xb[i] * math.Float32frombits(binary.LittleEndian.Uint32(rowPtr[i*4:]))
				}
				out = sum
				dst[b*int(m.Rows)+int(row)] = out
			}
		case tensor.F16:
			for b := 0; b < batch; b++ {
				xb := x[b*cols : (b+1)*cols]
				var sum float32
				for i := 0; i < cols; i++ {
					sum += xb[i] * tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[i*2:]))
				}
				dst[b*int(m.Rows)+int(row)] = sum
			}
		case tensor.BF16:
			for b := range batch {
				xb := x[b*cols : (b+1)*cols]
				var sum float32
				for i, v := range xb {
					sum += v * tensor.BFloat16ToFloat32(binary.LittleEndian.Uint16(src[i*2:]))
				}
				dst[b*int(m.Rows)+int(row)] = sum
			}
		case tensor.Q8_0:
			for b := 0; b < batch; b++ {
				xb := x[b*cols : (b+1)*cols]
				var sum float32
				for block, si := 0, 0; block < cols/32; block, si = block+1, si+34 {
					d := tensor.Float16ToFloat32(binary.LittleEndian.Uint16(src[si:]))
					for i := 0; i < 32; i++ {
						sum += xb[block*32+i] * d * float32(int8(src[si+2+i]))
					}
				}
				dst[b*int(m.Rows)+int(row)] = sum
			}
		case tensor.Q4_0, tensor.Q5_0:
			var values [32]float32
			for b := 0; b < batch; b++ {
				xb := x[b*cols : (b+1)*cols]
				var sum float32
				blockBytes := 18
				if m.DType == tensor.Q5_0 {
					blockBytes = 22
				}
				for block, si := 0, 0; block < cols/32; block, si = block+1, si+blockBytes {
					if m.DType == tensor.Q4_0 {
						dequantizeQ4_0(values[:], src[si:si+18])
					} else {
						dequantizeQ5_0(values[:], src[si:si+22])
					}
					for i := range 32 {
						sum += xb[block*32+i] * values[i]
					}
				}
				dst[b*int(m.Rows)+int(row)] = sum
			}
		default:
			var values [kQuantBlock]float32
			width, size := int(layout.Elements), int(layout.Bytes)
			for b := 0; b < batch; b++ {
				xb := x[b*cols : (b+1)*cols]
				var sum float32
				for off, si := 0, 0; off < cols; off, si = off+width, si+size {
					block := src[si : si+size]
					switch m.DType {
					case tensor.Q2_0:
						dequantizeQ2_0(values[:width], block)
					case tensor.IQ4NL:
						dequantizeIQ4NL(values[:width], block)
					case tensor.IQ4XS:
						dequantizeIQ4XS(values[:width], block)
					case tensor.IQ3XXS:
						dequantizeIQ3XXS(values[:width], block)
					case tensor.Q4_K:
						dequantizeQ4K(values[:], block)
					case tensor.Q5_K:
						dequantizeQ5K(values[:], block)
					case tensor.Q6_K:
						dequantizeQ6K(values[:], block)
					case tensor.IQ2XXS:
						dequantizeIQ2XXSBlock(values[:], block)
					case tensor.IQ2S:
						dequantizeIQ2SBlock(values[:], block)
					case tensor.IQ2XS:
						dequantizeIQ2XSBlock(values[:], block)
					case tensor.IQ3S:
						dequantizeIQ3SBlock(values[:], block)
					case tensor.IQ1M:
						dequantizeIQ1MBlock(values[:], block)
					}
					for i := range width {
						sum += xb[off+i] * values[i]
					}
				}
				dst[b*int(m.Rows)+int(row)] = sum
			}
		}
	}
}
