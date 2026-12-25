package cpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tensor/quant"
)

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
	if !quant.Supported(m.DType) {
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
		return matmulRows(m, dst, x, batch, 0, m.Rows, rowBytes)
	}
	var (
		wg       sync.WaitGroup
		errMu    sync.Mutex
		firstErr error
	)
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
			if err := matmulRows(m, dst, x, batch, start, end, rowBytes); err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				errMu.Unlock()
			}
		}(start, end)
	}
	wg.Wait()
	return firstErr
}

func matmulRows(m tensor.Matrix, dst, x []float32, batch int, rowStart, rowEnd int64, rowBytes uint64) error {
	cols := int(m.Cols)
	layout, _ := m.DType.BlockLayout()
	const maxBlockElements = 256
	var values [maxBlockElements]float32
	for row := rowStart; row < rowEnd; row++ {
		src := m.Data[int64(row)*int64(rowBytes):]
		switch m.DType {
		case tensor.F32:
			rowPtr := src[:cols*4]
			for b := 0; b < batch; b++ {
				xb := x[b*cols : (b+1)*cols]
				var sum float32
				for i := 0; i < cols; i++ {
					sum += xb[i] * math.Float32frombits(binary.LittleEndian.Uint32(rowPtr[i*4:]))
				}
				dst[b*int(m.Rows)+int(row)] = sum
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
		default:
			width, size := int(layout.Elements), int(layout.Bytes)
			if width <= 0 || width > len(values) || size <= 0 {
				return fmt.Errorf("invalid block layout for %s: %+v", m.DType, layout)
			}
			for b := 0; b < batch; b++ {
				xb := x[b*cols : (b+1)*cols]
				var sum float32
				for off, si := 0, 0; off < cols; off, si = off+width, si+size {
					if err := quant.DequantizeBlock(values[:width], m.DType, src[si:si+size]); err != nil {
						return fmt.Errorf("decode %s block: %w", m.DType, err)
					}
					for i := range width {
						sum += xb[off+i] * values[i]
					}
				}
				dst[b*int(m.Rows)+int(row)] = sum
			}
		}
	}
	return nil
}
