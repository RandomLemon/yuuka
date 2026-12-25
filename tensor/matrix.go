package tensor

import "fmt"

// Matrix is a packed weight matrix with rows x columns elements stored in
// blocks of DType. Data is a byte view (typically into an mmap'd GGUF file).
type Matrix struct {
	Data  []byte
	Rows  int64
	Cols  int64
	DType DType
}

// Validate checks block layout and byte length only. Execution capability is
// backend-specific: query quant.Supported(dtype) or HIP traits separately.
func (m Matrix) Validate() error {
	block, err := m.DType.BlockLayout()
	if err != nil {
		return err
	}
	if block.Elements <= 0 || block.Bytes <= 0 {
		return fmt.Errorf("%w: invalid block layout for %s", ErrUnsupportedDType, m.DType)
	}
	rowBytes, err := m.DType.RowBytes(m.Cols)
	if err != nil {
		return err
	}
	if m.Rows <= 0 {
		return fmt.Errorf("invalid row count %d", m.Rows)
	}
	if m.Rows > (1<<63-1)/int64(rowBytes) {
		return fmt.Errorf("matrix byte size overflows")
	}
	want := m.Rows * int64(rowBytes)
	if int64(len(m.Data)) != want {
		return fmt.Errorf("matrix data has %d bytes, want %d", len(m.Data), want)
	}
	return nil
}
