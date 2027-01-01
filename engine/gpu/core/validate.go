//go:build hip && linux

package core

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// ValidateMatrix rejects unsupported dense HIP dtypes and bad row widths before
// any device allocation.
func ValidateMatrix(name string, matrix tensor.Matrix) error {
	if !route.DTypeTraits(matrix.DType).HIPDense {
		return fmt.Errorf("tensor %q uses unsupported HIP dtype %s", name, matrix.DType)
	}
	if _, err := matrix.DType.RowBytes(matrix.Cols); err != nil {
		return fmt.Errorf("tensor %q: %w", name, err)
	}
	return nil
}

// ValidateMoEMatrix validates one routed or shared expert matrix. Expert
// tensors are the only family whose dtype set includes the IQ2/IQ3 codebooks,
// so they get the wider predicate instead of ValidateMatrix.
func ValidateMoEMatrix(name string, matrix tensor.Matrix) error {
	if !route.DTypeTraits(matrix.DType).HIPMoE {
		return fmt.Errorf("tensor %q uses unsupported HIP dtype %s", name, matrix.DType)
	}
	if _, err := matrix.DType.RowBytes(matrix.Cols); err != nil {
		return fmt.Errorf("tensor %q: %w", name, err)
	}
	return nil
}
