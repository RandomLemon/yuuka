// Package cpu implements stateless reference operators over packed tensors.
package cpu

import "math"

// RMSNorm normalizes src into dst using per-element weights.
func RMSNorm(dst, src, weight []float32, eps float32) {
	var sum float64
	for _, v := range src {
		sum += float64(v) * float64(v)
	}
	mean := float32(sum / float64(len(src)))
	scale := float32(1.0 / math.Sqrt(float64(mean+eps)))
	for i := range dst {
		dst[i] = src[i] * scale * weight[i]
	}
}

// RMSNormInPlace normalizes x using per-element weights.
func RMSNormInPlace(x, weight []float32, eps float32) {
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	mean := float32(sum / float64(len(x)))
	scale := float32(1.0 / math.Sqrt(float64(mean+eps)))
	for i := range x {
		x[i] *= scale * weight[i]
	}
}

// l2NormHead normalizes one head and applies an additional scale.
func l2NormHead(x []float32, eps float32, extra float32) {
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	scale := float32(1.0/math.Sqrt(sum+float64(eps))) * extra
	for i := range x {
		x[i] *= scale
	}
}

// ApplyRoPE applies split-half text RoPE to the rotating dimensions of each head.
func ApplyRoPE(vec []float32, heads, stride, headDim, rotDim int, pos int, base float64) {
	half := rotDim / 2
	if half == 0 {
		return
	}
	// The Qwen3.5 MRoPE sections collapse to standard RoPE when all position
	// components are equal, which is the text-only path.
	for i := 0; i < half; i++ {
		theta := float64(pos) * math.Pow(base, -2*float64(i)/float64(rotDim))
		c := float32(math.Cos(theta))
		s := float32(math.Sin(theta))
		for h := 0; h < heads; h++ {
			off := h*stride + i
			x0 := vec[off]
			x1 := vec[off+half]
			vec[off] = x0*c - x1*s
			vec[off+half] = x0*s + x1*c
		}
	}
}

// SoftmaxInPlace replaces logits with max-shifted softmax probabilities.
func SoftmaxInPlace(x []float32) {
	if len(x) == 0 {
		return
	}
	max := x[0]
	for _, v := range x[1:] {
		if v > max {
			max = v
		}
	}
	var sum float32
	for i, v := range x {
		e := float32(math.Exp(float64(v - max)))
		x[i] = e
		sum += e
	}
	inv := 1.0 / sum
	for i := range x {
		x[i] *= inv
	}
}

// Dot returns the Dot product of equal-length vectors.
func Dot(a, b []float32) float32 {
	var sum float32
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// AddInPlace adds an equal-length vector to dst.
func AddInPlace(dst, src []float32) {
	for i := range dst {
		dst[i] += src[i]
	}
}

// Sigmoid returns the logistic function of x.
func Sigmoid(x float32) float32 {
	return 1.0 / (1.0 + float32(math.Exp(float64(-x))))
}

// SiLU returns x scaled by its Sigmoid.
func SiLU(x float32) float32 {
	return x * Sigmoid(x)
}

// softplus returns the smooth positive transform of x.
func softplus(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}
