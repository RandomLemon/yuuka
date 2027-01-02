//go:build hip && linux

package qwen35

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// planBuildContext carries the build-time state the helpers of one plan build
// share. It replaces the mutable model fields the decode builders used to
// write, so a plan never depends on which build happened to run last on the
// model.
type planBuildContext struct {
	// int8Act and int8ActWidth record the activation row whose Q8_1 digits the
	// int8 matvecs of the current group read. They are a build-time check: the
	// plan is sequential, so a matvec on any other row means the planner forgot
	// to quantize it.
	int8Act      *hip.Buffer
	int8ActWidth int64
}

// The gfx1151 sweep found prepared recurrence faster from two rows onward.
const gdnPreparedMinRows = 2

// prefillMatmul appends the measured implementation for one prefill matmul.
func (m *Model) prefillMatmul(plan *hip.Plan, w weight, x *hip.Buffer, xOff uint64,
	out *hip.Buffer, outOff uint64, nIn, nOut, rows int64) error {
	return m.prefillMatmulPath(plan, w, x, xOff, out, outOff, nIn, nOut, rows,
		route.SelectPrefillPath(w.DType, rows, nIn, nOut))
}

func (m *Model) prefillMatmulPath(plan *hip.Plan, w weight, x *hip.Buffer, xOff uint64,
	out *hip.Buffer, outOff uint64, nIn, nOut, rows int64, path route.PrefillPath) error {
	switch path {
	case route.PrefillBatchedGemv:
		return plan.AddGemvBatchAt(w.Buf, 0, x, xOff, out, outOff, nIn, nOut, rows, w.DType)
	case route.PrefillStreaming:
		return plan.AddLMHeadAt(w.Buf, 0, x, xOff, out, outOff, nIn, nOut, rows, w.DType)
	case route.PrefillBLAS:
		if err := plan.AddCastF16At(x, xOff, m.prefill.xF16, 0, rows*nIn); err != nil {
			return err
		}
		return plan.AddGemmBlasAt(w.Buf, 0, m.prefill.xF16, m.prefill.yF16, out,
			outOff, nIn, nOut, rows)
	case route.PrefillMMQ:
		return m.prefillMMQPrepared(plan, w, x, xOff, out, outOff, nIn, nOut, rows)
	default:
		return plan.AddGemmPathAt(w.Buf, 0, x, xOff, out, outOff,
			nIn, nOut, rows, w.DType, route.GemmWMMA)
	}
}

// addGemmMMQ resolves the measured direct-route decision and appends one int8
// prefill GEMM. The decision is written as explicit plan fields before
// yuuka_plan_add.
func (m *Model) addGemmMMQ(plan *hip.Plan, w weight, qs, ds, out *hip.Buffer,
	outOff uint64, nIn, nOut, rows int64) error {
	decision, err := route.ResolveMMQDirectDecision(w.DType, nIn, nOut, rows, 0, 0)
	if err != nil {
		return err
	}
	return plan.AddGemmMmqDecisionAt(w.Buf, 0, qs, 0, ds, 0, out, outOff,
		nIn, nOut, rows, w.DType, decision)
}

// decodeMatmul appends one decode matvec. The streaming family serves every
// shape the decode graph dispatches except the shapes below its output-width
// crossover (the 32-output recurrent projections and the MoE router), which keep
// the per-row GEMV. The FP32 streaming kernel is the selected route; the int8
// variant runs only when Qwen35Options.Int8Matvec is set (docs/kernels.md section 5.1).
//
// The int8 route reads digits that decodeActGroup quantized for this group of
// matvecs, so a matvec on a row that was not prepared is a planning error and
// fails here rather than reading stale activations.
func (m *Model) decodeMatmul(bc *planBuildContext, plan *hip.Plan, w weight, x, out *hip.Buffer,
	nIn, nOut int64) error {
	path := route.DecodeGemvPerRow
	if !m.forceDecodeGemv {
		path = route.SelectDecodeGemvPath(w.DType, nIn, nOut, m.int8Matvec)
	}
	switch path {
	case route.DecodeGemvInt8:
		if !m.prequantizedInt8 {
			// The block quantizes the row it reads, so no quantization
			// operation is submitted for the group.
			return plan.AddGemvQ8_1FusedAt(w.Buf, 0, x, out, nIn, nOut, w.DType)
		}
		if bc.int8Act != x || bc.int8ActWidth != nIn {
			return fmt.Errorf("gpu: %s matvec on an activation row that was not"+
				" quantized for the group", route.DecodeGemvInt8)
		}
		return plan.AddGemvQ8_1At(w.Buf, 0, m.act8.qs, m.act8.ds, out, nIn, nOut, w.DType)
	case route.DecodeGemvStreaming:
		return plan.AddLMHeadAt(w.Buf, 0, x, 0, out, 0, nIn, nOut, 1, w.DType)
	default:
		return plan.AddGemv(w.Buf, x, out, nIn, nOut, w.DType)
	}
}

// decodeMatmulResidual appends the decode matvec that ends a sub-layer together
// with its residual add. out = W*x + res in one launch when the streaming kernel
// is selected; the per-row route
// keeps the two operations it has always had, because that kernel has no
// epilogue and the choice is made here, at plan build time, not at run time.
func (m *Model) decodeMatmulResidual(bc *planBuildContext, plan *hip.Plan, w weight, x, out, res *hip.Buffer,
	nIn, nOut int64) error {
	if !m.noResidualFusion && !m.forceDecodeGemv && !m.int8Matvec &&
		route.SelectDecodeGemvPath(w.DType, nIn, nOut, false) == route.DecodeGemvStreaming {
		return plan.AddGemvResidualAt(w.Buf, 0, x, 0, out, 0, res, 0, nIn, nOut, 1, w.DType)
	}
	if err := m.decodeMatmul(bc, plan, w, x, m.act.tmp, nIn, nOut); err != nil {
		return err
	}
	return plan.Add(out, m.act.tmp, nOut)
}

// decodeMatmulPair appends two projections that read the same activation row as
// one launch. It needs both shapes on the streaming route, because the fused
// block forms both dots over one traversal of the row; otherwise the plan keeps
// the two matvecs, and with the SwiGLU epilogue the separate SILU_MUL as well.
//
// The choice is made here, at plan build time, and the two forms are asserted to
// agree by the differential tests in decode_fusion_test.go.
func (m *Model) decodeMatmulPair(bc *planBuildContext, plan *hip.Plan, a, b weight, x, outA, outB *hip.Buffer,
	nIn, nOutA, nOutB int64, epilogue int) error {
	// The pair kernel decodes both matrices with one instantiation, so it needs
	// one weight dtype; a mixed pair keeps the two matvecs. That is a plan-build
	// decision, not a silent route change.
	streaming := route.SelectDecodeGemvPath(a.DType, nIn, nOutA, false) ==
		route.DecodeGemvStreaming &&
		route.SelectDecodeGemvPath(b.DType, nIn, nOutB, false) == route.DecodeGemvStreaming
	// A narrow equal-shape pair (the recurrent beta/alpha rank projection) takes
	// the same fused launch even though each matrix alone is below the streaming
	// crossover: one launch over both rows is what pays, and the pair kernel
	// covers the shape when the K step is a multiple of 512 for the packed
	// dtypes, or 256 for the FP32 rank projection.
	quantNarrow := nIn%512 == 0 && (a.DType == tensor.Q4_K ||
		a.DType == tensor.Q5_K || a.DType == tensor.Q6_K || a.DType == tensor.Q8_0)
	floatNarrow := a.DType == tensor.F32 && nOutA == 32 && nIn%256 == 0
	narrow := epilogue == hip.PairWriteBoth && nOutA == nOutB && a.DType == b.DType &&
		(quantNarrow || floatNarrow)
	usable := !m.noPairFusion && !m.forceDecodeGemv && !m.int8Matvec &&
		a.DType == b.DType && (streaming || narrow) &&
		(epilogue != hip.PairSwiglu || nOutA == nOutB)
	if usable {
		// The SwiGLU epilogue consumes the second row inside the kernel, so the
		// fused form takes no second output.
		second := outB
		if epilogue == hip.PairSwiglu {
			second = nil
		}
		return plan.AddGemvPairAt(a.Buf, 0, b.Buf, 0, x, 0, outA, 0, second, 0, nIn,
			nOutA, nOutB, a.DType, b.DType, epilogue)
	}
	if err := m.decodeMatmul(bc, plan, a, x, outA, nIn, nOutA); err != nil {
		return err
	}
	if err := m.decodeMatmul(bc, plan, b, x, outB, nIn, nOutB); err != nil {
		return err
	}
	if epilogue == hip.PairSwiglu {
		return plan.AddSiluMul(outA, outB, outA, nOutA)
	}
	return nil
}

// decodeMatmulSwiglu appends the gate and up projections and their SwiGLU
// product, either as one fused launch or as two matvecs and a SILU_MUL.
func (m *Model) decodeMatmulSwiglu(bc *planBuildContext, plan *hip.Plan, gate, up weight, x, out *hip.Buffer,
	nIn, nOut int64) error {
	return m.decodeMatmulPair(bc, plan, gate, up, x, out, m.act.ffnUp, nIn, nOut, nOut,
		hip.PairSwiglu)
}

// decodeActGroup prepares the Q8_1 digits of one decode activation row for the
// matvecs that read it. It emits one quantization operation for the group, which
// is what keeps the activation from being re-quantized per projection, and skips
// it when no consumer takes the int8 route so a model whose weights are all FP32
// pays nothing. The plan is sequential, so the digits stay valid until the next
// group.
func (m *Model) decodeActGroup(bc *planBuildContext, plan *hip.Plan, x *hip.Buffer, nIn int64,
	consumers ...tensor.DType) error {
	bc.int8Act = nil
	bc.int8ActWidth = 0
	if m.forceDecodeGemv || !m.int8Matvec || !m.prequantizedInt8 {
		return nil
	}
	needed := false
	for _, dtype := range consumers {
		if route.IsInt8DecodeDType(dtype) {
			needed = true
			break
		}
	}
	if !needed {
		return nil
	}
	if err := plan.AddQuantizeQ8_1At(x, 0, m.act8.qs, m.act8.ds, nIn, 1); err != nil {
		return err
	}
	bc.int8Act = x
	bc.int8ActWidth = nIn
	return nil
}

// prefillProjection is one prefill matmul that reads the shared activation
// tile at offset zero.
type prefillProjection struct {
	w    weight
	out  *hip.Buffer
	nOut int64
}

// prefillProjections runs several projections that read the same activation
// tile. When two or more of them select the MMQ route, the Q8_1 quantization of
// that tile runs once for the group instead of once per projection; the q/k/v
// and qkv/gate groups are the measured case. Projections on other routes keep
// their own implementation and their own input handling.
func (m *Model) prefillProjections(plan *hip.Plan, x *hip.Buffer, nIn, rows int64,
	projections []prefillProjection) error {
	mmq := 0
	for _, projection := range projections {
		if route.SelectPrefillPath(projection.w.DType, rows, nIn, projection.nOut) == route.PrefillMMQ {
			mmq++
		}
	}
	if mmq > 1 {
		if err := plan.AddQuantizeQ8_1At(x, 0, m.prefill.xQ8, m.prefill.xDS, nIn, rows); err != nil {
			return err
		}
	}
	for _, projection := range projections {
		if mmq > 1 && route.SelectPrefillPath(projection.w.DType, rows, nIn, projection.nOut) == route.PrefillMMQ {
			if err := m.addGemmMMQ(plan, projection.w, m.prefill.xQ8, m.prefill.xDS,
				projection.out, 0, nIn, projection.nOut, rows); err != nil {
				return err
			}
			continue
		}
		if err := m.prefillMatmul(plan, projection.w, x, 0, projection.out, 0, nIn,
			projection.nOut, rows); err != nil {
			return err
		}
	}
	return nil
}

// prefillMMQPrepared quantizes the activation tile to Q8_1 and runs the int8
// GEMM. The quantization is a separate plan operation so a gate/up pair that
// reads the same normalized tile can share it.
func (m *Model) prefillMMQPrepared(plan *hip.Plan, w weight, x *hip.Buffer,
	xOff uint64, out *hip.Buffer, outOff uint64, nIn, nOut, rows int64) error {
	if err := plan.AddQuantizeQ8_1At(x, xOff, m.prefill.xQ8, m.prefill.xDS, nIn, rows); err != nil {
		return err
	}
	return m.addGemmMMQ(plan, w, m.prefill.xQ8, m.prefill.xDS, out, outOff,
		nIn, nOut, rows)
}
