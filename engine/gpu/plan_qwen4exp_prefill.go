//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

type qwen4Projection struct {
	name  string
	out   *hip.Buffer
	width int64
	// ssmConv, when non-nil, fuses the gated delta-net four-tap depthwise
	// convolution into this projection's wide F16 epilogue. The projection
	// then writes the convolved rows to out and the raw tile-boundary rows to
	// ssmConv.raw.
	ssmConv *qwen4SSMConv
}

// qwen4SSMConv carries the extra operands of the fused SSM convolution
// projection.
type qwen4SSMConv struct {
	raw     *hip.Buffer // raw rows of every 32-token tile boundary [rows,width]
	weights *hip.Buffer // FP32 taps [width,4] in [channel][tap] order
}

// fastPrefill reports whether one prefill plan of rows rows takes the fast
// quantized routes. Short plans keep the tier-1 arithmetic of the 16-row
// submission, so the tier-2 routes never serve a plan whose row count does not
// amortize them.
func (m *Qwen4Model) fastPrefill(rows int64) bool {
	return m.opts.PrefillFastNumerics && rows >= qwen4FastPrefillMinRows
}

// qwen4MoEPrefillTile returns the routed-expert assignment tile for one
// qwen4exp chunk. The fast route submits at most 2048 rows, so every full
// chunk uses the 64-assignment tile; a shorter tail steps down.
func qwen4MoEPrefillTile(rows int64) int64 {
	switch {
	case rows >= 512:
		return 64
	case rows >= 256:
		return 32
	default:
		return 16
	}
}

// selectQwen4PrefillPath returns the prefill route of one projection class.
// Tier 1 keeps the arithmetic of the 16-row submission: above 16 rows it takes
// the weight-staged streaming form, which is bitwise equal to it, or the
// row-blocked GEMV for the shapes that form does not serve. The fast route
// (Options.PrefillFastNumerics above qwen4FastPrefillMinRows) takes the
// quantized multi-row routes, which are faster but only meet the
// diverse-criteria gate.
func (m *Qwen4Model) selectQwen4PrefillPath(dtype tensor.DType, rows, nIn, nOut int64) hip.PrefillPath {
	// Small batches keep the decode activation precision for all-row verification.
	if rows <= hip.MaxLMHeadRows {
		if hip.SelectLMHeadPath(dtype, rows, nIn, nOut) {
			return hip.PrefillStreaming
		}
		return hip.PrefillBatchedGemv
	}
	if !m.fastPrefill(rows) {
		if hip.SelectLMHeadWSPath(dtype, rows, nIn, nOut) && !m.opts.DisablePrefillDenseMultiRow {
			return hip.PrefillStreamingWS
		}
		return hip.PrefillBatchedGemv
	}
	if m.qwen4DenseF16Eligible(dtype, rows, nIn, nOut) {
		return hip.PrefillF16
	}
	switch dtype {
	case tensor.BF16:
		if nOut < 64 {
			return hip.PrefillTile
		}
		if rows >= 32 {
			return hip.PrefillBLAS
		}
	case tensor.IQ4NL:
		if nIn%128 == 0 && nOut >= 64 && rows >= 64 {
			return hip.PrefillMMQ
		}
	case tensor.IQ4XS:
		if nIn%256 == 0 && nOut >= 64 && rows >= 64 {
			return hip.PrefillMMQ
		}
	case tensor.Q8_0:
		// The Q8_0 int8 tile fills a 128-channel block and the direct layout
		// serves every 128-aligned shape from 64 rows. Narrower outputs keep the
		// FP16 WMMA route, which is the only other Q8_0 form.
		if rows >= 64 && nIn%128 == 0 && nOut%128 == 0 {
			return hip.PrefillMMQ
		}
	}
	return hip.SelectPrefillPath(dtype, rows, nIn, nOut)
}

// qwen4DenseF16ShapeEligible is the measured shape table of the wide F16 dense
// route. The 256-channel tile with a cached F16 activation is the measured
// winner on the wide Q8_0 projection classes and on the BF16 PLE/indexer
// projections; the table is re-screened at 128, 512, and 2048 rows in
// docs/benchmarks/qwen4_35b_a3b.md. Narrow outputs keep the int8 MMQ, rocBLAS,
// or 128-channel F16 reference route. The 4096 -> 2048 cells are selected from
// 256 rows up on the projection group's total, because the int8 route needs its
// own Q8_1 quantize pass even where its GEMM is slightly faster.
func qwen4DenseF16ShapeEligible(dtype tensor.DType, rows, nIn, nOut int64) bool {
	if rows < 128 || nIn%64 != 0 || nOut%128 != 0 || nOut <= 256 {
		return false
	}
	switch dtype {
	case tensor.BF16:
		// The indexer query projection and the PLE key/value projections.
		return nOut >= 512
	case tensor.Q8_0:
		switch {
		case nIn == 256 && nOut >= 4096:
			// The hyper-connection up projection (256 -> 8192).
			return true
		case nIn == 4096 && nOut >= 2048:
			// The SSM output and attention output projections (4096 -> 2048).
			// At 128 rows the int8 direct tile is clearly faster (3.9 vs
			// 6.5 ms for ssm_out). From 256 rows up the F16 tile wins on the
			// projection group's total: the int8 route also needs its own Q8_1
			// quantize pass, which costs more than the 1.2 ms the GEMM saves at
			// 2048 rows (2026-12-08).
			return rows >= 256
		case nIn == 2048 && nOut >= 4096:
			// The GDN and attention query projections (2048 -> 4096/8192).
			return true
		default:
			return false
		}
	default:
		return false
	}
}

// qwen4DenseF16Available reports whether this model may select the wide F16
// dense route at all: gfx1151, the fast prefill route, and the explicit opt-out.
func (m *Qwen4Model) qwen4DenseF16Available() bool {
	if m.device == nil || m.opts.DisablePrefillDenseF16 || !m.opts.PrefillFastNumerics {
		return false
	}
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	return arch == "gfx1151"
}

// qwen4DenseChannelTile returns the wide F16 dense channel tile override. The
// zero default lets the kernel pick 256 channels when the output width is
// 256-aligned and the 128-channel reference tile otherwise.
func (m *Qwen4Model) qwen4DenseChannelTile() uint32 {
	return uint32(m.opts.PrefillDenseTile)
}

// qwen4DenseThreads returns the wide F16 dense wave-layout override.
func (m *Qwen4Model) qwen4DenseThreads() uint32 {
	return uint32(m.opts.PrefillDenseThreads)
}

// qwen4DenseF16Eligible reports whether a dense projection takes the wide F16
// WMMA route. A model without an open device (the plan-selection unit tests)
// never selects it.
func (m *Qwen4Model) qwen4DenseF16Eligible(dtype tensor.DType, rows, nIn, nOut int64) bool {
	if !m.qwen4DenseF16Available() || !m.fastPrefill(rows) {
		return false
	}
	return qwen4DenseF16ShapeEligible(dtype, rows, nIn, nOut)
}

// addQwen4Projections shares Q8_1 staging and BLAS casts for the same input.
// ready means the caller already quantized that exact input and row count.
func (m *Qwen4Model) addQwen4Projections(p *hip.Plan, x *hip.Buffer, off uint64, nIn, rows int64, ready bool, projections ...qwen4Projection) error {
	return m.addQwen4ProjectionsQ8(p, x, off, nIn, rows, m.prefill.xQ8, m.prefill.xDS, ready, projections...)
}

// addQwen4ProjectionsQ8 is addQwen4Projections with an explicit Q8_1 staging
// pair. It exists for projections whose activation must stay quantized for a
// later consumer while the default xQ8 scratch is reused by another projection
// in between.
func (m *Qwen4Model) addQwen4ProjectionsQ8(p *hip.Plan, x *hip.Buffer, off uint64, nIn, rows int64,
	qs, ds *hip.Buffer, ready bool, projections ...qwen4Projection) error {
	pf := &m.prefill
	var castDType tensor.DType
	// The F16 cast is shared by every wide dense projection of this group. It
	// stays valid until another operation overwrites the scratch buffer, which
	// in this loop is only the rocBLAS BF16/F16 cast. Keying it on the group's
	// (x, off, rows, nIn) is enough because the whole group reads one span.
	f16Ready := false
	for _, proj := range projections {
		if rows == 1 {
			if err := m.addDecodeMatvecAt(p, proj.name, x, off, proj.out, 0, nIn, proj.width); err != nil {
				return err
			}
			continue
		}
		w := m.weights[proj.name]
		nOut := proj.width
		path := m.selectQwen4PrefillPath(w.dtype, rows, nIn, nOut)
		if proj.ssmConv != nil && path != hip.PrefillF16 {
			return fmt.Errorf("gpu: qwen4exp prefill projection %q: the fused SSM convolution needs the wide F16 route", proj.name)
		}
		var err error
		switch path {
		case hip.PrefillStreaming:
			err = p.AddLMHeadAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, rows, w.dtype)
		case hip.PrefillStreamingWS:
			err = m.addQwen4ProjectionWS(p, proj, x, off, nIn, rows)
		case hip.PrefillMMQ:
			if !ready {
				if err := p.AddQuantizeQ8_1At(x, off, qs, ds, nIn, rows); err != nil {
					return err
				}
				ready = true
			}
			err = p.AddGemmMmqAt(w.buf, 0, qs, ds, proj.out, 0, nIn, nOut, rows, w.dtype)
		case hip.PrefillF16:
			if !f16Ready {
				if pf.xF16 == nil {
					return fmt.Errorf("gpu: qwen4exp prefill projection %q: the wide F16 route needs the F16 scratch", proj.name)
				}
				if err := p.AddCastF16At(x, off, pf.xF16, 0, rows*nIn); err != nil {
					return fmt.Errorf("gpu: qwen4exp prefill cast for %q: %w", proj.name, err)
				}
				f16Ready = true
				castDType = 0
			}
			if proj.ssmConv != nil {
				err = p.AddGemmF16ActSSMConvAt(w.buf, 0, pf.xF16, 0, proj.out, 0,
					proj.ssmConv.raw, 0, proj.ssmConv.weights, 0, nIn, nOut, rows, w.dtype)
			} else {
				err = p.AddGemmF16ActAt(w.buf, 0, pf.xF16, 0, proj.out, 0, nIn, nOut, rows, w.dtype,
					m.qwen4DenseChannelTile(), m.qwen4DenseThreads())
			}
		case hip.PrefillBLAS:
			if castDType != w.dtype {
				if w.dtype == tensor.BF16 {
					err = p.AddCastBF16At(x, off, pf.xF16, 0, rows*nIn)
				} else {
					err = p.AddCastF16At(x, off, pf.xF16, 0, rows*nIn)
				}
				if err != nil {
					return fmt.Errorf("gpu: qwen4exp prefill cast for %q: %w", proj.name, err)
				}
				castDType = w.dtype
				f16Ready = false
			}
			if w.dtype == tensor.BF16 {
				err = p.AddGemmBF16At(w.buf, 0, pf.xF16, pf.yF16, proj.out, 0, nIn, nOut, rows)
			} else {
				err = p.AddGemmBlasAt(w.buf, 0, pf.xF16, pf.yF16, proj.out, 0, nIn, nOut, rows)
			}
		case hip.PrefillTile:
			err = p.AddGemmPathAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, rows, w.dtype, hip.GemmAuto)
		case hip.PrefillWMMA:
			err = p.AddGemmPathAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, rows, w.dtype, hip.GemmWMMA)
		default:
			if rows > hip.MaxLMHeadRows {
				err = m.addQwen4ProjectionsBlocked(p, x, off, nIn, rows, hip.MaxLMHeadRows, proj)
				break
			}
			err = p.AddGemvBatchAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, rows, w.dtype)
		}
		if err != nil {
			return fmt.Errorf("gpu: qwen4exp prefill projection %q: %w", proj.name, err)
		}
	}
	return nil
}

// addQwen4ProjectionsBlocked submits one row block of at most limit rows per
// projection, choosing the same route the row-blocked prefill takes for that
// block size. It is the fallback for a projection class whose multi-row route
// is not bitwise equal to the row-blocked route.
func (m *Qwen4Model) addQwen4ProjectionsBlocked(p *hip.Plan, x *hip.Buffer, off uint64, nIn, rows, limit int64, projections ...qwen4Projection) error {
	for _, proj := range projections {
		w := m.weights[proj.name]
		nOut := proj.width
		for i := int64(0); i < rows; i += limit {
			n := min(limit, rows-i)
			xOff, outOff := off+uint64(i*nIn)*4, uint64(i*nOut)*4
			var err error
			if hip.SelectLMHeadPath(w.dtype, n, nIn, nOut) {
				err = p.AddLMHeadAt(w.buf, 0, x, xOff, proj.out, outOff, nIn, nOut, n, w.dtype)
			} else {
				err = p.AddGemvBatchAt(w.buf, 0, x, xOff, proj.out, outOff, nIn, nOut, n, w.dtype)
			}
			if err != nil {
				return fmt.Errorf("gpu: qwen4exp prefill projection %q: %w", proj.name, err)
			}
		}
	}
	return nil
}

// addQwen4ProjectionWS submits the weight-staged streaming form for the whole
// 16-row blocks of a projection and the row-blocked route for the remainder, so
// every row block keeps the arithmetic of the 16-row submission.
func (m *Qwen4Model) addQwen4ProjectionWS(p *hip.Plan, proj qwen4Projection, x *hip.Buffer, off uint64, nIn, rows int64) error {
	w := m.weights[proj.name]
	nOut := proj.width
	blocks := rows - rows%hip.MaxLMHeadRows
	err := p.AddLMHeadWSAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, blocks, w.dtype)
	if err == nil && blocks < rows {
		rest := rows - blocks
		xOff, outOff := off+uint64(blocks*nIn)*4, uint64(blocks*nOut)*4
		if hip.SelectLMHeadPath(w.dtype, rest, nIn, nOut) {
			err = p.AddLMHeadAt(w.buf, 0, x, xOff, proj.out, outOff, nIn, nOut, rest, w.dtype)
		} else {
			err = p.AddGemvBatchAt(w.buf, 0, x, xOff, proj.out, outOff, nIn, nOut, rest, w.dtype)
		}
	}
	if err != nil {
		return fmt.Errorf("gpu: qwen4exp prefill projection %q: %w", proj.name, err)
	}
	return nil
}

func (m *Qwen4Model) buildPrefillPlan(s *Qwen4Session, rows int, mode prefillOutput, slot int) (_ *hip.Plan, err error) {
	if rows <= 1 || rows > m.prefillRows || (mode == prefillAllLogits && rows > maxSpecDraft) {
		return nil, fmt.Errorf("gpu: invalid qwen4exp prefill plan rows %d", rows)
	}
	p, err := m.device.NewPlan()
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.Close())
		}
	}()
	c, pf := m.config, &m.prefill
	// Slot 1 stages the next chunk while slot 0 runs, so its plan reads the
	// alternate token and PLE buffers.
	acts, tokens := pf.qwen4Activations, pf.tokens
	if slot == 1 {
		acts.pleStaged, tokens = pf.pleStagedAlt, pf.tokensAlt
	}
	a, n := &acts, int64(rows)
	emb := m.weights["token_embd.weight"]
	stride, err := emb.dtype.RowBytes(c.HiddenSize)
	if err != nil {
		return nil, err
	}
	if err := errors.Join(
		p.AddEmbeddingBatchAt(emb.buf, a.subIn, tokens, 0, n, c.HiddenSize, int64(stride), c.VocabSize, emb.dtype),
		p.AddHCReplicateAt(a.subIn, a.residual, 0, 0, c.HiddenSize, c.HCCount, n),
	); err != nil {
		return nil, err
	}
	var cropped bool
	normReady := false
	var activeInject *hip.Buffer
	var pending *qwen4HCUpdate
	lastRes := uint64(n-1) * uint64(m.width.hc) * 4
	for i, ratio := range c.CompressRatios {
		prefix := fmt.Sprintf("blk.%d.", i)
		if pending != nil {
			if s.pleConv[i] != nil {
				return nil, fmt.Errorf("gpu: deferred %s residual update crosses a PLE stage", prefix)
			}
			if pending.mixDone {
				// The fused reduce/combine op already applied the residual
				// update and submitted this layer's attention mix.
				activeInject = pending.inject
			} else {
				// A deferred MoE residual update is consumed by this layer's
				// attention mix in the same cache-resident block. Layers with a
				// PLE stage never receive a pending update.
				activeInject, err = m.addQwen4PrefillHCMixAfterUpdate(p, prefix+"hc_attn_", n, *pending,
					normReady, nil, !normReady)
			}
			pending = nil
		} else {
			if s.pleConv[i] != nil {
				if err := m.addQwen4PLE(p, s.pleConv[i], a, prefix, n); err != nil {
					return nil, fmt.Errorf("gpu: %sPLE: %w", prefix, err)
				}
			}
			activeInject, err = m.addPrefillHCMix(p, prefix+"hc_attn_", n, normReady, activeInject, !normReady)
		}
		if err != nil {
			return nil, err
		}
		lastQSA := ratio > 0 && i == len(c.CompressRatios)-1 && s.pleConv[i] == nil &&
			!m.moeDiag.isDumpLayer(i)
		cropped = lastQSA && mode == prefillLastLogit && !m.disableLastLayerCrop
		if ratio == 0 {
			err = m.addQwen4PrefillGDN(p, s, i, prefix, n)
		} else if err = m.addQwen4PrefillQSAKeys(p, s, i, prefix, ratio, n); err == nil {
			err = m.addQwen4PrefillQSAQueries(p, s, i, prefix, ratio, n)
		}
		if err != nil {
			return nil, fmt.Errorf("gpu: %ssequence mixer: %w", prefix, err)
		}
		if cropped {
			// The final layer's FFN cannot change the logits of an earlier row,
			// so only the last row runs it. That row's attention still consumes
			// the batched queries and selected blocks of the whole chunk.
			p.MarkTail()
			if _, _, err := m.addQwen4PrefillFFN(p, i, prefix, 1, uint64(n-1), "", "", activeInject, mode, false); err != nil {
				return nil, err
			}
			continue
		}
		var nextNorm, nextAttn string
		if i+1 < len(c.CompressRatios) && s.pleConv[i+1] == nil {
			nextAttn = fmt.Sprintf("blk.%d.hc_attn_", i+1)
			if m.usePrefillHCFusion(nextAttn, n) {
				nextNorm = nextAttn
			}
		}
		nextPLE := i+1 < len(c.CompressRatios) && s.pleConv[i+1] != nil
		deferUpdate := i+1 < len(c.CompressRatios) && !nextPLE && nextNorm == ""
		activeInject, pending, err = m.addQwen4PrefillFFN(p, i, prefix, n, 0, nextNorm, nextAttn, activeInject, mode, deferUpdate)
		if err != nil {
			return nil, err
		}
		if m.moeDiag.isDumpLayer(i) {
			return p, nil
		}
		normReady = nextNorm != ""
	}
	if pending != nil {
		if pending.mixDone {
			return nil, fmt.Errorf("gpu: fused hyper-connection combine without a following layer")
		}
		pf := &m.prefill
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, pending.inject, pending.residualOff,
			pending.subOff, pending.injectOff, c.HiddenSize, c.HCCount, n); err != nil {
			return nil, err
		}
	}

	if !cropped {
		if m.config.MTPCompressRatio != 0 && pf.hNextnBatch != nil {
			if err := p.AddCopy(pf.hNextnBatch, a.residual, n*m.width.hc); err != nil {
				return nil, fmt.Errorf("gpu: qwen4exp h_nextn batch copy: %w", err)
			}
		}
		p.MarkTail()
	}
	if mode != prefillAllLogits {
		if err := m.addQwen4HCMix(p, a, "output_hc_", 1, lastRes, false, false); err != nil {
			return nil, err
		}
		return p, m.addDecodeMatvec(p, m.outputName, a.subIn, m.act.logits, c.HiddenSize, c.VocabSize)
	}
	if err := m.addQwen4HCMix(p, a, "output_hc_", n, 0, false, false); err != nil {
		return nil, err
	}
	w := m.weights[m.outputName]
	if hip.SelectLMHeadPath(w.dtype, n, c.HiddenSize, c.VocabSize) {
		if err := p.AddLMHeadAt(w.buf, 0, a.subIn, 0, m.specLogits, 0, c.HiddenSize, c.VocabSize, n, w.dtype); err != nil {
			return nil, err
		}
	} else {
		for i := range n {
			if err := p.AddGemvAt(w.buf, 0, a.subIn, uint64(4*i*c.HiddenSize), m.specLogits,
				uint64(4*i*c.VocabSize), c.HiddenSize, c.VocabSize, w.dtype); err != nil {
				return nil, err
			}
		}
	}
	// The speculative verifier needs only each row's argmax, so the tail that
	// downloads a full logit row is replaced by one token per row. Non-MTP
	// sessions leave the buffer nil and keep the full logits.
	if s.verifyArgmax != nil {
		if err := p.AddArgmax(m.specLogits, 0, s.verifyArgmax, 0, nil, 0, n, c.VocabSize); err != nil {
			return nil, fmt.Errorf("gpu: qwen4exp verify argmax: %w", err)
		}
	}
	return p, nil
}

// usePrefillHCFusion reports whether the sublayer mix may run as one fused BF16
// kernel. The fusion stages its operands in BF16, so it is a tier-2 route:
// tier 1 keeps the row-blocked projections that reproduce the 16-row
// arithmetic.
func (m *Qwen4Model) usePrefillHCFusion(prefix string, rows int64) bool {
	c := m.config
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	return m.fastPrefill(rows) && m.prefillBLAS &&
		arch == "gfx1151" && c.HCCount == 4 && c.HiddenSize%64 == 0 && c.HCLowRank%64 == 0 &&
		m.weights[prefix+"down.weight"].dtype == tensor.BF16 &&
		m.weights[prefix+"up.weight"].dtype == tensor.BF16
}

// usePrefillHCFusionQ8 reports whether the Qwen4 fast prefill may run the Q8_0
// hyper-connection pair: the fused norm/inject/Q8_1 kernel for the int8 down,
// and the fused up projection plus read-mix that reconstructs each stream lane
// from the residual and the per-(row,stream) scales. The route is gfx1151-only
// and applies at 128 rows or more; tier-1 plans and DisablePrefillHCQ8 keep the
// split norm, quantize, up projection, and read-mix.
func (m *Qwen4Model) usePrefillHCFusionQ8(prefix string, rows int64) bool {
	c := m.config
	if m.opts.DisablePrefillHCQ8 || m.device == nil || !m.fastPrefill(rows) {
		return false
	}
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	if arch != "gfx1151" || c.HCCount != 4 || c.HiddenSize%32 != 0 || c.HCLowRank%64 != 0 {
		return false
	}
	down, up := m.weights[prefix+"down.weight"], m.weights[prefix+"up.weight"]
	inject := m.weights[prefix+"inject.weight"]
	if down.dtype != tensor.Q8_0 || inject.dtype != tensor.Q8_0 {
		return false
	}
	return up.dtype == tensor.Q8_0 || up.dtype == tensor.Q6_K
}

// addQwen4HCMixQ8 runs the prefill hyper-connection mix with the fused Q8_0
// pair. The norm/inject/Q8_1 kernel feeds the int8 down and records one scale
// per (row,stream); the fused up/read-mix rebuilds each stream lane from the
// residual, that scale, and the stream norm weights, so the FP32 normalized
// matrix and the up-projection gates are never materialized.
func (m *Qwen4Model) addQwen4HCMixQ8(p *hip.Plan, a *qwen4Activations, prefix string, rows int64,
	residualOff uint64, inject bool) error {
	if !inject {
		return fmt.Errorf("gpu: %s fused Q8 hyper-connection mix needs the injection gates", prefix)
	}
	if residualOff != 0 {
		return fmt.Errorf("gpu: %s fused Q8 hyper-connection mix needs a zero residual offset", prefix)
	}
	// The unpaired mix keeps one launch for the whole chunk. The paired updater
	// drives addQwen4HCMixQ8Rows per block.
	return m.addQwen4HCMixQ8Rows(p, a, prefix, 0, rows, false)
}

// addQwen4HCMixQ8Rows is addQwen4HCMixQ8 for rows rows starting at row0. It
// exists so a pending residual update and the norm/quant that consumes it can
// be submitted as one cache-resident block. normReady reports that the fused
// reduce/combine op already produced this mixer's norm scales, Q8_1 digits, and
// injection gates, so the norm/quant launch is skipped.
func (m *Qwen4Model) addQwen4HCMixQ8Rows(p *hip.Plan, a *qwen4Activations, prefix string,
	row0, rows int64, normReady bool) error {
	pf, c := &m.prefill, m.config
	width := m.width.hc
	down := m.weights[prefix+"down.weight"]
	injectW := m.weights[prefix+"inject.weight"]
	normW := m.weights[prefix+"norm.weight"].buf
	up := m.weights[prefix+"up.weight"]
	residualBytes := uint64(row0) * uint64(width) * 4
	streamBytes := uint64(row0) * uint64(c.HCCount) * 4
	q8Bytes := uint64(row0) * uint64(width)
	dsBytes := uint64(row0) * uint64(width/32) * 8
	lowBytes := uint64(row0) * uint64(c.HCLowRank) * 4
	subBytes := uint64(row0) * uint64(c.HiddenSize) * 4
	// The fused norm/quant writes the Q8_1 activation for the int8 down, the
	// per-stream scales for the up/mix, and the injection gates in one kernel,
	// so the FP32 normalized matrix is never materialized.
	if !normReady {
		if err := p.AddHCNormQuantQ8At(a.residual, normW, injectW.buf, a.hcInject, pf.hcNormScales,
			pf.xQ8, pf.xDS, [7]uint64{residualBytes, 0, 0, streamBytes, streamBytes, q8Bytes, dsBytes},
			c.HiddenSize, c.HCCount, rows, float32(c.RMSNormEps)); err != nil {
			return fmt.Errorf("gpu: %sQ8 norm/quant: %w", prefix, err)
		}
	}
	if err := p.AddGemmMmqOffAt(down.buf, 0, pf.xQ8, q8Bytes, pf.xDS, dsBytes,
		a.hcLowRank, lowBytes, width, c.HCLowRank, rows, down.dtype); err != nil {
		return fmt.Errorf("gpu: %sQ8 down: %w", prefix, err)
	}
	if err := p.AddHCScaleSiLUAt(a.hcLowRank, lowBytes, rows*c.HCLowRank, 1/float32(c.HCCount)); err != nil {
		return err
	}
	if err := p.AddHCUpReadMixQ8At(a.subIn, a.hcLowRank, up.buf, a.residual, pf.hcNormScales,
		normW, [6]uint64{subBytes, lowBytes, 0, residualBytes, streamBytes, 0},
		c.HCLowRank, c.HiddenSize, c.HCCount, rows, up.dtype); err != nil {
		return fmt.Errorf("gpu: %sQ8 up/mix: %w", prefix, err)
	}
	return nil
}

// qwen4HCMixTileMaxRows bounds one cache-resident hyper-connection block. The
// fused norm/quant and up/read-mix streams stop scaling with rows once the
// chunk residual no longer fits the shared MALL: at 2048 rows the norm/quant
// bin costs 9.8x its 512-row launch for 4x the rows. Submitting a pending
// residual update and the mix that consumes it as adjacent 512-row blocks keeps
// the residual block hot between producer and consumer. Every block stays at
// or above 128 rows, the floor of the fused Q8 kernels.
const qwen4HCMixTileMaxRows = 512

func qwen4HCMixTile(rows int64) (block int64, count int) {
	if rows <= qwen4HCMixTileMaxRows {
		return rows, 1
	}
	count = int((rows + qwen4HCMixTileMaxRows - 1) / qwen4HCMixTileMaxRows)
	return (rows + int64(count) - 1) / int64(count), count
}

// qwen4HCUpdate is a sublayer residual update waiting for the mix that consumes
// it. The offsets are byte offsets into the prefill residual, sublayer output,
// and injection buffers.
type qwen4HCUpdate struct {
	inject                         *hip.Buffer
	residualOff, subOff, injectOff uint64
	// mixDone reports that the fused reduce/combine op already applied the
	// update and submitted the consuming mix, so the next layer only adopts
	// inject as its active injection gate.
	mixDone bool
}

// usePrefillReduceCombine reports whether the routed-expert reduce, the
// hyper-connection residual update, and the next mixer's norm, Q8_1
// quantization, and injection may run as one fused pass. The route is
// prefill-only, gfx1151-only, and requires the fused Q8_0 hyper-connection
// kernels on both sides of the update; Options.DisablePrefillReduceCombine
// keeps the three separate passes for A/B measurement.
func (m *Qwen4Model) usePrefillReduceCombine(ffnPrefix, nextPrefix string, rows int64) bool {
	if m.opts.DisablePrefillReduceCombine || nextPrefix == "" || ffnPrefix == "" {
		return false
	}
	c := m.config
	if !m.usePrefillHCFusionQ8(ffnPrefix, rows) || !m.usePrefillHCFusionQ8(nextPrefix, rows) {
		return false
	}
	if m.weights[nextPrefix+"inject.weight"].dtype != tensor.Q8_0 {
		return false
	}
	hidden, streams := uint64(c.HiddenSize), uint64(c.HCCount)
	// The kernel stages the updated [streams, hidden] residual row in LDS.
	return hidden%4 == 0 && (hidden*streams)%128 == 0 &&
		hidden*streams*4 <= hip.MaxHCNormQuantStageBytes
}

// qwen4ReduceCombineTile returns the row block of the fused reduce/combine
// loop. It follows the hyper-connection block bound so the expert rows, the
// residual block, and the Q8_1 activation of one block stay resident between
// the producer and the mix that consumes them. The measurement-only
// YUUKA_QWEN4_REDUCE_COMBINE_BLOCK override selects a single whole-chunk launch
// for the A/B of section 6.3 of the Phase 7 plan.
func qwen4ReduceCombineTile(rows int64) (block int64, count int) {
	if text := os.Getenv("YUUKA_QWEN4_REDUCE_COMBINE_BLOCK"); text != "" {
		if limit, err := strconv.ParseInt(text, 10, 64); err == nil && limit > 0 {
			if rows <= limit {
				return rows, 1
			}
			count = int((rows + limit - 1) / limit)
			return (rows + int64(count) - 1) / int64(count), count
		}
	}
	return qwen4HCMixTile(rows)
}

// addQwen4ReduceCombineRows submits the fused reduce/combine pass for rows rows
// starting at row0: the weighted routed-expert sum with the gated shared
// expert, the residual update of the sublayer whose gates are in inject, and
// the next mixer's norm scales, Q8_1 digits, and injection gates.
func (m *Qwen4Model) addQwen4ReduceCombineRows(p *hip.Plan, layerPrefix, nextPrefix string,
	row0, rows int64, inject, nextInject *hip.Buffer, expertF16 bool) error {
	pf, c := &m.prefill, m.config
	width, h, u := m.width.hc, c.HiddenSize, c.ExpertUsedCount
	gateVec := m.weights[layerPrefix+"ffn_gate_inp_shexp.weight"]
	injectW := m.weights[nextPrefix+"inject.weight"]
	expertRowBytes := uint64(4)
	if expertF16 {
		expertRowBytes = 2
	}
	offsets := [13]uint64{
		uint64(row0) * uint64(width) * 4,
		uint64(row0) * uint64(u) * uint64(h) * expertRowBytes,
		uint64(row0) * uint64(u) * 4,
		uint64(row0) * uint64(h) * 4,
		0,
		uint64(row0) * uint64(h) * 4,
		uint64(row0) * uint64(c.HCCount) * 4,
		0,
		0,
		uint64(row0) * uint64(c.HCCount) * 4,
		uint64(row0) * uint64(c.HCCount) * 4,
		uint64(row0) * uint64(width),
		uint64(row0) * uint64(width/32) * 8,
	}
	// YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE=1 is the measurement-only A/B of the
	// norm operand: the norm pass re-reads the residual row instead of taking it
	// from the LDS stage.
	stageRow := os.Getenv("YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE") != "1"
	if err := p.AddMoEReduceHCCombineQ8Mode(pf.residual, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.buf, pf.subIn, inject, m.weights[nextPrefix+"norm.weight"].buf, injectW.buf,
		nextInject, pf.hcNormScales, pf.xQ8, pf.xDS, offsets, h, c.HCCount, rows, u,
		float32(c.RMSNormEps), gateVec.dtype, expertF16, stageRow); err != nil {
		return fmt.Errorf("gpu: %s fused reduce/combine: %w", layerPrefix, err)
	}
	return nil
}

// addQwen4PrefillReduceCombine submits the fused reduce/combine pass and the
// hyper-connection mix that consumes it as one row-block loop, and returns the
// next mixer's injection gates. It replaces the reduce, the deferred residual
// update, and the norm/quantize launch of the next layer.
func (m *Qwen4Model) addQwen4PrefillReduceCombine(p *hip.Plan, layerPrefix, nextPrefix string,
	rows int64, activeInject *hip.Buffer, expertF16 bool) (*hip.Buffer, error) {
	pf := &m.prefill
	nextInject := m.otherInject(activeInject)
	blockRows, blocks := qwen4ReduceCombineTile(rows)
	for i := range blocks {
		row := int64(i) * blockRows
		n := min(blockRows, rows-row)
		if n <= 0 {
			break
		}
		if err := m.addQwen4ReduceCombineRows(p, layerPrefix, nextPrefix, row, n,
			activeInject, nextInject, expertF16); err != nil {
			return nil, err
		}
		if err := m.addQwen4HCMixQ8Rows(p, &pf.qwen4Activations, nextPrefix, row, n, true); err != nil {
			return nil, err
		}
	}
	return nextInject, nil
}

// addQwen4PrefillHCMixAfterUpdate submits a pending residual update and the
// hyper-connection mix that reads the updated residual. Above the block bound
// the two operations run as adjacent 512-row blocks so the producer's residual
// block is still cache-resident for the norm, down, and up/mix that consume it;
// below the bound both keep their historical single launch.
func (m *Qwen4Model) addQwen4PrefillHCMixAfterUpdate(p *hip.Plan, prefix string, rows int64,
	update qwen4HCUpdate, normReady bool, readyInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	if rows <= qwen4HCMixTileMaxRows || normReady || update.inject == nil ||
		!m.usePrefillHCFusionQ8(prefix, rows) {
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, update.inject,
			update.residualOff, update.subOff, update.injectOff, c.HiddenSize, c.HCCount, rows); err != nil {
			return nil, err
		}
		return m.addPrefillHCMix(p, prefix, rows, normReady, readyInject, recon)
	}
	blockRows, blocks := qwen4HCMixTile(rows)
	for i := range blocks {
		row := int64(i) * blockRows
		n := min(blockRows, rows-row)
		if n <= 0 {
			break
		}
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, update.inject,
			update.residualOff+uint64(row)*uint64(m.width.hc)*4,
			update.subOff+uint64(row)*uint64(c.HiddenSize)*4,
			update.injectOff+uint64(row)*uint64(c.HCCount)*4,
			c.HiddenSize, c.HCCount, n); err != nil {
			return nil, err
		}
		if err := m.addQwen4HCMixQ8Rows(p, &pf.qwen4Activations, prefix, row, n, false); err != nil {
			return nil, err
		}
	}
	return pf.hcInject, nil
}

// reconPrefillHCNorm reports whether the sublayer norm can stay un-materialized:
// the producer writes one FP32 scale per (row,stream) and the mix consumer
// reconstructs each lane's normalized value from the residual, that scale and
// the stream norm weights. The reconstruction is bit-identical to the FP32
// norm matrix, so it is independent of the BF16-norm option and stays off when
// that option is requested. It also requires that nothing modifies the residual
// between the producer and the consumer.
func (m *Qwen4Model) reconPrefillHCNorm(prefix string, rows int64) bool {
	return !m.opts.HCNormBF16 && os.Getenv("YUUKA_QWEN4_HC_RECON") != "0" &&
		m.fusePrefillInject(prefix, rows) &&
		m.weights[prefix+"inject.weight"].dtype == tensor.BF16
}

// fusePrefillInject reports whether the sublayer injection can be accumulated
// inside the norm kernel. The fused prefill form is BF16-only: the qwen4
// checkpoint's Q8_0 injection stays on the standalone projection because the
// fused Q8_0 dot moved a greedy token in TestRealQwen4ExpGPUPrefill. Q8_0
// injection is fused for the one-row decode norm instead.
func (m *Qwen4Model) fusePrefillInject(prefix string, rows int64) bool {
	return m.usePrefillHCFusion(prefix, rows) &&
		m.weights[prefix+"inject.weight"].dtype == tensor.BF16
}

// otherInject returns the injection ping-pong buffer that is not active. The
// norm of a sublayer reads the active buffer and writes the next one, so the
// two spans can never alias.
func (m *Qwen4Model) otherInject(active *hip.Buffer) *hip.Buffer {
	if active == m.prefill.hcInject {
		return m.prefill.hcInjectAlt
	}
	return m.prefill.hcInject
}

// addPrefillHCMix projects the low-rank sublayer input and mixes the streams.
// It returns the buffer holding this sublayer's injection gates. normReady
// means the preceding residual update already wrote the norm; readyInject is
// the fused injection output of that update. recon is only valid when the
// residual is not modified between the producer and this mix.
func (m *Qwen4Model) addPrefillHCMix(p *hip.Plan, prefix string, rows int64,
	normReady bool, readyInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	if !m.usePrefillHCFusion(prefix, rows) {
		if err := m.addQwen4HCMix(p, &pf.qwen4Activations, prefix, rows, 0, true, m.fastPrefill(rows)); err != nil {
			return nil, err
		}
		return pf.hcInject, nil
	}
	width := m.width.hc
	fused := m.fusePrefillInject(prefix, rows)
	recon = recon && m.reconPrefillHCNorm(prefix, rows)

	inject := pf.hcInject
	injectReady := false
	if !normReady {
		norm := pf.hcNorm
		if fused && m.opts.HCNormBF16 {
			norm = nil
		}
		var injectW, injectOut *hip.Buffer
		if fused {
			injectW, injectOut = m.weights[prefix+"inject.weight"].buf, pf.hcInject
		}
		normW := m.weights[prefix+"norm.weight"].buf
		var err error
		if recon {
			err = p.AddHCNormScalesAt(pf.residual, normW, pf.xF16, pf.hcNormScales, injectW,
				injectOut, [9]uint64{}, c.HiddenSize, c.HCCount, rows, float32(c.RMSNormEps), false)
		} else {
			err = p.AddHCNormBF16At(pf.residual, normW, norm, pf.xF16, injectW, injectOut,
				[6]uint64{}, c.HiddenSize, c.HCCount, rows, float32(c.RMSNormEps), false)
		}
		if err != nil {
			return nil, err
		}
		injectReady = fused
	} else if fused && readyInject != nil {
		inject, injectReady = readyInject, true
	} else if fused && m.opts.HCNormBF16 {
		return nil, fmt.Errorf("gpu: %s missing fused hyper-connection injection", prefix)
	}
	downName := prefix + "down.weight"
	var downErr error
	if packed := m.packedHCDown[downName]; m.opts.PackedHCDown && packed != nil {
		// The packed input belongs only to this down projection. An unfused
		// injection or the BF16 up/mix mode keeps the row-major norm.
		if rows == 512 && injectReady && !m.opts.HCNormBF16 {
			downErr = p.AddPackedHCDownBF16FromNorm(packed, pf.xF16, pf.yF16, pf.hcLowRank)
		} else {
			downErr = p.AddPackedHCDownBF16(packed, pf.xF16, pf.yF16, pf.hcLowRank, rows)
		}
	} else {
		downErr = p.AddGemmBF16At(m.weights[downName].buf, 0, pf.xF16, pf.yF16,
			pf.hcLowRank, 0, width, c.HCLowRank, rows)
	}
	if downErr != nil {
		return nil, fmt.Errorf("gpu: prefill projection %q: %w", downName, downErr)
	}
	// Injection gates keep FP32 activations unless the norm kernel fused them.
	if !injectReady {
		if err := m.addQwen4Projections(p, pf.hcNorm, 0, width, rows, false,
			qwen4Projection{name: prefix + "inject.weight", out: pf.hcInject, width: c.HCCount}); err != nil {
			return nil, err
		}
		inject = pf.hcInject
	}
	if err := p.AddHCScaleSiLUAt(pf.hcLowRank, 0, rows*c.HCLowRank, 1/float32(c.HCCount)); err != nil {
		return nil, err
	}
	if err := p.AddCastBF16At(pf.hcLowRank, 0, pf.hcLowRankBF16, 0, rows*c.HCLowRank); err != nil {
		return nil, err
	}
	if recon {
		return inject, p.AddHCUpReadMixReconAt(m.weights[prefix+"up.weight"].buf, pf.hcLowRankBF16,
			pf.residual, pf.hcNormScales, m.weights[prefix+"norm.weight"].buf, pf.subIn,
			pf.hcGate, [8]uint64{}, c.HCLowRank, c.HiddenSize, c.HCCount, rows)
	}
	normBF16 := fused && m.opts.HCNormBF16
	norm := pf.hcNorm
	if normBF16 {
		norm = pf.xF16
	}
	return inject, p.AddHCUpReadMixAt(m.weights[prefix+"up.weight"].buf, pf.hcLowRankBF16, norm,
		pf.subIn, pf.hcGate, [5]uint64{}, c.HCLowRank, c.HiddenSize, c.HCCount, rows, normBF16)
}

// addPrefillHCWriteNorm updates the residual with the finished sublayer and
// writes the next sublayer norm. When the next injection is fused, it also
// accumulates that injection into the inactive ping-pong buffer and returns it.
// recon is only valid when nothing modifies the residual before the norm is
// consumed.
func (m *Qwen4Model) addPrefillHCWriteNorm(p *hip.Plan, prefix string, rows int64,
	activeInject *hip.Buffer, recon bool) (*hip.Buffer, error) {
	pf, c := &m.prefill, m.config
	fused := m.fusePrefillInject(prefix, rows)
	recon = recon && m.reconPrefillHCNorm(prefix, rows)
	norm := pf.hcNorm
	var injectW, injectOut *hip.Buffer
	next := activeInject
	if fused {
		injectW = m.weights[prefix+"inject.weight"].buf
		injectOut = m.otherInject(activeInject)
		next = injectOut
		if m.opts.HCNormBF16 {
			norm = nil
		}
	}
	normW := m.weights[prefix+"norm.weight"].buf
	var err error
	if recon {
		err = p.AddHCWriteNormScalesAt(pf.residual, pf.subOut, activeInject, normW, pf.xF16,
			pf.hcNormScales, injectW, injectOut, [9]uint64{}, c.HiddenSize, c.HCCount, rows,
			float32(c.RMSNormEps), false)
	} else {
		err = p.AddHCWriteNormAt(pf.residual, pf.subOut, activeInject, normW, norm, pf.xF16,
			injectW, injectOut, [8]uint64{}, c.HiddenSize, c.HCCount, rows,
			float32(c.RMSNormEps), false)
	}
	return next, err
}

func (m *Qwen4Model) addQwen4PrefillFFN(p *hip.Plan, layer int, prefix string, rows int64,
	row uint64, nextNorm, nextAttn string, activeInject *hip.Buffer, mode prefillOutput,
	deferUpdate bool) (*hip.Buffer, *qwen4HCUpdate, error) {
	pf, c := &m.prefill, m.config
	off, inj := row*uint64(m.width.hc)*4, row*uint64(c.HCCount)*4
	// The mixer writes its output for the whole row block; a single-row FFN
	// consumes the row it owns instead of the first one.
	mixer := row * uint64(c.HiddenSize) * 4
	a := pf.qwen4Activations
	ffnPrefix := prefix + "hc_ffn_"
	if m.usePrefillHCFusion(ffnPrefix, rows) {
		next, err := m.addPrefillHCWriteNorm(p, ffnPrefix, rows, activeInject, true)
		if err != nil {
			return nil, nil, err
		}
		if activeInject, err = m.addPrefillHCMix(p, ffnPrefix, rows, true, next, true); err != nil {
			return nil, nil, err
		}
	} else if rows == 1 {
		if err := p.AddHCWriteCombineAt(pf.residual, pf.subOut, activeInject, off, mixer, inj,
			c.HiddenSize, c.HCCount, rows); err != nil {
			return nil, nil, err
		}
		a.hcInject = m.act.hcInject
		a.subIn = m.act.subIn
		if err := m.addQwen4HCMix(p, &a, ffnPrefix, rows, off, true, m.fastPrefill(rows)); err != nil {
			return nil, nil, err
		}
		activeInject = m.act.hcInject
	} else {
		var err error
		update := qwen4HCUpdate{inject: activeInject, residualOff: off, subOff: mixer, injectOff: inj}
		if activeInject, err = m.addQwen4PrefillHCMixAfterUpdate(p, ffnPrefix, rows, update,
			false, nil, m.fastPrefill(rows)); err != nil {
			return nil, nil, err
		}
	}
	// The fused route consumes the expert rows in the same pass that updates
	// the residual, so the reduce is not submitted on its own.
	fused := nextNorm == "" && !m.moeDiag.isDumpLayer(layer) && rows > 1 &&
		m.usePrefillReduceCombine(ffnPrefix, nextAttn, rows)
	expertF16, err := m.addQwen4PrefillMoE(p, &a, layer, prefix, rows, mode, fused)
	if err != nil {
		return nil, nil, fmt.Errorf("gpu: %sMoE: %w", prefix, err)
	}
	if m.moeDiag.isDumpLayer(layer) {
		return activeInject, nil, nil
	}
	if nextNorm != "" {
		next, err := m.addPrefillHCWriteNorm(p, nextNorm, rows, activeInject, false)
		return next, nil, err
	}
	if fused {
		// The reduce, the residual update, the next mixer's norm/quantize, and
		// the mix that consumes them run as one block loop, so the next layer
		// only adopts the new injection gates.
		next, err := m.addQwen4PrefillReduceCombine(p, prefix, nextAttn, rows, activeInject, expertF16)
		if err != nil {
			return nil, nil, err
		}
		return next, &qwen4HCUpdate{inject: next, residualOff: off, mixDone: true}, nil
	}
	// The caller consumes the MoE residual update together with the next
	// layer's attention mix so both touch one cache-resident block.
	if deferUpdate && rows > qwen4HCMixTileMaxRows && m.usePrefillHCFusionQ8(ffnPrefix, rows) {
		return activeInject, &qwen4HCUpdate{inject: activeInject, residualOff: off}, nil
	}
	return activeInject, nil, p.AddHCWriteCombineAt(pf.residual, pf.subOut, activeInject, off, 0, 0,
		c.HiddenSize, c.HCCount, rows)
}

// qwen4PrefillSSMConvEligible reports whether one layer's gated delta-net input
// projection may fuse the four-tap depthwise convolution into its wide F16
// epilogue. The fused form is the production 256-channel, 512-thread tile with
// the F16 activation copy, so it needs the measured dense shape table's
// PrefillF16 route, the prepared 128-state recurrence, and a four-tap kernel.
// Options.DisablePrefillSSMConv and the channel-tile or thread-layout
// measurement overrides keep the split projection and convolution.
func (m *Qwen4Model) qwen4PrefillSSMConvEligible(rows int64, dtype tensor.DType, nIn, nOut int64) bool {
	c := m.config
	if m.opts.DisablePrefillSSMConv || !m.fastPrefill(rows) || rows < 128 {
		return false
	}
	if c.SSMStateSize != 128 || c.SSMConvKernel != 4 || m.opts.LegacyDeltaNet {
		return false
	}
	if nIn%64 != 0 || nOut%256 != 0 {
		return false
	}
	if m.qwen4DenseChannelTile() == 128 || m.qwen4DenseThreads() == 256 {
		return false
	}
	return m.qwen4DenseF16Available() &&
		m.selectQwen4PrefillPath(dtype, rows, nIn, nOut) == hip.PrefillF16
}

func (m *Qwen4Model) addQwen4PrefillGDN(p *hip.Plan, s *Qwen4Session, layer int, prefix string, rows int64) error {
	pf, c, w := &m.prefill, m.config, m.width
	weight := func(name string) *hip.Buffer { return m.weights[prefix+name].buf }
	betaW, alphaW := m.weights[prefix+"ssm_beta.weight"], m.weights[prefix+"ssm_alpha.weight"]
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	// The paired narrow kernel runs both 32-output Q8_0 projections in one
	// launch over the shared activation tile. It is measured faster than the
	// two separate WMMA projections at the fast-route chunk sizes.
	pair := m.fastPrefill(rows) && !m.opts.NoPairFusion && rows >= 128 && arch == "gfx1151" &&
		betaW.dtype == tensor.Q8_0 && alphaW.dtype == tensor.Q8_0 &&
		c.HiddenSize%128 == 0 && c.SSMTimeStepRank%16 == 0
	qkvProj := qwen4Projection{name: prefix + "attn_qkv.weight", out: pf.qkv, width: w.conv}
	var fusedConv bool
	if m.qwen4PrefillSSMConvEligible(rows, m.weights[prefix+"attn_qkv.weight"].dtype, c.HiddenSize, w.conv) {
		// The fused epilogue writes the convolved rows to pf.conv and leaves the
		// raw rows of every 32-token tile boundary in pf.qkv for the boundary
		// pass and the carry state.
		fusedConv = true
		qkvProj.out = pf.conv
		qkvProj.ssmConv = &qwen4SSMConv{raw: pf.qkv, weights: weight("ssm_conv1d.weight")}
	}
	projections := []qwen4Projection{
		qkvProj,
		{name: prefix + "attn_gate.weight", out: pf.z, width: c.SSMInnerSize},
	}
	if !pair {
		projections = append(projections,
			qwen4Projection{name: prefix + "ssm_beta.weight", out: pf.beta, width: c.SSMTimeStepRank},
			qwen4Projection{name: prefix + "ssm_alpha.weight", out: pf.alpha, width: c.SSMTimeStepRank})
	}
	if err := m.addQwen4Projections(p, pf.subIn, 0, c.HiddenSize, rows, false, projections...); err != nil {
		return err
	}
	if pair {
		if err := p.AddPrefillQ8Pair(betaW.buf, alphaW.buf, pf.subIn, pf.beta, pf.alpha,
			c.HiddenSize, c.SSMTimeStepRank, rows); err != nil {
			return fmt.Errorf("gpu: %s beta/alpha pair: %w", prefix, err)
		}
	}
	var prepared *hip.Buffer
	if m.DeviceArchitecture() == "gfx1151" && c.SSMStateSize == 128 && rows >= gdnPreparedMinRows && !m.opts.LegacyDeltaNet {
		prepared = pf.gdnPrepared
		if prepared == nil {
			prepared = pf.q
		}
	}
	if err := p.AddRecurrentChunkWithGate(hip.RecurrentChunkArgs{
		ConvState: s.conv[layer], State: s.recState[layer], QKV: pf.qkv, Z: pf.z, Alpha: pf.alpha,
		Beta: pf.beta, ConvWeights: weight("ssm_conv1d.weight"), DT: weight("ssm_dt.bias"),
		A: weight("ssm_a"), Norm: weight("ssm_norm.weight"), Conv: pf.conv, Out: pf.gdnNorm, Prepared: prepared,
		Rows: rows, Groups: c.SSMGroupCount, Heads: c.SSMTimeStepRank, StateSize: c.SSMStateSize,
		ConvDim: w.conv, Inner: c.SSMInnerSize, Kernel: c.SSMConvKernel,
		Eps: float32(c.RMSNormEps), QScale: float32(1 / math.Sqrt(float64(c.SSMStateSize))),
		ConvApplied: fusedConv,
	}, hip.GateSigmoid); err != nil {
		return err
	}
	return m.addQwen4Projections(p, pf.gdnNorm, 0, c.SSMInnerSize, rows, false,
		qwen4Projection{name: prefix + "ssm_out.weight", out: pf.subOut, width: c.HiddenSize})
}

func (m *Qwen4Model) addQwen4PrefillQSAKeys(p *hip.Plan, s *Qwen4Session, layer int, prefix string, ratio, rows int64) error {
	pf, c, w := &m.prefill, m.config, m.width
	weight := func(name string) *hip.Buffer { return m.weights[prefix+name].buf }
	capacity := uint32(s.tableBlocks * m.blockSize)
	main := hip.QSAPaging{BlockSize: uint32(m.blockSize), Capacity: capacity, Ratio: ratio, DType: m.kvType}
	index := main
	index.DType = m.idxType
	dim, idxDim, rot := c.HeadDim, c.IndexerHeadDim, c.RoPEDim
	eps, base := float32(c.RMSNormEps), float32(c.RoPEFreqBase)
	keys := []qwen4Projection{
		{name: prefix + "attn_k.weight", out: pf.k, width: w.kv},
		{name: prefix + "attn_v.weight", out: pf.v, width: w.kv},
		{name: prefix + "indexer.k_proj.weight", out: pf.idxK, width: idxDim},
		{name: prefix + "attn_q.weight", out: pf.q, width: 2 * w.query},
		{name: prefix + "indexer.q_proj.weight", out: pf.idxQ, width: w.indexer},
	}
	return errors.Join(
		m.addQwen4Projections(p, pf.subIn, 0, c.HiddenSize, rows, false, keys...),
		p.AddRMSNormHeadsBatchAt(pf.k, 0, weight("attn_k_norm.weight"), pf.k, 0, rows, c.KVHeadCount, dim, dim, eps),
		p.AddRoPEBatchAt(pf.k, 0, int(rows), int(c.KVHeadCount), int(dim), int(dim), int(rot), base, w.kv),
		p.AddKVWriteBatchPagedFormatAt(pf.k, 0, pf.v, 0, m.poolK[layer], m.poolV[layer], s.tableBuf, w.kv, rows, int64(capacity), m.blockSize, m.kvType),
		p.AddQSAIndexerWrite(hip.QSAIndexerWriteArgs{
			RawK: pf.idxK, Norm: weight("indexer.k_norm.weight"), Tail: s.idxTail[layer], Pool: m.poolIdx[layer],
			Table: s.tableBuf, Dim: idxDim, RotDim: rot, Rows: rows, Epsilon: eps, RoPEBase: base, Paging: index,
		}),
	)
}

func (m *Qwen4Model) addQwen4PrefillQSAQueries(p *hip.Plan, s *Qwen4Session, layer int, prefix string, ratio, rows int64) error {
	pf, c, w := &m.prefill, m.config, m.width
	weight := func(name string) *hip.Buffer { return m.weights[prefix+name].buf }
	main := hip.QSAPaging{
		BlockSize: uint32(m.blockSize), Capacity: uint32(s.tableBlocks * m.blockSize),
		Ratio: ratio, DType: m.kvType,
	}
	index := main
	index.DType = m.idxType
	dim, idxDim, rot := c.HeadDim, c.IndexerHeadDim, c.RoPEDim
	eps, base := float32(c.RMSNormEps), float32(c.RoPEFreqBase)
	budget := c.IndexerTopK / ratio
	strip := qwen4QSAPrefillStripRows(rows, int64(s.capacity), int64(main.Capacity),
		ratio, c.IndexerTopK, m.qsaWideScoreShape(), pf.idxScores.Bytes())
	copySelection := func() error {
		if layer >= len(s.qsaSelTrace) || s.qsaSelTrace[layer] == nil {
			return nil
		}
		return p.AddCopy(s.qsaSelTrace[layer], pf.idxSel, budget*rows)
	}
	return errors.Join(
		p.AddRMSNormHeadsBatchAt(pf.q, 0, weight("attn_q_norm.weight"), pf.q, 0, rows, c.HeadCount, dim, 2*dim, eps),
		p.AddRoPEBatchOffsetAt(pf.q, 0, int(rows), int(c.HeadCount), int(2*dim), int(dim), int(rot), base, 2*w.query, 0),
		p.AddRMSNormHeadsBatchAt(pf.idxQ, 0, weight("indexer.q_norm.weight"), pf.idxQ, 0, rows, c.IndexerHeadCount, idxDim, idxDim, eps),
		p.AddRoPEBatchOffsetAt(pf.idxQ, 0, int(rows), int(c.IndexerHeadCount), int(idxDim), int(idxDim), int(rot), base, w.indexer, 0),
		p.AddQSASelect(hip.QSASelectArgs{
			Query: pf.idxQ, Pool: m.poolIdx[layer], Table: s.tableBuf, Selected: pf.idxSel, Scratch: pf.idxScores,
			Heads: c.IndexerHeadCount, Dim: idxDim, Budget: budget, Rows: rows, StripRows: uint32(strip), Paging: index,
		}),
		p.AddQSAAttention(hip.QSAAttentionArgs{
			Query: pf.q, KeyPool: m.poolK[layer], ValuePool: m.poolV[layer], Output: pf.attn, Table: s.tableBuf,
			Selected: pf.idxSel, KVHeads: c.KVHeadCount, Heads: c.HeadCount, Dim: dim,
			Budget: budget, Rows: rows, Scale: float32(1 / math.Sqrt(float64(dim))), Paging: main,
			// The sparse WMMA tile drifts from the scalar arithmetic, so only
			// the fast tier takes it; tier 1 keeps the bitwise reference.
			Fast: m.fastPrefill(rows),
			// The packed four-query tile is the measured sparse schedule; the
			// single-row tile stays as the fallback and the A/B arm.
			SingleRow: m.opts.DisableQSAPacked,
		}),
		m.addQwen4Projections(p, pf.attn, 0, w.query, rows, false,
			qwen4Projection{name: prefix + "attn_output.weight", out: pf.subOut, width: c.HiddenSize}),
		copySelection(),
	)
}

// qwen4MoEVerifySelectedMaxRows bounds the row count where the small-batch
// speculative verify takes the selected-expert kernels instead of the grouped
// work-tile route. The selected route reads rows*used expert slices, so it is
// only measured up to the verify row block.
const qwen4MoEVerifySelectedMaxRows = 8

// qwen4SharedQuantizesSubIn reports whether the shared expert gate/up pair
// quantizes subIn into the default xQ8 scratch. The routed experts can then
// reuse that staging instead of running a second quantization pass.
func (m *Qwen4Model) qwen4SharedQuantizesSubIn(rows, hidden, shared int64, gate, up tensor.DType) bool {
	return m.selectQwen4PrefillPath(gate, rows, hidden, shared) == hip.PrefillMMQ ||
		m.selectQwen4PrefillPath(up, rows, hidden, shared) == hip.PrefillMMQ
}

// qwen4MoEF16Available reports whether this model may use the F16 routed-expert
// prefill route at all: the route is gfx1151-only and has an explicit opt-out.
func (m *Qwen4Model) qwen4MoEF16Available() bool {
	arch, _, _ := strings.Cut(m.DeviceArchitecture(), ":")
	return !m.opts.DisableMoEPrefillF16 && arch == "gfx1151"
}

// qwen4MoEF16Eligible reports whether one layer's routed experts take the F16
// WMMA route. Both the gate/up and down matrices must be dtypes the route
// decodes, because the gate/up kernel writes the F16 SwiGLU tile the down
// kernel consumes; a layer with an IQ codebook on either side keeps the int8
// route end to end.
func (m *Qwen4Model) qwen4MoEF16Eligible(gate, down tensor.DType, rows, used, experts, hidden, ffn int64) bool {
	if !m.qwen4MoEF16Available() || rows < hip.MoEF16MinRows ||
		used <= 0 || used > experts || hidden <= 0 || ffn <= 0 {
		return false
	}
	return hip.MoEF16DType(gate) && hip.MoEF16DType(down) &&
		hidden%hip.MoEF16MinK() == 0 && ffn%hip.MoEF16MinK() == 0
}

// selectQwen4MoEPaths returns the routed-expert gate/up and down paths for one
// chunk. The benchmark-only route override is explicit: an unsupported dtype
// or shape is an error, not a fallback. When Auto is selected the measured
// dispatch keeps ForceMoEQ8/ForceMoEF32Grouped available, and the qwen4
// planner applies its measured assignment tile to the int8 WMMA route.
func (m *Qwen4Model) selectQwen4MoEPaths(gate, down tensor.DType, rows, used, experts, hidden, ffn int64) (hip.MoEPrefillPath, int64, hip.MoEPrefillPath, int64, error) {
	var gatePath, downPath hip.MoEPrefillPath
	var gateTile, downTile int64
	if route := m.opts.PrefillExpertRoute; route != hip.MoEPrefillRouteAuto {
		var err error
		gatePath, gateTile, err = hip.SelectMoEPrefillPathForced(route, gate, rows, used, experts, hidden, ffn)
		if err != nil {
			return 0, 0, 0, 0, fmt.Errorf("gate expert route: %w", err)
		}
		downPath, downTile, err = hip.SelectMoEPrefillPathForced(route, down, rows, used, experts, ffn, hidden)
		if err != nil {
			return 0, 0, 0, 0, fmt.Errorf("down expert route: %w", err)
		}
	} else if m.qwen4MoEF16Eligible(gate, down, rows, used, experts, hidden, ffn) {
		gatePath, gateTile = hip.MoEPrefillF16, hip.MoEF16Tile
		downPath, downTile = hip.MoEPrefillF16, hip.MoEF16Tile
	} else {
		gatePath, gateTile = hip.SelectMoEPrefillPath(gate, rows, used, experts, hidden, ffn, m.opts.ForceMoEQ8)
		downPath, downTile = hip.SelectMoEPrefillPath(down, rows, used, experts, ffn, hidden, m.opts.ForceMoEQ8)
	}
	if gatePath == hip.MoEPrefillMMQ {
		gateTile = qwen4MoEPrefillTile(rows)
	}
	if downPath == hip.MoEPrefillMMQ {
		downTile = qwen4MoEPrefillTile(rows)
	}
	return gatePath, gateTile, downPath, downTile, nil
}

// addQwen4PrefillMoE submits one layer's routed and shared experts. fusedCombine
// reports that the caller fuses the weighted reduce into the hyper-connection
// combine, so this function leaves the expert rows in pf.moeOut and returns
// whether they were written as F16.
func (m *Qwen4Model) addQwen4PrefillMoE(p *hip.Plan, a *qwen4Activations, layer int, prefix string, rows int64, mode prefillOutput, fusedCombine bool) (bool, error) {
	pf, c := &m.prefill, m.config
	// The fused route replaces this function's reduce, so every early return
	// that does not produce the grouped expert rows in pf.moeOut has to fail
	// instead of dropping the residual update.
	if fusedCombine && (rows == 1 || m.moeDiag.isDumpLayer(layer) ||
		(mode == prefillAllLogits && m.opts.MoEVerifySelected &&
			rows <= qwen4MoEVerifySelectedMaxRows)) {
		return false, fmt.Errorf("gpu: %s fused reduce/combine needs the grouped expert route", prefix)
	}
	if rows == 1 {
		return false, m.addQwen4MoE(p, a, prefix)
	}
	if mode == prefillAllLogits && m.opts.MoEVerifySelected &&
		rows <= qwen4MoEVerifySelectedMaxRows {
		return false, m.addQwen4VerifyMoESelected(p, a, prefix, rows)
	}
	h, f, e, u := c.HiddenSize, c.ExpertFFNSize, c.ExpertCount, c.ExpertUsedCount
	router := m.weights[prefix+"ffn_gate_inp.weight"]
	var err error
	// An FP16-staged GEMM tile can flip near-tie expert selections, but the
	// measured router kernel is FP32 and keeps one ascending-K accumulator
	// per output. Submissions of at least 64 rows take the tiled kernel; its
	// final partial 64-row block pads with zeros, so a chunk does not need a
	// multiple of 64 rows. Shorter tails keep the row-blocked FP32 GEMV.
	if m.fastPrefill(rows) && rows >= 64 && rows <= int64(maxPrefillChunk) {
		if err := p.AddGemmPathAt(router.buf, 0, pf.subIn, 0, pf.moeLogits, 0,
			h, e, rows, router.dtype, hip.GemmAuto); err != nil {
			return false, err
		}
	} else {
		for i := int64(0); i < rows; i += hip.MaxLMHeadRows {
			n := min(int64(hip.MaxLMHeadRows), rows-i)
			if err := p.AddGemvBatchAt(router.buf, 0, pf.subIn, uint64(i*h)*4, pf.moeLogits, uint64(i*e)*4,
				h, e, n, router.dtype); err != nil {
				return false, err
			}
		}
	}
	if err != nil {
		return false, err
	}
	if pf.moeTiles != nil {
		err = p.AddMoERouteCompactTiles(pf.moeLogits, pf.moeIDs, pf.moeWeights, pf.moeCounts, pf.moeAssignRows,
			pf.moeAssignSlots, pf.moeAssignWeights, pf.moeOffsets, pf.moeTiles, rows, e, u)
	} else {
		err = p.AddMoERouteCompact(pf.moeLogits, pf.moeIDs, pf.moeWeights, pf.moeCounts, pf.moeAssignRows,
			pf.moeAssignSlots, pf.moeAssignWeights, pf.moeOffsets, rows, e, u)
	}
	if err != nil {
		return false, err
	}
	if m.moeDiag != nil && m.moeDiag.countsDst != nil {
		if err := p.AddCopyAt(m.moeDiag.countsDst, uint64(layer)*uint64(e)*4, pf.moeCounts, 0, e); err != nil {
			return false, err
		}
	}
	gate := m.weights[prefix+"ffn_gate_exps.weight"]
	up := m.weights[prefix+"ffn_up_exps.weight"]
	down := m.weights[prefix+"ffn_down_exps.weight"]
	gatePath, gateTile, downPath, downTile, err := m.selectQwen4MoEPaths(
		gate.dtype, down.dtype, rows, u, e, h, f)
	if err != nil {
		return false, fmt.Errorf("gpu: %s expert route: %w", prefix, err)
	}
	// qwen4exp concentrates most of its 8-of-256 assignments in a few experts:
	// at 512 rows 168 experts are empty, 22 hold at least 64 assignments, and
	// the largest holds 460. The 256-expert table inherited from qwen3.6 uses
	// J=32 there, which re-decodes the hot experts' weights. Use the measured
	// qwen4 rows per tile instead.
	counts, rr, ss, offsets, tiles := pf.moeCounts, pf.moeAssignRows, pf.moeAssignSlots, pf.moeOffsets, pf.moeTiles
	if m.opts.DisableMoETiles {
		tiles = nil
	}
	path := gatePath
	if gatePath != downPath || mode == prefillAllLogits || m.opts.ForceMoEF32Grouped ||
		!m.fastPrefill(rows) {
		path = hip.MoEPrefillF32Grouped
	}
	// The typed grouped kernels decode the same digits as the grouped kernels
	// and are bitwise equal to them at every row count, so tier 1 takes them
	// wherever the grouped route is selected. Options.ForceMoEF32Grouped keeps
	// the untyped kernels for A/B measurement.
	useWS := path == hip.MoEPrefillF32Grouped && !m.opts.ForceMoEF32Grouped &&
		!m.fastPrefill(rows)
	dumpThis := m.moeDiag.isDumpLayer(layer)
	if dumpThis && path == hip.MoEPrefillF16 {
		// The diagnostic dump records the FP32 gate/up and Q8_1 SwiGLU tensors,
		// which the F16 route does not materialize. Keep the measured int8 route
		// for the dump layer so the snapshot stays complete.
		path = hip.MoEPrefillMMQ
		gateTile = qwen4MoEPrefillTile(rows)
		downTile = qwen4MoEPrefillTile(rows)
	}
	q8 := path != hip.MoEPrefillF32Grouped && path != hip.MoEPrefillF16
	expertF16 := false
	// Gate-tested on all 10 fixed prompt lengths: BF16 moeOut regresses L=73
	// greedy parity (27/64 vs 64/64), so production retains coalesced FP32
	// moeOut while keeping the tested YUUKA_OP_FLAG_MOE_OUT_BF16 ABI path.
	// Run the shared expert before routed MoE so moe_gate_up -> moe_down ->
	// fused moe_reduce_add execute back-to-back while pf.moeQ8 and pf.moeOut
	// stay resident in the 32 MiB MALL.
	// The shared gate/up pair quantizes subIn for its own MMQ. The shared down
	// projection uses a separate Q8 scratch, so that staging survives for the
	// routed experts and the second quantization pass can be skipped.
	subInQ8Ready := false
	if !dumpThis {
		shared := c.SharedFFNSize
		shGate := m.weights[prefix+"ffn_gate_shexp.weight"]
		shUp := m.weights[prefix+"ffn_up_shexp.weight"]
		if m.fastPrefill(rows) && !m.opts.NoPairFusion && shGate.dtype == shUp.dtype &&
			m.selectQwen4PrefillPath(shGate.dtype, rows, h, shared) == hip.PrefillWMMA {
			err = p.AddGemmSwigluAt(shGate.buf, 0, shUp.buf, 0, pf.subIn, 0, pf.sharedGate, 0, h, shared, rows, shGate.dtype)
		} else {
			subInQ8Ready = m.qwen4SharedQuantizesSubIn(rows, h, shared, shGate.dtype, shUp.dtype)
			err = errors.Join(
				m.addQwen4Projections(p, pf.subIn, 0, h, rows, false,
					qwen4Projection{name: prefix + "ffn_gate_shexp.weight", out: pf.sharedGate, width: shared},
					qwen4Projection{name: prefix + "ffn_up_shexp.weight", out: pf.sharedUp, width: shared}),
				p.AddSiluMul(pf.sharedGate, pf.sharedUp, pf.sharedGate, rows*shared),
			)
		}
		if err != nil {
			return false, err
		}
		if err := m.addQwen4ProjectionsQ8(p, pf.sharedGate, 0, shared, rows, pf.sharedQ8, pf.sharedDS, false,
			qwen4Projection{name: prefix + "ffn_down_shexp.weight", out: pf.sharedOut, width: h}); err != nil {
			return false, err
		}
	}
	if path == hip.MoEPrefillF16 {
		// The gate/up kernel consumes an F16 copy of subIn and writes the F16
		// SwiGLU tile the down kernel reads, so the layer skips the standalone
		// Q8_1 quantization pass entirely.
		if pf.moeF16 == nil || pf.xF16 == nil || offsets == nil {
			return false, fmt.Errorf("gpu: %s F16 expert route is missing its staging buffers", prefix)
		}
		// Options.MoEF16ReferenceRoute keeps the LDS weight-block kernels for the
		// Phase 1 A/B measurement; production sessions leave it false.
		var expertFlags uint32
		if m.opts.MoEF16ReferenceRoute {
			expertFlags = hip.MoEF16FlagReference
		}
		// Options.PrefillMoEOutF16 rounds the down rows to F16 for the fused
		// reduce; it is only reachable when the caller fuses that reduce.
		expertF16 = fusedCombine && m.opts.PrefillMoEOutF16
		// Only the down kernel accepts the F16 output flag; the gate/up kernel
		// writes its own F16 SwiGLU tile unconditionally.
		downFlags := expertFlags
		if expertF16 {
			downFlags |= hip.MoEF16FlagOutF16
		}
		if err := errors.Join(
			p.AddCastF16At(pf.subIn, 0, pf.xF16, 0, rows*h),
			p.AddMoEGateUpF16(pf.xF16, gate.buf, up.buf, counts, rr, pf.moeF16,
				offsets, h, f, rows, e, u, gate.dtype, expertFlags),
			p.AddMoEDownF16(pf.moeF16, down.buf, counts, rr, ss, pf.moeOut,
				offsets, f, h, rows, e, u, down.dtype, downFlags),
		); err != nil {
			return false, err
		}
	} else if q8 {
		if !subInQ8Ready {
			if err := p.AddQuantizeQ8_1At(pf.subIn, 0, pf.xQ8, pf.xDS, h, rows); err != nil {
				return false, err
			}
		}
		// Keep intermediate Q8 and split gate/up outputs in compact expert
		// assignment order so down reads them sequentially with zero gather.
		var compactFlag uint32
		if path == hip.MoEPrefillMMQ && offsets != nil {
			compactFlag = hip.MoEFlagCompactAct
		}
		// Fused K=128 gate/up + SwiGLU + Q8_1 avoids intermediate FP32 writes
		// and standalone quantization across IQ2_S, IQ3_XXS, IQ3_S, and IQ4_XS.
		fuseGateUp := gateTile == 16 || gateTile == 32
		if path == hip.MoEPrefillMMQ && fuseGateUp {
			if tiles != nil {
				err = p.AddMoEGateUpSwiGLUQ8MMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
					pf.moeQ8, pf.moeDS, offsets, tiles, h, f, rows, e, u, gateTile, gate.dtype, compactFlag)
			} else {
				err = p.AddMoEGateUpSwiGLUQ8MMQCompact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
					pf.moeQ8, pf.moeDS, offsets, h, f, rows, e, u, gateTile, gate.dtype)
				compactFlag = 0
			}
			if err != nil {
				return false, err
			}
			if dumpThis {
				// Populate pre-quantization FP32 SwiGLU activations in pf.moeGate
				// without disturbing the production Q8 tensors in pf.moeQ8/pf.moeDS.
				if tiles != nil {
					err = p.AddMoEGateUpMMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, tiles, h, f, rows, e, u, gateTile, gate.dtype, compactFlag)
				} else {
					err = p.AddMoEGateUpMMQCompact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gateTile, gate.dtype)
				}
				if err != nil {
					return false, err
				}
				if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
					return false, err
				}
			}
		} else {
			if path == hip.MoEPrefillMMQ {
				if tiles != nil {
					err = p.AddMoEGateUpMMQCompactTilesFlags(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, tiles, h, f, rows, e, u, gateTile, gate.dtype, compactFlag)
				} else {
					err = p.AddMoEGateUpMMQCompact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
						pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gateTile, gate.dtype)
					compactFlag = 0
				}
			} else {
				err = p.AddMoEGateUpQ8Compact(pf.xQ8, pf.xDS, gate.buf, up.buf, counts, rr, ss,
					pf.moeGate, pf.moeUp, offsets, h, f, rows, e, u, gate.dtype)
			}
			if err != nil {
				return false, err
			}
			if err := p.AddSiluMulQuantQ8_1At(pf.moeGate, 0, pf.moeUp, 0, pf.moeQ8, 0, pf.moeDS, 0, f, rows*u); err != nil {
				return false, err
			}
			if dumpThis {
				if err := p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f); err != nil {
					return false, err
				}
			}
		}
		if path == hip.MoEPrefillMMQ {
			if tiles != nil {
				err = p.AddMoEDownMMQCompactTilesFlags(pf.moeQ8, pf.moeDS, down.buf, counts, rr, ss, pf.moeOut, offsets, tiles,
					f, h, rows, e, u, downTile, down.dtype, compactFlag)
			} else {
				err = p.AddMoEDownMMQCompact(pf.moeQ8, pf.moeDS, down.buf, counts, rr, ss, pf.moeOut, offsets,
					f, h, rows, e, u, downTile, down.dtype)
			}
		} else {
			err = p.AddMoEDownQ8Compact(pf.moeQ8, pf.moeDS, down.buf, counts, rr, ss, pf.moeOut, offsets,
				f, h, rows, e, u, down.dtype)
		}
	} else if useWS {
		err = errors.Join(
			p.AddMoEGateUpGroupedWSCompact(pf.subIn, gate.buf, up.buf, counts, rr, ss, pf.moeGate,
				pf.moeUp, offsets, h, f, rows, e, u, gate.dtype),
			p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f),
			p.AddMoEDownGroupedWSCompact(pf.moeGate, down.buf, counts, rr, ss, pf.moeOut, offsets, f, h, rows, e, u, down.dtype),
		)
	} else {
		err = errors.Join(
			p.AddMoEGateUpGroupedCompact(pf.subIn, gate.buf, up.buf, counts, rr, ss, pf.moeGate,
				pf.moeUp, offsets, h, f, rows, e, u, gate.dtype),
			p.AddSiluMul(pf.moeGate, pf.moeUp, pf.moeGate, rows*u*f),
			p.AddMoEDownGroupedCompact(pf.moeGate, down.buf, counts, rr, ss, pf.moeOut, offsets, f, h, rows, e, u, down.dtype),
		)
	}
	if err != nil || dumpThis {
		return false, err
	}
	if fusedCombine {
		return expertF16, nil
	}
	gateVec := m.weights[prefix+"ffn_gate_inp_shexp.weight"]
	return false, p.AddMoEReduceSharedAddMode(pf.subOut, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.buf, pf.subIn, h, rows, u, true, gateVec.dtype, 0)
}

// addQwen4VerifyMoESelected builds one speculative-verify routed-expert layer
// with the selected-expert kernels. The binned router writes row-major ids and
// weights, which the selected gate/up, down, and reduce ops already consume for
// rows greater than one. This route reads every selected slot instead of the
// grouped union; it is an A/B alternative to the grouped work-tile route.
func (m *Qwen4Model) addQwen4VerifyMoESelected(p *hip.Plan, a *qwen4Activations, prefix string, rows int64) error {
	pf, c := &m.prefill, m.config
	h, f, e, u := c.HiddenSize, c.ExpertFFNSize, c.ExpertCount, c.ExpertUsedCount
	router := m.weights[prefix+"ffn_gate_inp.weight"]
	for i := int64(0); i < rows; i += hip.MaxLMHeadRows {
		n := min(int64(hip.MaxLMHeadRows), rows-i)
		if err := p.AddGemvBatchAt(router.buf, 0, pf.subIn, uint64(i*h)*4, pf.moeLogits,
			uint64(i*e)*4, h, e, n, router.dtype); err != nil {
			return err
		}
	}
	if err := p.AddMoERouteCompact(pf.moeLogits, pf.moeIDs, pf.moeWeights, pf.moeCounts,
		pf.moeAssignRows, pf.moeAssignSlots, pf.moeAssignWeights, pf.moeOffsets, rows, e, u); err != nil {
		return err
	}
	gate := m.weights[prefix+"ffn_gate_exps.weight"]
	up := m.weights[prefix+"ffn_up_exps.weight"]
	down := m.weights[prefix+"ffn_down_exps.weight"]
	if err := p.AddMoEGateUpSelected(pf.subIn, pf.moeIDs, gate.buf, up.buf, pf.moeGate,
		h, f, rows, u, e, gate.dtype); err != nil {
		return err
	}
	if err := p.AddMoEDownSelected(pf.moeGate, pf.moeIDs, down.buf, pf.moeOut,
		f, h, rows, u, e, down.dtype); err != nil {
		return err
	}
	shared := c.SharedFFNSize
	if err := errors.Join(
		m.addQwen4Projections(p, pf.subIn, 0, h, rows, false,
			qwen4Projection{name: prefix + "ffn_gate_shexp.weight", out: pf.sharedGate, width: shared},
			qwen4Projection{name: prefix + "ffn_up_shexp.weight", out: pf.sharedUp, width: shared}),
		p.AddSiluMul(pf.sharedGate, pf.sharedUp, pf.sharedGate, rows*shared),
	); err != nil {
		return err
	}
	if err := m.addQwen4Projections(p, pf.sharedGate, 0, shared, rows, false,
		qwen4Projection{name: prefix + "ffn_down_shexp.weight", out: pf.sharedOut, width: h}); err != nil {
		return err
	}
	gateVec := m.weights[prefix+"ffn_gate_inp_shexp.weight"]
	return p.AddMoEReduceSharedAddMode(pf.subOut, pf.moeOut, pf.moeWeights, pf.sharedOut,
		gateVec.buf, pf.subIn, h, rows, u, true, gateVec.dtype, 0)
}
