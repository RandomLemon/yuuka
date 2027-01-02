//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/model/tensorname"

	"errors"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/engine/gpu/route"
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
	// attn, when non-nil, fuses the QSA attention projection epilogue (head
	// norm/RoPE and/or paged KV store) into this projection's wide F16 tile.
	attn *qwen4AttnProj
}

// qwen4AttnProj carries the extra operands of a fused QSA attention projection
// epilogue. mode selects the query/indexer query norm+RoPE store, the key
// norm+RoPE+paged store, or the value paged store.
type qwen4AttnProj struct {
	mode                        hip.AttentionProjectionMode
	normWeight                  *hip.Buffer
	table                       *hip.Buffer
	headDim, headStride, rotDim int64
	eps, ropeBase               float32
	blockSize                   int
	capacity                    int64
	poolDType                   tensor.DType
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
// gdnPreparedMinRows is the row threshold for the prepared GDN prefill path.
const gdnPreparedMinRows = 2

func (m *Qwen4Model) fastPrefill(rows int64) bool {
	return m.opts.PrefillFastNumerics && rows >= qwen4FastPrefillMinRows
}

// fastTailPrefill reports whether one final-tail plan takes the lower-row fast
// routes. The fast route serves standalone plans from 128 rows; a final tail
// of 16..127 rows that follows a fast chunk in the same session may use the
// lower-row quantized dense, grouped-MoE, recurrent, and QSA routes without
// enabling the wide F16 dense/MoE or fused hyper-connection forms that have a
// 128-row floor. PrefillFastNumerics off and DisablePrefillTailFast keep tier
// 1, and a standalone short prompt never sets prefillTailLogit.
func (m *Qwen4Model) fastTailAllowed(rows int64) bool {
	return m.opts.PrefillFastNumerics && !m.opts.Tuning.Prefill.DisableTailFast &&
		m.prefillRows >= qwen4FastPrefillMinRows &&
		rows >= qwen4FastTailMinRows && rows < qwen4FastPrefillMinRows
}

func (m *Qwen4Model) fastTailPrefill(bc *qwen4PlanBuildContext, rows int64) bool {
	return bc.Mode == prefillTailLogit && m.fastTailAllowed(rows)
}

// fastTailRows reports whether a final chunk of rows rows at the session's
// current position takes the prefillTailLogit route. The position floor keeps
// a standalone short prompt on tier 1 while allowing a final tail after an
// earlier fast chunk and a prefix-cache-resumed session whose cached prefix is
// at least the fast row floor.
func (m *Qwen4Model) fastTailRows(rows int64, position int) bool {
	return m.fastTailAllowed(rows) && position >= qwen4FastPrefillMinRows
}

// fastPrefillOrTail reports whether the current plan may take the fast route
// selection: either the normal >=128-row fast route or the lower-row fast
// tail. Callers with their own 128-row kernel floor must keep using
// fastPrefill.
func (m *Qwen4Model) fastPrefillOrTail(bc *qwen4PlanBuildContext, rows int64) bool {
	return m.fastPrefill(rows) || m.fastTailPrefill(bc, rows)
}

// qwen4QSAVariant selects the fast-tier 8:1 F16 QSA route. The production
// route software-pipelines the dense and sparse packed tiles and splits
// pre-budget rows of a window that crosses the selection budget into the dense
// tile; QSAPipeUnsplit keeps the P5.3 whole-window choice for A/B measurement
// and QSALegacy keeps the pre-P5.3 dense WMMA route and four-query sparse tile.
func qwen4QSAVariant(legacyPipeline, disableDenseSplit bool) hip.QSAVariant {
	if legacyPipeline {
		return hip.QSALegacy
	}
	if disableDenseSplit {
		return hip.QSAPipeUnsplit
	}
	return hip.QSADefault
}

// qwen4GDNVariant selects the fast-prefill recurrent route: the default runs
// the fused per-value-head row-split kernel, while the opt-out keeps the
// prepared split-register route for A/B measurement.
func qwen4GDNVariant(disable bool) hip.GDNVariant {
	if disable {
		return hip.GDNDefault
	}
	return hip.GDNRowSplit
}

// qwen4PrefillGDNRowSplitEligible reports whether one recurrent layer on the
// qwen4exp fast gfx1151 route uses the fused row-split kernel. The kernel
// keeps the prepared route's arithmetic bit for bit; the option and the
// LegacyDeltaNet reference switch keep the existing route reachable.
func (m *Qwen4Model) qwen4PrefillGDNRowSplitEligible(bc *qwen4PlanBuildContext, rows int64) bool {
	c := m.config
	return qwen4GDNVariant(m.opts.Tuning.Prefill.DisableGDNRowSplit) == hip.GDNRowSplit &&
		m.device != nil && m.fastPrefillOrTail(bc, rows) && !m.opts.LegacyDeltaNet &&
		c.SSMStateSize == 128 && core.IsMeasuredTarget(m.DeviceArchitecture())
}

// verifyStreamingRows reports whether the plan currently being built is an
// all-logits verification block of two or more rows and the packed-span verify
// route is enabled. The fast prefill row floor does not apply to it: a
// speculative verify block has only maxSpecDraft rows, and its projections
// still share each packed weight span across the verify rows.
func (m *Qwen4Model) verifyStreamingRows(bc *qwen4PlanBuildContext, rows int64) bool {
	return m.opts.PrefillFastNumerics && !m.opts.Tuning.Prefill.DisableVerifyStreaming && bc.Mode ==
		prefillAllLogits && rows >= 2 && rows <= maxSpecDraft
}

// qwen4MoEPrefillTile returns the routed-expert assignment tile for one
// qwen4exp chunk. The fast route submits at most 2048 rows, so every chunk of
// at least 512 rows uses the 64-assignment tile; the 256-row sweep cell keeps
// 32 and shorter tails keep 16. The GSQ codebook sweep measured the same
// ordering for the IQ codebooks at 128, 256, 512, and 2048 rows; IQ pairs with
// an int8 alternative select the F16 WMMA route from 512 rows (see
// hip.MoEF16AutoEligible).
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
// (Qwen4ExpOptions.PrefillFastNumerics above qwen4FastPrefillMinRows) takes the
// quantized multi-row routes, which are faster but only meet the
// diverse-criteria gate.
func (m *Qwen4Model) selectQwen4PrefillPath(bc *qwen4PlanBuildContext, dtype tensor.DType, rows, nIn, nOut int64) route.PrefillPath {
	// Small batches keep the decode activation precision for all-row
	// verification. The dedicated verify route serves every dense projection
	// shape with the packed-span multi-row streaming matvec instead of letting
	// narrow outputs fall through to the scalar batched GEMV.
	if m.verifyStreamingRows(bc, rows) && route.SelectVerifyStreamingPath(dtype, rows, nIn, nOut) {
		return route.PrefillStreaming
	}
	if rows <= route.MaxLMHeadRows {
		if route.SelectLMHeadPath(dtype, rows, nIn, nOut) {
			return route.PrefillStreaming
		}
		return route.PrefillBatchedGemv
	}
	if !m.fastPrefillOrTail(bc, rows) {
		if route.SelectLMHeadWSPath(dtype, rows, nIn, nOut) && !m.opts.Tuning.Prefill.DisableDenseMultiRow {
			return route.PrefillStreamingWS
		}
		return route.PrefillBatchedGemv
	}
	if m.qwen4DenseF16Eligible(dtype, rows, nIn, nOut) {
		return route.PrefillF16
	}
	// The dtype sub-table lives in the shared quantization descriptor; the
	// qwen4 fast selector adds the model-specific shape rule on top.
	trait := route.DTypeTraits(dtype)
	switch {
	case dtype == tensor.BF16:
		if nOut < 64 {
			return route.PrefillTile
		}
		if rows >= 32 {
			return route.PrefillBLAS
		}
	case trait.Int8Digits && trait.Decode == route.DecodeIQ4:
		if nIn%trait.MMQKAlign == 0 && nOut >= 64 && rows >= 64 {
			return route.PrefillMMQ
		}
	case trait.Int8Digits && trait.Decode == route.DecodeQ8:
		// The Q8_0 int8 tile fills a 128-channel block and the direct layout
		// serves every 128-aligned shape from 64 rows. Narrower outputs keep the
		// FP16 WMMA route, which is the only other Q8_0 form.
		if rows >= 64 && nIn%trait.MMQKAlign == 0 && nOut%trait.MMQNAlign == 0 {
			return route.PrefillMMQ
		}
	}
	return route.SelectPrefillPath(dtype, rows, nIn, nOut)
}

// qwen4DenseF16ShapeEligible delegates the measured wide F16 dense shape table
// to the shared route policy using the real device architecture. The table is
// keyed by device, dtype, shape, and row bucket; an unmeasured cell falls back
// to the portable prefill selector.
func qwen4DenseF16ShapeEligible(device string, dtype tensor.DType, rows, nIn, nOut int64) bool {
	return route.DenseF16ShapeEligible(core.BaseArch(device), dtype, rows, nIn, nOut)
}

// qwen4DenseF16Available reports whether this model may select the wide F16
// dense route at all: gfx1151, the fast prefill route, and the explicit opt-out.
func (m *Qwen4Model) qwen4DenseF16Available() bool {
	if m.device == nil || m.opts.Tuning.Prefill.DisableDenseF16 || !m.opts.PrefillFastNumerics {
		return false
	}
	return core.IsMeasuredTarget(m.DeviceArchitecture())
}

// qwen4DenseChannelTile returns the wide F16 dense channel tile override. The
// zero default lets the kernel pick 256 channels when the output width is
// 256-aligned and the 128-channel reference tile otherwise.
func (m *Qwen4Model) qwen4DenseChannelTile() uint32 {
	return uint32(m.opts.Tuning.Prefill.DenseTile)
}

// qwen4DenseThreads returns the wide F16 dense wave-layout override.
func (m *Qwen4Model) qwen4DenseThreads() uint32 {
	return uint32(m.opts.Tuning.Prefill.DenseThreads)
}

// qwen4DenseVariant returns the wide F16 dense kernel variant. The production
// route uses the register-prefetched kernel; DisablePrefillDensePrefetch keeps
// the pre-P5.1 form for A/B measurement.
func (m *Qwen4Model) qwen4DenseVariant() hip.GemmF16Variant {
	if m.opts.Tuning.Prefill.DisableDensePrefetch {
		return hip.GemmF16Legacy
	}
	return hip.GemmF16Default
}

// qwen4DenseF16Eligible reports whether a dense projection takes the wide F16
// WMMA route. A model without an open device (the plan-selection unit tests)
// never selects it.
func (m *Qwen4Model) qwen4DenseF16Eligible(dtype tensor.DType, rows, nIn, nOut int64) bool {
	if !m.qwen4DenseF16Available() || !m.fastPrefill(rows) {
		return false
	}
	return qwen4DenseF16ShapeEligible(m.DeviceArchitecture(), dtype, rows, nIn, nOut)
}

// addQwen4Projections shares Q8_1 staging and BLAS casts for the same input.
// ready means the caller already quantized that exact input and row count.
func (m *Qwen4Model) addQwen4Projections(bc *qwen4PlanBuildContext, p *hip.Plan, x *hip.Buffer, off uint64, nIn, rows int64, ready bool, projections ...qwen4Projection) error {
	return m.addQwen4ProjectionsQ8(bc, p, x, off, nIn, rows, m.prefill.xQ8, m.prefill.xDS, ready, projections...)
}

// addQwen4ProjectionsQ8 is addQwen4Projections with an explicit Q8_1 staging
// pair. It exists for projections whose activation must stay quantized for a
// later consumer while the default xQ8 scratch is reused by another projection
// in between.
func (m *Qwen4Model) addQwen4ProjectionsQ8(bc *qwen4PlanBuildContext, p *hip.Plan, x *hip.Buffer, off uint64, nIn, rows int64,
	qs, ds *hip.Buffer, ready bool, projections ...qwen4Projection) error {
	pf := &m.prefill
	var castDType tensor.DType
	// The F16 cast is shared by every wide dense projection of this group. It
	// stays valid until another operation overwrites the scratch buffer, which
	// in this loop is only the rocBLAS BF16/F16 cast. Keying it on the group's
	// (x, off, rows, nIn) is enough because the whole group reads one span.
	f16Ready := false
	rowReady := ready
	var tiledReadyWidth int64
	for _, proj := range projections {
		if rows == 1 {
			if err := m.addDecodeMatvecAt(p, proj.name, x, off, proj.out, 0, nIn, proj.width); err != nil {
				return err
			}
			continue
		}
		w := m.prefillWeight(proj.name)
		nOut := proj.width
		path := m.selectQwen4PrefillPath(bc, w.dtype, rows, nIn, nOut)
		if proj.ssmConv != nil && proj.attn != nil {
			return fmt.Errorf("gpu: qwen4exp prefill projection %q: the SSM convolution and attention epilogues are mutually exclusive", proj.name)
		}
		if proj.ssmConv != nil && path != route.PrefillF16 {
			return fmt.Errorf("gpu: qwen4exp prefill projection %q: the fused SSM convolution needs the wide F16 route", proj.name)
		}
		if proj.attn != nil && path != route.PrefillF16 {
			return fmt.Errorf("gpu: qwen4exp prefill projection %q: the fused attention epilogue needs the wide F16 route", proj.name)
		}
		var err error
		switch path {
		case route.PrefillStreaming:
			err = p.AddLMHeadAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, rows, w.dtype)
		case route.PrefillStreamingWS:
			err = m.addQwen4ProjectionWS(p, proj, x, off, nIn, rows)
		case route.PrefillMMQ:
			useW8A8 := m.qwen4PrefillW8A8Available(bc, rows) && w.dtype == tensor.Q8_0 &&
				rows >= 64 && nIn%128 == 0 && nOut%128 == 0 &&
				qs != nil && ds != nil &&
				uint64(rows)*uint64(nIn/32)*8 <= ds.Bytes()
			if useW8A8 {
				tiledBytes, tiledErr := hip.Q8TiledLayoutBytes(rows, nIn)
				useW8A8 = tiledErr == nil && tiledBytes <= qs.Bytes()
			}
			decision, decisionErr := qwen4MMQDecision(w.dtype, nIn, nOut, rows,
				uint32(m.opts.Tuning.Prefill.MMQDirectTileJ), uint32(m.opts.Tuning.Prefill.MMQDirectSwizzle))
			if decisionErr != nil {
				return decisionErr
			}
			if useW8A8 {
				if tiledReadyWidth != nIn {
					if err := p.AddQuantizeQ8TiledAt(x, off, qs, ds, nIn, rows); err != nil {
						return err
					}
					tiledReadyWidth = nIn
					rowReady = false
				}
				err = p.AddGemmMmqTiledAt(w.buf, 0, qs, 0, proj.out, 0, nIn, nOut, rows, w.dtype, decision)
			} else {
				if !rowReady {
					if err := p.AddQuantizeQ8_1At(x, off, qs, ds, nIn, rows); err != nil {
						return err
					}
					rowReady = true
					tiledReadyWidth = 0
				}
				err = p.AddGemmMmqDecisionAt(w.buf, 0, qs, 0, ds, 0, proj.out, 0, nIn, nOut, rows, w.dtype, decision)
			}
		case route.PrefillF16:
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
			if proj.attn != nil {
				a := proj.attn
				err = p.AddGemmF16AttnAt(hip.AttentionProjectionArgs{
					Weight: w.buf, Activation: pf.xF16, Output: proj.out,
					NIn: nIn, NOut: nOut, Rows: rows, DType: w.dtype, Mode: a.mode,
					NormWeight: a.normWeight, Table: a.table,
					HeadDim: a.headDim, HeadStride: a.headStride, RotDim: a.rotDim,
					Epsilon: a.eps, RoPEBase: a.ropeBase,
					BlockSize: a.blockSize, Capacity: a.capacity, PoolDType: a.poolDType,
					Variant: m.qwen4DenseVariant(),
				})
			} else if proj.ssmConv != nil {
				err = p.AddGemmF16ActSSMConvAt(w.buf, 0, pf.xF16, 0, proj.out, 0,
					proj.ssmConv.raw, 0, proj.ssmConv.weights, 0, nIn, nOut, rows, w.dtype,
					m.qwen4DenseVariant())
			} else {
				tile, threads := m.qwen4ResolvedDenseTileThreads(nOut)
				err = p.AddGemmF16ActRasterAt(w.buf, 0, pf.xF16, 0, proj.out, 0, nIn, nOut, rows, w.dtype,
					tile, threads, m.qwen4DenseVariant(), m.opts.Tuning.Prefill.DisableDenseLargeRaster)
			}
		case route.PrefillBLAS:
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
		case route.PrefillTile:
			err = m.addGemmResolvedAt(p, w.buf, 0, x, off, proj.out, 0, nIn, nOut, rows, w.dtype, 0, 0)
		case route.PrefillWMMA:
			err = p.AddGemmPathAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, rows, w.dtype, route.GemmWMMA)
		default:
			if rows > route.MaxLMHeadRows {
				err = m.addQwen4ProjectionsBlocked(p, x, off, nIn, rows, route.MaxLMHeadRows, proj)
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
		w := m.prefillWeight(proj.name)
		nOut := proj.width
		for i := int64(0); i < rows; i += limit {
			n := min(limit, rows-i)
			xOff, outOff := off+uint64(i*nIn)*4, uint64(i*nOut)*4
			var err error
			if route.SelectLMHeadPath(w.dtype, n, nIn, nOut) {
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
	w := m.prefillWeight(proj.name)
	nOut := proj.width
	blocks := rows - rows%route.MaxLMHeadRows
	err := p.AddLMHeadWSAt(w.buf, 0, x, off, proj.out, 0, nIn, nOut, blocks, w.dtype)
	if err == nil && blocks < rows {
		rest := rows - blocks
		xOff, outOff := off+uint64(blocks*nIn)*4, uint64(blocks*nOut)*4
		if route.SelectLMHeadPath(w.dtype, rest, nIn, nOut) {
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

func (m *Qwen4Model) buildPrefillPlan(bc *qwen4PlanBuildContext, s *Qwen4Session) (_ *hip.Plan, err error) {
	rows, mode, slot := bc.Rows, bc.Mode, bc.Slot
	if rows <= 1 || rows > m.prefillRows || (mode == prefillAllLogits && rows > maxSpecDraft) {
		return nil, fmt.Errorf("gpu: invalid qwen4exp prefill plan rows %d", rows)
	}
	if mode == prefillTailLogit && !m.fastTailAllowed(int64(rows)) {
		return nil, fmt.Errorf("gpu: qwen4exp tail plan rows %d is outside the fast tail route", rows)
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
	emb := m.weights[tensorname.TokenEmbedding]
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
		prefix := tensorname.LayerPrefix(i)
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
				activeInject, err = m.addQwen4PrefillHCMixAfterUpdate(bc, p, prefix+tensorname.HCAttnPrefix, n, *pending,
					normReady, nil, !normReady)
			}
			pending = nil
		} else {
			if s.pleConv[i] != nil {
				if err := m.addQwen4PLE(bc, p, s.pleConv[i], a, prefix, n); err != nil {
					return nil, fmt.Errorf("gpu: %sPLE: %w", prefix, err)
				}
			}
			activeInject, err = m.addPrefillHCMix(bc, p, prefix+tensorname.HCAttnPrefix, n, normReady, activeInject, !normReady)
		}
		if err != nil {
			return nil, err
		}
		lastQSA := ratio > 0 && i == len(c.CompressRatios)-1 && s.pleConv[i] == nil &&
			!bc.Diag.isDumpLayer(i)
		cropped = lastQSA && (mode == prefillLastLogit || mode == prefillTailLogit) && !m.disableLastLayerCrop
		if ratio == 0 {
			err = m.addQwen4PrefillGDN(bc, p, s, i, prefix, n)
		} else if err = m.addQwen4PrefillQSAKeys(bc, p, s, i, prefix, ratio, n); err == nil {
			err = m.addQwen4PrefillQSAQueries(bc, p, s, i, prefix, ratio, n)
		}
		if err != nil {
			return nil, fmt.Errorf("gpu: %ssequence mixer: %w", prefix, err)
		}
		if cropped {
			// The final layer's FFN cannot change the logits of an earlier row,
			// so only the last row runs it. That row's attention still consumes
			// the batched queries and selected blocks of the whole chunk.
			p.MarkTail()
			if _, _, err := m.addQwen4PrefillFFN(bc, p, i, prefix, 1, uint64(n-1), "", "", activeInject, mode, false); err != nil {
				return nil, err
			}
			continue
		}
		if lastQSA && mode == prefillLastLogitFullFFN && m.config.MTPCompressRatio != 0 &&
			!m.disableLastLayerCrop {
			// The MTP prompt plan needs full-row last-layer hidden states for the
			// draft KV and the same cropped last-row arithmetic that plain
			// Prefill uses for its logits. Run the full block to populate
			// hNextnBatch, restore the last row's pre-FFN inputs, and replay the
			// final row through the single-row cropped branch so greedy token
			// selection matches plain prefill exactly.
			pf := &m.prefill
			if pf.mtpTailResidual == nil || pf.mtpTailSubOut == nil || pf.mtpTailInject == nil {
				return nil, fmt.Errorf("gpu: qwen4exp MTP prompt tail buffers are missing")
			}
			rowFloats := int64(m.width.hc)
			subOff := uint64(n-1) * uint64(c.HiddenSize) * 4
			injectOff := uint64(n-1) * uint64(c.HCCount) * 4
			if err := errors.Join(
				p.AddCopyAt(pf.mtpTailResidual, 0, pf.residual, lastRes, rowFloats),
				p.AddCopyAt(pf.mtpTailSubOut, 0, pf.subOut, subOff, int64(c.HiddenSize)),
				p.AddCopyAt(pf.mtpTailInject, 0, activeInject, injectOff, int64(c.HCCount)),
			); err != nil {
				return nil, fmt.Errorf("gpu: qwen4exp MTP prompt tail save: %w", err)
			}
			if _, _, err := m.addQwen4PrefillFFN(bc, p, i, prefix, n, 0, "", "", activeInject, mode, false); err != nil {
				return nil, err
			}
			if err := errors.Join(
				p.AddCopyAt(pf.residual, lastRes, pf.mtpTailResidual, 0, rowFloats),
				p.AddCopyAt(pf.subOut, subOff, pf.mtpTailSubOut, 0, int64(c.HiddenSize)),
				p.AddCopyAt(activeInject, injectOff, pf.mtpTailInject, 0, int64(c.HCCount)),
			); err != nil {
				return nil, fmt.Errorf("gpu: qwen4exp MTP prompt tail restore: %w", err)
			}
			if _, _, err := m.addQwen4PrefillFFN(bc, p, i, prefix, 1, uint64(n-1), "", "", activeInject, mode, false); err != nil {
				return nil, err
			}
			continue
		}
		var nextNorm, nextAttn string
		if i+1 < len(c.CompressRatios) && s.pleConv[i+1] == nil {
			nextAttn = tensorname.Layer(i+1, tensorname.HCAttnPrefix)
			if m.usePrefillHCFusion(nextAttn, n) {
				nextNorm = nextAttn
			}
		}
		nextPLE := i+1 < len(c.CompressRatios) && s.pleConv[i+1] != nil
		deferUpdate := i+1 < len(c.CompressRatios) && !nextPLE && nextNorm == ""
		activeInject, pending, err = m.addQwen4PrefillFFN(bc, p, i, prefix, n, 0, nextNorm, nextAttn, activeInject, mode, deferUpdate)
		if err != nil {
			return nil, err
		}
		if bc.Diag.isDumpLayer(i) {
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
		if err := m.addQwen4HCMix(bc, p, a, tensorname.OutputHCPrefix, 1, lastRes, false, false); err != nil {
			return nil, err
		}
		return p, m.addDecodeMatvec(p, m.outputName, a.subIn, m.act.logits, c.HiddenSize, c.VocabSize)
	}
	if err := m.addQwen4HCMix(bc, p, a, tensorname.OutputHCPrefix, n, 0, false, false); err != nil {
		return nil, err
	}
	w := m.weights[m.outputName]
	if route.SelectLMHeadPath(w.dtype, n, c.HiddenSize, c.VocabSize) ||
		(m.verifyStreamingRows(bc, n) && route.SelectVerifyStreamingPath(w.dtype, n, c.HiddenSize, c.VocabSize)) {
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

// qwen4PrefillSSMConvEligible reports whether one layer's gated delta-net input
// projection may fuse the four-tap depthwise convolution into its wide F16
// epilogue. The fused form is the production 256-channel, 512-thread tile with
// the F16 activation copy, so it needs the measured dense shape table's
// PrefillF16 route, the prepared 128-state recurrence, and a four-tap kernel.
// Qwen4ExpOptions.Tuning.Prefill.DisableSSMConv and the channel-tile or thread-layout
// measurement overrides keep the split projection and convolution.
func (m *Qwen4Model) qwen4PrefillSSMConvEligible(bc *qwen4PlanBuildContext, rows int64, dtype tensor.DType, nIn, nOut int64) bool {
	c := m.config
	if m.opts.Tuning.Prefill.DisableSSMConv || !m.fastPrefill(rows) || rows < 128 {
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
		m.selectQwen4PrefillPath(bc, dtype, rows, nIn, nOut) == route.PrefillF16
}

// qwen4PrefillAttnProjectionBase reports whether one QSA projection may take
// the fused wide F16 attention epilogue. It needs the production 256-channel
// tile, the fast route's wide F16 selection, and no measurement override of the
// channel tile or wave layout; Qwen4ExpOptions.Tuning.Attention.DisableFusion keeps the
// split operators for A/B measurement.
func (m *Qwen4Model) qwen4PrefillAttnProjectionBase(bc *qwen4PlanBuildContext, weightName string, rows, nIn, nOut int64) bool {
	if m.opts.Tuning.Attention.DisableFusion || m.prefill.xF16 == nil ||
		!m.qwen4DenseF16Available() || !m.fastPrefill(rows) {
		return false
	}
	if tile := m.qwen4DenseChannelTile(); tile != 0 && tile != 256 {
		return false
	}
	if threads := m.qwen4DenseThreads(); threads != 0 && threads != 512 {
		return false
	}
	if rows < 128 || nIn%64 != 0 || nOut%256 != 0 {
		return false
	}
	w := m.prefillWeight(weightName)
	if w.buf == nil {
		return false
	}
	return m.selectQwen4PrefillPath(bc, w.dtype, rows, nIn, nOut) == route.PrefillF16
}

// usePrefillAttnQueryFusion reports whether the gated query projection can
// apply the head RMSNorm and RoPE in its epilogue.
func (m *Qwen4Model) usePrefillAttnQueryFusion(bc *qwen4PlanBuildContext, prefix string, rows int64) bool {
	c, w := m.config, m.width
	if c.HeadDim != 256 || c.RoPEDim <= 0 || c.RoPEDim%2 != 0 ||
		c.RoPEDim > c.HeadDim || c.RoPEDim > 64 {
		return false
	}
	return m.qwen4PrefillAttnProjectionBase(bc, prefix+tensorname.AttnQ, rows, c.HiddenSize, 2*w.query)
}

// usePrefillAttnIndexerQueryFusion reports whether the indexer query
// projection can apply its head RMSNorm and RoPE in the epilogue.
func (m *Qwen4Model) usePrefillAttnIndexerQueryFusion(bc *qwen4PlanBuildContext, prefix string, rows int64) bool {
	c, w := m.config, m.width
	idxDim := c.IndexerHeadDim
	if idxDim <= 0 || idxDim > 256 || 256%idxDim != 0 ||
		c.RoPEDim <= 0 || c.RoPEDim%2 != 0 || c.RoPEDim > idxDim || c.RoPEDim > 64 {
		return false
	}
	return m.qwen4PrefillAttnProjectionBase(bc, prefix+tensorname.IndexerQProj, rows, c.HiddenSize, w.indexer)
}

// usePrefillAttnKVFusion reports whether the key and value projections can
// fold their head norm/RoPE and paged KV store into the wide F16 epilogue. The
// pair is all-or-nothing because the split paged KV write covers both pools.
func (m *Qwen4Model) usePrefillAttnKVFusion(bc *qwen4PlanBuildContext, prefix string, rows, capacity int64) bool {
	c, w := m.config, m.width
	if capacity < rows || capacity > math.MaxUint32 || m.blockSize <= 0 ||
		c.HeadDim <= 0 || c.HeadDim > 256 || 256%c.HeadDim != 0 ||
		w.kv%c.HeadDim != 0 ||
		c.RoPEDim <= 0 || c.RoPEDim%2 != 0 || c.RoPEDim > c.HeadDim || c.RoPEDim > 64 {
		return false
	}
	if _, err := hip.KVRowBytes(m.kvType, w.kv); err != nil {
		return false
	}
	return m.qwen4PrefillAttnProjectionBase(bc, prefix+tensorname.AttnK, rows, c.HiddenSize, w.kv) &&
		m.qwen4PrefillAttnProjectionBase(bc, prefix+tensorname.AttnV, rows, c.HiddenSize, w.kv)
}

// qwen4PrefillPairVariant selects the beta/alpha paired projection kernel. The
// 64-output wide kernel is the gfx1151 fast-route default when the rank is
// divisible by 32; DisablePrefillPairWide, other ranks, and short Q8_0 arms
// (where the route-0 kernel is measured faster) keep the route-0 kernel. Both
// forms are bit-identical.
func (m *Qwen4Model) qwen4PrefillPairVariant(dtype tensor.DType, rank, rows int64) hip.PrefillPairVariant {
	if m.opts.Tuning.Prefill.DisablePairWide || rank%32 != 0 ||
		(dtype == tensor.Q8_0 && rows < qwen4PairWideMinRows) {
		return hip.PrefillPairDefault
	}
	return hip.PrefillPairWide
}

const qwen4PairWideMinRows = 1024

func (m *Qwen4Model) addQwen4PrefillGDN(bc *qwen4PlanBuildContext, p *hip.Plan, s *Qwen4Session, layer int, prefix string, rows int64) error {
	pf, c, w := &m.prefill, m.config, m.width
	weight := func(name string) *hip.Buffer { return m.prefillWeight(prefix + name).buf }
	betaW, alphaW := m.prefillWeight(prefix+tensorname.SSMBeta), m.prefillWeight(prefix+tensorname.SSMAlpha)
	measured := core.IsMeasuredTarget(m.DeviceArchitecture())
	// The paired narrow kernel runs both 32-output projections in one launch
	// over the shared activation tile. It is measured faster than the two
	// separate WMMA projections at the fast-route chunk sizes for the mixed
	// checkpoint's BF16 and K-quant recurrent weights as well as Q8_0.
	pairTrait := route.DTypeTraits(betaW.dtype)
	pair := m.fastPrefill(rows) && !m.opts.NoPairFusion && rows >= 128 && measured &&
		betaW.dtype == alphaW.dtype &&
		(betaW.dtype == tensor.Q8_0 || betaW.dtype == tensor.BF16 ||
			betaW.dtype == tensor.Q4_K || betaW.dtype == tensor.Q5_K ||
			betaW.dtype == tensor.Q6_K || betaW.dtype == tensor.IQ4XS) &&
		c.HiddenSize%32 == 0 && c.HiddenSize%pairTrait.DenseKAlign == 0 &&
		c.SSMTimeStepRank%16 == 0
	verifyPair := m.verifyStreamingRows(bc, rows) && !m.opts.NoPairFusion && measured &&
		betaW.dtype == alphaW.dtype &&
		route.SelectVerifyStreamingPath(betaW.dtype, rows, c.HiddenSize, c.SSMTimeStepRank) &&
		c.HiddenSize%16 == 0
	qkvProj := qwen4Projection{name: prefix + tensorname.AttnQKV, out: pf.qkv, width: w.conv}
	var fusedConv bool
	if m.qwen4PrefillSSMConvEligible(bc, rows, m.prefillWeight(prefix+tensorname.AttnQKV).dtype, c.HiddenSize, w.conv) {
		// The fused epilogue writes the convolved rows to pf.conv and leaves the
		// raw rows of every 32-token tile boundary in pf.qkv for the boundary
		// pass and the carry state.
		fusedConv = true
		qkvProj.out = pf.conv
		qkvProj.ssmConv = &qwen4SSMConv{raw: pf.qkv, weights: weight(tensorname.SSMConv1D)}
	}
	projections := []qwen4Projection{
		qkvProj,
		{name: prefix + tensorname.AttnGate, out: pf.z, width: c.SSMInnerSize},
	}
	if !pair && !verifyPair {
		projections = append(projections,
			qwen4Projection{name: prefix + tensorname.SSMBeta, out: pf.beta, width: c.SSMTimeStepRank},
			qwen4Projection{name: prefix + tensorname.SSMAlpha, out: pf.alpha, width: c.SSMTimeStepRank})
	}
	// The wide paired arm runs before the other GDN projections so its short
	// launch is scheduled ahead of the projection group; the route-0 A/B
	// opt-out keeps the original order after the projections.
	if pair && !m.opts.Tuning.Prefill.DisablePairWide {
		if err := p.AddPrefillNarrowPairVariantAt(betaW.buf, 0, alphaW.buf, 0, pf.subIn, 0,
			pf.beta, 0, pf.alpha, 0, c.HiddenSize, c.SSMTimeStepRank, rows, betaW.dtype,
			m.qwen4PrefillPairVariant(betaW.dtype, c.SSMTimeStepRank, rows)); err != nil {
			return fmt.Errorf("gpu: %s beta/alpha pair: %w", prefix, err)
		}
	}
	if err := m.addQwen4Projections(bc, p, pf.subIn, 0, c.HiddenSize, rows, false, projections...); err != nil {
		return err
	}
	if pair && m.opts.Tuning.Prefill.DisablePairWide {
		if err := p.AddPrefillNarrowPairVariantAt(betaW.buf, 0, alphaW.buf, 0, pf.subIn, 0,
			pf.beta, 0, pf.alpha, 0, c.HiddenSize, c.SSMTimeStepRank, rows, betaW.dtype,
			hip.PrefillPairDefault); err != nil {
			return fmt.Errorf("gpu: %s beta/alpha pair: %w", prefix, err)
		}
	} else if !pair && verifyPair {
		if err := p.AddGemvPairRowsAt(betaW.buf, 0, alphaW.buf, 0, pf.subIn, 0,
			pf.beta, 0, pf.alpha, 0, c.HiddenSize, c.SSMTimeStepRank, c.SSMTimeStepRank,
			rows, betaW.dtype, alphaW.dtype, hip.PairWriteBoth); err != nil {
			return fmt.Errorf("gpu: %s beta/alpha verify pair: %w", prefix, err)
		}
	}
	rowSplit := m.qwen4PrefillGDNRowSplitEligible(bc, rows)
	var prepared *hip.Buffer
	if !rowSplit && core.IsMeasuredTarget(m.DeviceArchitecture()) && c.SSMStateSize == 128 && rows >= gdnPreparedMinRows && !m.opts.LegacyDeltaNet {
		prepared = pf.gdnPrepared
		if prepared == nil {
			prepared = pf.q
		}
	}
	variant := hip.GDNDefault
	if rowSplit {
		variant = hip.GDNRowSplit
	}
	if err := p.AddRecurrentChunkWithGate(hip.RecurrentChunkArgs{
		DisableRowPairConv: m.opts.Tuning.Prefill.DisableGDNRowPair,
		ConvState:          s.conv[layer], State: s.recState[layer], QKV: pf.qkv, Z: pf.z, Alpha: pf.alpha,
		Beta: pf.beta, ConvWeights: weight(tensorname.SSMConv1D), DT: weight(tensorname.SSMTimeStepBias),
		A: weight(tensorname.SSMA), Norm: weight(tensorname.SSMNorm), Conv: pf.conv, Out: pf.gdnNorm,
		Prepared: prepared, Variant: variant,
		Rows: rows, Groups: c.SSMGroupCount, Heads: c.SSMTimeStepRank, StateSize: c.SSMStateSize,
		ConvDim: w.conv, Inner: c.SSMInnerSize, Kernel: c.SSMConvKernel,
		Eps: float32(c.RMSNormEps), QScale: float32(1 / math.Sqrt(float64(c.SSMStateSize))),
		ConvApplied: fusedConv,
	}, hip.GateSigmoid); err != nil {
		return err
	}
	return m.addQwen4Projections(bc, p, pf.gdnNorm, 0, c.SSMInnerSize, rows, false,
		qwen4Projection{name: prefix + tensorname.SSMOut, out: pf.subOut, width: c.HiddenSize})
}

func (m *Qwen4Model) addQwen4PrefillQSAKeys(bc *qwen4PlanBuildContext, p *hip.Plan, s *Qwen4Session, layer int, prefix string, ratio, rows int64) error {
	pf, c, w := &m.prefill, m.config, m.width
	weight := func(name string) *hip.Buffer { return m.prefillWeight(prefix + name).buf }
	capacity := uint32(s.tableBlocks * m.blockSize)
	main := hip.QSAPaging{BlockSize: uint32(m.blockSize), Capacity: capacity, Ratio: ratio, DType: m.kvType}
	index := main
	index.DType = m.idxType
	dim, idxDim, rot := c.HeadDim, c.IndexerHeadDim, c.RoPEDim
	eps, base := float32(c.RMSNormEps), float32(c.RoPEFreqBase)
	fuseKV := m.usePrefillAttnKVFusion(bc, prefix, rows, int64(capacity))
	fuseQ := m.usePrefillAttnQueryFusion(bc, prefix, rows)
	fuseIdxQ := m.usePrefillAttnIndexerQueryFusion(bc, prefix, rows)
	kOut, vOut := pf.k, pf.v
	var kEpi, vEpi *qwen4AttnProj
	if fuseKV {
		kOut, vOut = m.poolK[layer], m.poolV[layer]
		kEpi = &qwen4AttnProj{
			mode: hip.AttentionProjectionKey, normWeight: weight(tensorname.AttnKNorm),
			table: s.tableBuf, headDim: dim, headStride: dim, rotDim: rot,
			eps: eps, ropeBase: base, blockSize: m.blockSize, capacity: int64(capacity),
			poolDType: m.kvType,
		}
		vEpi = &qwen4AttnProj{
			mode: hip.AttentionProjectionValue, table: s.tableBuf,
			blockSize: m.blockSize, capacity: int64(capacity), poolDType: m.kvType,
		}
	}
	var qEpi, idxQEpi *qwen4AttnProj
	if fuseQ {
		qEpi = &qwen4AttnProj{
			mode: hip.AttentionProjectionNormRope, normWeight: weight(tensorname.AttnQNorm),
			headDim: dim, headStride: 2 * dim, rotDim: rot, eps: eps, ropeBase: base,
		}
	}
	if fuseIdxQ {
		idxQEpi = &qwen4AttnProj{
			mode: hip.AttentionProjectionNormRope, normWeight: weight(tensorname.IndexerQNorm),
			headDim: idxDim, headStride: idxDim, rotDim: rot, eps: eps, ropeBase: base,
		}
	}
	keys := []qwen4Projection{
		{name: prefix + tensorname.AttnK, out: kOut, width: w.kv, attn: kEpi},
		{name: prefix + tensorname.AttnV, out: vOut, width: w.kv, attn: vEpi},
		{name: prefix + tensorname.IndexerKProj, out: pf.idxK, width: idxDim},
		{name: prefix + tensorname.AttnQ, out: pf.q, width: 2 * w.query, attn: qEpi},
		{name: prefix + tensorname.IndexerQProj, out: pf.idxQ, width: w.indexer, attn: idxQEpi},
	}
	errs := []error{m.addQwen4Projections(bc, p, pf.subIn, 0, c.HiddenSize, rows, false, keys...)}
	if !fuseKV {
		errs = append(errs,
			p.AddRMSNormHeadsBatchAt(pf.k, 0, weight(tensorname.AttnKNorm), pf.k, 0, rows, c.KVHeadCount, dim, dim, eps),
			p.AddRoPEBatchAt(pf.k, 0, int(rows), int(c.KVHeadCount), int(dim), int(dim), int(rot), base, w.kv),
			p.AddKVWriteBatchPagedFormatAt(pf.k, 0, pf.v, 0, m.poolK[layer], m.poolV[layer], s.tableBuf, w.kv, rows, int64(capacity), m.blockSize, m.kvType))
	}
	errs = append(errs, p.AddQSAIndexerWrite(hip.QSAIndexerWriteArgs{
		RawK: pf.idxK, Norm: weight(tensorname.IndexerKNorm), Tail: s.idxTail[layer], Pool: m.poolIdx[layer],
		Table: s.tableBuf, Dim: idxDim, RotDim: rot, Rows: rows, Epsilon: eps, RoPEBase: base, Paging: index,
	}))
	return errors.Join(errs...)
}

func (m *Qwen4Model) addQwen4PrefillQSAQueries(bc *qwen4PlanBuildContext, p *hip.Plan, s *Qwen4Session, layer int, prefix string, ratio, rows int64) error {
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
	var parts []error
	if !m.usePrefillAttnQueryFusion(bc, prefix, rows) {
		parts = append(parts,
			p.AddRMSNormHeadsBatchAt(pf.q, 0, weight(tensorname.AttnQNorm), pf.q, 0, rows, c.HeadCount, dim, 2*dim, eps),
			p.AddRoPEBatchOffsetAt(pf.q, 0, int(rows), int(c.HeadCount), int(2*dim), int(dim), int(rot), base, 2*w.query, 0))
	}
	if !m.usePrefillAttnIndexerQueryFusion(bc, prefix, rows) {
		parts = append(parts,
			p.AddRMSNormHeadsBatchAt(pf.idxQ, 0, weight(tensorname.IndexerQNorm), pf.idxQ, 0, rows, c.IndexerHeadCount, idxDim, idxDim, eps),
			p.AddRoPEBatchOffsetAt(pf.idxQ, 0, int(rows), int(c.IndexerHeadCount), int(idxDim), int(idxDim), int(rot), base, w.indexer, 0))
	}
	parts = append(parts,
		p.AddQSASelect(hip.QSASelectArgs{
			Query: pf.idxQ, Pool: m.poolIdx[layer], Table: s.tableBuf, Selected: pf.idxSel, Scratch: pf.idxScores,
			Heads: c.IndexerHeadCount, Dim: idxDim, Budget: budget, Rows: rows, StripRows: uint32(strip), Paging: index,
		}),
		p.AddQSAAttention(hip.QSAAttentionArgs{
			Query: pf.q, KeyPool: m.poolK[layer], ValuePool: m.poolV[layer], Output: pf.attn, Table: s.tableBuf,
			Selected: pf.idxSel, KVHeads: c.KVHeadCount, Heads: c.HeadCount, Dim: dim,
			Budget: budget, Rows: rows, Scale: float32(1 / math.Sqrt(float64(dim))), Paging: main,
			// The sparse WMMA tile drifts from the scalar arithmetic, so only
			// the fast tier takes it; tier 1 keeps the bitwise reference. The
			// small verify block takes it through the same opt-out when the
			// packed four-query tile applies. On a fast tail the packed tile is
			// kept from 64 rows; shorter tails keep the scalar reference so their
			// top-10 agreement stays inside the fast-route gate.
			Fast: m.fastPrefill(rows) || m.verifyStreamingRows(bc, rows) ||
				(m.fastTailPrefill(bc, rows) && rows >= 64),
			// The packed four-query tile is the measured sparse schedule; the
			// single-row tile stays as the fallback and the A/B arm.
			SingleRow: m.opts.Tuning.Attention.DisablePacked,
			// The software-pipelined dense and sparse tiles are the P5.3 fast
			// route; DisablePrefillQSAPipeline keeps the pre-P5.3 arm and
			// DisablePrefillQSADenseSplit keeps the P5.3 tiles without the
			// pre-budget dense split for A/B.
			Variant: qwen4QSAVariant(m.opts.Tuning.Attention.DisablePipeline, m.opts.Tuning.Attention.DisableDenseSplit),
		}),
		m.addQwen4Projections(bc, p, pf.attn, 0, w.query, rows, false,
			qwen4Projection{name: prefix + tensorname.AttnOutput, out: pf.subOut, width: c.HiddenSize}),
		copySelection(),
	)
	return errors.Join(parts...)
}
