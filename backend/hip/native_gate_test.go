//go:build hip && linux

package hip

import (
	"math"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

// The GEMV family used to keep a Go pre-check for every rule the native
// validator already enforces. These tables make yuuka_plan_add the single gate:
// a nativeGateCase must be rejected by the native validator itself, so a
// builder that rejects it first fails the test. A goOnlyCase is a rule the
// native validator does not see; it must still be rejected, and its gap field
// records why the Go check stays.

type gateKit struct {
	t   *testing.T
	dev *Device
}

func newGateKit(t *testing.T) *gateKit {
	t.Helper()
	return &gateKit{t: t, dev: openTestDevice(t)}
}

func (k *gateKit) buf(bytes uint64) *Buffer {
	k.t.Helper()
	buf, err := k.dev.Alloc(bytes)
	if err != nil {
		k.t.Fatalf("alloc %d bytes: %v", bytes, err)
	}
	k.t.Cleanup(func() { _ = buf.Close() })
	return buf
}

func (k *gateKit) plan() *Plan {
	k.t.Helper()
	p, err := k.dev.NewPlan()
	if err != nil {
		k.t.Fatalf("new plan: %v", err)
	}
	k.t.Cleanup(func() { _ = p.Close() })
	return p
}

// --- GEMV and its batched form --------------------------------------------

type gemvArgs struct {
	w, x, out                *Buffer
	wOff, xOff, outOff       uint64
	nIn, nOut, batch         int64
	dtype                    tensor.DType
	wBytes, xBytes, outBytes uint64
}

func gemvCase(batch int64, dtype tensor.DType, mutate func(k *gateKit, a *gemvArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		row, err := dtype.RowBytes(256)
		if err != nil {
			k.t.Fatalf("row bytes: %v", err)
		}
		a := gemvArgs{
			nIn: 256, nOut: 64, batch: batch, dtype: dtype,
			wBytes:   uint64(row) * 64,
			xBytes:   uint64(batch) * 256 * 4,
			outBytes: uint64(batch) * 64 * 4,
		}
		a.w, a.x, a.out = k.buf(a.wBytes), k.buf(a.xBytes), k.buf(a.outBytes)
		mutate(k, &a)
		if batch > 1 {
			return k.plan().AddGemvBatchAt(a.w, a.wOff, a.x, a.xOff, a.out, a.outOff,
				a.nIn, a.nOut, a.batch, a.dtype)
		}
		return k.plan().AddGemvAt(a.w, a.wOff, a.x, a.xOff, a.out, a.outOff,
			a.nIn, a.nOut, a.dtype)
	}
}

// --- GEMV pair --------------------------------------------------------------

type pairArgs struct {
	a, b, x, outA, outB                          *Buffer
	aOff, bOff, xOff, outAOff, outBOff           uint64
	nIn, nOutA, nOutB, rows                      int64
	dtypeA, dtypeB                               tensor.DType
	epilogue                                     int
	aBytes, bBytes, xBytes, outABytes, outBBytes uint64
}

func pairCase(rows int64, rowsBuilder bool, mutate func(k *gateKit, a *pairArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		row, err := tensor.F16.RowBytes(256)
		if err != nil {
			k.t.Fatalf("row bytes: %v", err)
		}
		a := pairArgs{
			nIn: 256, nOutA: 64, nOutB: 64, rows: rows,
			dtypeA: tensor.F16, dtypeB: tensor.F16, epilogue: PairWriteBoth,
			aBytes:    uint64(row) * 64,
			bBytes:    uint64(row) * 64,
			xBytes:    uint64(rows) * 256 * 4,
			outABytes: uint64(rows) * 64 * 4,
			outBBytes: uint64(rows) * 64 * 4,
		}
		a.a, a.b, a.x = k.buf(a.aBytes), k.buf(a.bBytes), k.buf(a.xBytes)
		a.outA, a.outB = k.buf(a.outABytes), k.buf(a.outBBytes)
		mutate(k, &a)
		if rowsBuilder {
			return k.plan().AddGemvPairRowsAt(a.a, a.aOff, a.b, a.bOff, a.x, a.xOff,
				a.outA, a.outAOff, a.outB, a.outBOff, a.nIn, a.nOutA, a.nOutB, a.rows,
				a.dtypeA, a.dtypeB, a.epilogue)
		}
		return k.plan().AddGemvPairAt(a.a, a.aOff, a.b, a.bOff, a.x, a.xOff,
			a.outA, a.outAOff, a.outB, a.outBOff, a.nIn, a.nOutA, a.nOutB,
			a.dtypeA, a.dtypeB, a.epilogue)
	}
}

// --- LM head ---------------------------------------------------------------

type headArgs struct {
	w, x, out                *Buffer
	wOff, xOff, outOff       uint64
	nIn, nOut, rows          int64
	dtype                    tensor.DType
	wBytes, xBytes, outBytes uint64
}

func headCase(ws bool, mutate func(k *gateKit, a *headArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		rows := int64(4)
		if ws {
			rows = 64
		}
		row, err := tensor.F16.RowBytes(256)
		if err != nil {
			k.t.Fatalf("row bytes: %v", err)
		}
		a := headArgs{
			nIn: 256, nOut: 64, rows: rows, dtype: tensor.F16,
			wBytes:   uint64(row) * 64,
			xBytes:   uint64(rows) * 256 * 4,
			outBytes: uint64(rows) * 64 * 4,
		}
		a.w, a.x, a.out = k.buf(a.wBytes), k.buf(a.xBytes), k.buf(a.outBytes)
		mutate(k, &a)
		if ws {
			return k.plan().AddLMHeadWSAt(a.w, a.wOff, a.x, a.xOff, a.out, a.outOff,
				a.nIn, a.nOut, a.rows, a.dtype)
		}
		return k.plan().AddLMHeadAt(a.w, a.wOff, a.x, a.xOff, a.out, a.outOff,
			a.nIn, a.nOut, a.rows, a.dtype)
	}
}

// --- Q8_1 quantizers --------------------------------------------------------

type quantArgs struct {
	x, qs, ds                *Buffer
	xOff                     uint64
	width, rows              int64
	xBytes, qsBytes, dsBytes uint64
}

func quantCase(tiled bool, mutate func(k *gateKit, a *quantArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		qsBytes := uint64(4) * 256
		if tiled {
			tiledBytes, err := Q8TiledLayoutBytes(4, 256)
			if err != nil {
				k.t.Fatalf("tiled bytes: %v", err)
			}
			qsBytes = tiledBytes
		}
		a := quantArgs{
			width: 256, rows: 4,
			xBytes:  4 * 256 * 4,
			qsBytes: qsBytes,
			dsBytes: 4 * 8 * 8,
		}
		a.x, a.qs, a.ds = k.buf(a.xBytes), k.buf(a.qsBytes), k.buf(a.dsBytes)
		mutate(k, &a)
		if tiled {
			return k.plan().AddQuantizeQ8TiledAt(a.x, a.xOff, a.qs, a.ds, a.width, a.rows)
		}
		return k.plan().AddQuantizeQ8_1At(a.x, a.xOff, a.qs, a.ds, a.width, a.rows)
	}
}

type siluQuantArgs struct {
	gate, up, qs, ds                     *Buffer
	gateOff, upOff, qsOff, dsOff         uint64
	width, rows                          int64
	gateBytes, upBytes, qsBytes, dsBytes uint64
}

func siluQuantCase(tiled bool, mutate func(k *gateKit, a *siluQuantArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		qsBytes := uint64(4) * 256
		if tiled {
			tiledBytes, err := Q8TiledLayoutBytes(4, 256)
			if err != nil {
				k.t.Fatalf("tiled bytes: %v", err)
			}
			qsBytes = tiledBytes
		}
		a := siluQuantArgs{
			width: 256, rows: 4,
			gateBytes: 4 * 256 * 4,
			upBytes:   4 * 256 * 4,
			qsBytes:   qsBytes,
			dsBytes:   4 * 8 * 8,
		}
		a.gate, a.up, a.qs, a.ds = k.buf(a.gateBytes), k.buf(a.upBytes),
			k.buf(a.qsBytes), k.buf(a.dsBytes)
		mutate(k, &a)
		if tiled {
			return k.plan().AddSiluMulQuantQ8TiledAt(a.gate, a.gateOff, a.up, a.upOff,
				a.qs, a.ds, a.qsOff, a.width, a.rows)
		}
		return k.plan().AddSiluMulQuantQ8_1At(a.gate, a.gateOff, a.up, a.upOff,
			a.qs, a.qsOff, a.ds, a.dsOff, a.width, a.rows)
	}
}

type siluF16Args struct {
	gate, up, out                *Buffer
	gateOff, upOff, outOff       uint64
	n                            int64
	gateBytes, upBytes, outBytes uint64
}

func siluF16Case(mutate func(k *gateKit, a *siluF16Args)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := siluF16Args{n: 256, gateBytes: 1024, upBytes: 1024, outBytes: 512}
		a.gate, a.up, a.out = k.buf(a.gateBytes), k.buf(a.upBytes), k.buf(a.outBytes)
		mutate(k, &a)
		return k.plan().AddSiluMulF16At(a.gate, a.gateOff, a.up, a.upOff,
			a.out, a.outOff, a.n)
	}
}

// --- fused SwiGLU ----------------------------------------------------------

type swigluArgs struct {
	gate, up, x, out                     *Buffer
	gateOff, upOff, xOff, outOff         uint64
	nIn, nOut, batch                     int64
	dtype                                tensor.DType
	gateBytes, upBytes, xBytes, outBytes uint64
}

func swigluCase(f16 bool, mutate func(k *gateKit, a *swigluArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		row, err := tensor.F16.RowBytes(256)
		if err != nil {
			k.t.Fatalf("row bytes: %v", err)
		}
		outElement := uint64(4)
		if f16 {
			outElement = 2
		}
		a := swigluArgs{
			nIn: 256, nOut: 64, batch: 4, dtype: tensor.F16,
			gateBytes: uint64(row) * 64,
			upBytes:   uint64(row) * 64,
			xBytes:    4 * 256 * 4,
			outBytes:  4 * 64 * outElement,
		}
		a.gate, a.up, a.x, a.out = k.buf(a.gateBytes), k.buf(a.upBytes),
			k.buf(a.xBytes), k.buf(a.outBytes)
		mutate(k, &a)
		if f16 {
			return k.plan().AddGemmSwigluF16At(a.gate, a.gateOff, a.up, a.upOff,
				a.x, a.xOff, a.out, a.outOff, a.nIn, a.nOut, a.batch, a.dtype)
		}
		return k.plan().AddGemmSwigluAt(a.gate, a.gateOff, a.up, a.upOff,
			a.x, a.xOff, a.out, a.outOff, a.nIn, a.nOut, a.batch, a.dtype)
	}
}

type swigluTiledArgs struct {
	gate, up, qs, ds, out                          *Buffer
	gateOff, upOff, qsOff, dsOff, outOff           uint64
	nIn, nOut, batch                               int64
	dtype                                          tensor.DType
	gateBytes, upBytes, qsBytes, dsBytes, outBytes uint64
}

func swigluTiledCase(mutate func(k *gateKit, a *swigluTiledArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		row, err := tensor.Q8_0.RowBytes(256)
		if err != nil {
			k.t.Fatalf("row bytes: %v", err)
		}
		tiled, err := Q8TiledLayoutBytes(64, 128)
		if err != nil {
			k.t.Fatalf("tiled bytes: %v", err)
		}
		a := swigluTiledArgs{
			nIn: 256, nOut: 128, batch: 64, dtype: tensor.Q8_0,
			gateBytes: uint64(row) * 128,
			upBytes:   uint64(row) * 128,
			qsBytes:   64 * 256,
			dsBytes:   64 * 8 * 8,
			outBytes:  tiled,
		}
		a.gate, a.up, a.qs, a.ds, a.out = k.buf(a.gateBytes), k.buf(a.upBytes),
			k.buf(a.qsBytes), k.buf(a.dsBytes), k.buf(a.outBytes)
		mutate(k, &a)
		return k.plan().AddGemmSwigluQ8TiledAt(a.gate, a.gateOff, a.up, a.upOff,
			a.qs, a.qsOff, a.ds, a.dsOff, a.out, a.outOff,
			a.nIn, a.nOut, a.batch, a.dtype)
	}
}

// --- int8 decode GEMV and the paired narrow projection ---------------------

type int8GemvArgs struct {
	w, x, ds, out                     *Buffer
	wOff                              uint64
	nIn, nOut                         int64
	dtype                             tensor.DType
	wBytes, xBytes, dsBytes, outBytes uint64
}

func int8GemvCase(fused bool, mutate func(k *gateKit, a *int8GemvArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		row, err := tensor.Q4_K.RowBytes(256)
		if err != nil {
			k.t.Fatalf("row bytes: %v", err)
		}
		a := int8GemvArgs{
			nIn: 256, nOut: 64, dtype: tensor.Q4_K,
			wBytes: uint64(row) * 64, outBytes: 64 * 4,
		}
		if fused {
			a.xBytes = 256 * 4
		} else {
			a.xBytes = 256
			a.dsBytes = (256 / 32) * 8
		}
		a.w, a.x, a.out = k.buf(a.wBytes), k.buf(a.xBytes), k.buf(a.outBytes)
		if !fused {
			a.ds = k.buf(a.dsBytes)
		}
		mutate(k, &a)
		if fused {
			return k.plan().AddGemvQ8_1FusedAt(a.w, a.wOff, a.x, a.out,
				a.nIn, a.nOut, a.dtype)
		}
		return k.plan().AddGemvQ8_1At(a.w, a.wOff, a.x, a.ds, a.out,
			a.nIn, a.nOut, a.dtype)
	}
}

type prefillPairArgs struct {
	a, b, x, outA, outB                *Buffer
	aOff, bOff, xOff, outAOff, outBOff uint64
	nIn, nOut, rows                    int64
	dtype                              tensor.DType
	variant                            PrefillPairVariant
	aBytes, bBytes, xBytes, outBytes   uint64
}

func prefillPairCase(mutate func(k *gateKit, a *prefillPairArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		row, err := tensor.Q8_0.RowBytes(256)
		if err != nil {
			k.t.Fatalf("row bytes: %v", err)
		}
		a := prefillPairArgs{
			nIn: 256, nOut: 64, rows: 4, dtype: tensor.Q8_0,
			variant:  PrefillPairDefault,
			aBytes:   uint64(row) * 64,
			bBytes:   uint64(row) * 64,
			xBytes:   4 * 256 * 4,
			outBytes: 4 * 64 * 4,
		}
		a.a, a.b, a.x = k.buf(a.aBytes), k.buf(a.bBytes), k.buf(a.xBytes)
		a.outA, a.outB = k.buf(a.outBytes), k.buf(a.outBytes)
		mutate(k, &a)
		return k.plan().AddPrefillNarrowPairVariantAt(a.a, a.aOff, a.b, a.bOff,
			a.x, a.xOff, a.outA, a.outAOff, a.outB, a.outBOff,
			a.nIn, a.nOut, a.rows, a.dtype, a.variant)
	}
}

// --- tables -----------------------------------------------------------------

type nativeGateCase struct {
	name string
	run  func(k *gateKit) error
}

type goOnlyCase struct {
	name string
	gap  string
	run  func(k *gateKit) error
}

func nativeGateCases() []nativeGateCase {
	unknown := tensor.DType(200)
	return []nativeGateCase{
		{"gemv/n_in=0", gemvCase(1, tensor.F16, func(k *gateKit, a *gemvArgs) { a.nIn = 0 })},
		{"gemv/n_in=0 block-aligned dtype", gemvCase(1, tensor.Q8_0, func(k *gateKit, a *gemvArgs) { a.nIn = 0 })},
		{"gemv/n_out=0", gemvCase(1, tensor.F16, func(k *gateKit, a *gemvArgs) { a.nOut = 0 })},
		{"gemv/unsupported dtype", gemvCase(1, tensor.F16, func(k *gateKit, a *gemvArgs) { a.dtype = unknown })},
		{"gemv/weight short", gemvCase(1, tensor.F16, func(k *gateKit, a *gemvArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"gemv/input short", gemvCase(1, tensor.F16, func(k *gateKit, a *gemvArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"gemv/output short", gemvCase(1, tensor.F16, func(k *gateKit, a *gemvArgs) { a.out = k.buf(a.outBytes - 1) })},
		{"gemvBatch/batch=0", gemvCase(4, tensor.F16, func(k *gateKit, a *gemvArgs) { a.batch = 0 })},
		{"gemvBatch/batch=17", gemvCase(4, tensor.F16, func(k *gateKit, a *gemvArgs) { a.batch = 17 })},
		{"gemvBatch/n_in=0", gemvCase(4, tensor.F16, func(k *gateKit, a *gemvArgs) { a.nIn = 0 })},
		{"gemvBatch/unsupported dtype", gemvCase(4, tensor.F16, func(k *gateKit, a *gemvArgs) { a.dtype = unknown })},
		{"gemvBatch/output short", gemvCase(4, tensor.F16, func(k *gateKit, a *gemvArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"pair/unknown epilogue", pairCase(1, false, func(k *gateKit, a *pairArgs) { a.epilogue = 2 })},
		{"pair/swiglu unequal widths", pairCase(1, false, func(k *gateKit, a *pairArgs) {
			a.epilogue = PairSwiglu
			a.nOutB = 32
		})},
		{"pair/swiglu second output", pairCase(1, false, func(k *gateKit, a *pairArgs) { a.epilogue = PairSwiglu })},
		{"pair/write-both without outB", pairCase(1, false, func(k *gateKit, a *pairArgs) { a.outB = nil })},
		{"pair/unsupported dtype", pairCase(1, false, func(k *gateKit, a *pairArgs) { a.dtypeA, a.dtypeB = unknown, unknown })},
		{"pair/misaligned offset", pairCase(1, false, func(k *gateKit, a *pairArgs) { a.xOff = 4 })},
		{"pair/weight short", pairCase(1, false, func(k *gateKit, a *pairArgs) { a.a = k.buf(a.aBytes - 1) })},
		{"pairRows/rows=17", pairCase(4, true, func(k *gateKit, a *pairArgs) { a.rows = 17 })},
		{"pairRows/dtype mismatch", pairCase(4, true, func(k *gateKit, a *pairArgs) { a.dtypeB = tensor.Q8_0 })},
		{"pairRows/unsupported dtype", pairCase(4, true, func(k *gateKit, a *pairArgs) { a.dtypeA, a.dtypeB = unknown, unknown })},
		{"pairRows/swiglu unequal widths", pairCase(4, true, func(k *gateKit, a *pairArgs) {
			a.epilogue = PairSwiglu
			a.nOutB = 32
		})},

		{"lmHead/n_in=0", headCase(false, func(k *gateKit, a *headArgs) { a.nIn = 0 })},
		{"lmHead/n_out=0", headCase(false, func(k *gateKit, a *headArgs) { a.nOut = 0 })},
		{"lmHead/rows=0", headCase(false, func(k *gateKit, a *headArgs) { a.rows = 0 })},
		{"lmHead/rows=17", headCase(false, func(k *gateKit, a *headArgs) { a.rows = 17 })},
		{"lmHead/unsupported dtype", headCase(false, func(k *gateKit, a *headArgs) { a.dtype = unknown })},
		{"lmHead/misaligned weight offset", headCase(false, func(k *gateKit, a *headArgs) { a.wOff = 8 })},
		{"lmHead/misaligned activation offset", headCase(false, func(k *gateKit, a *headArgs) { a.xOff = 8 })},
		{"lmHead/weight short", headCase(false, func(k *gateKit, a *headArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"lmHead/activation short", headCase(false, func(k *gateKit, a *headArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"lmHead/output short", headCase(false, func(k *gateKit, a *headArgs) { a.out = k.buf(a.outBytes - 1) })},
		{"lmHeadWS/rows=513", headCase(true, func(k *gateKit, a *headArgs) { a.rows = 513 })},
		{"lmHeadWS/unsupported dtype", headCase(true, func(k *gateKit, a *headArgs) { a.dtype = unknown })},
		{"lmHeadWS/misaligned output offset", headCase(true, func(k *gateKit, a *headArgs) { a.outOff = 8 })},
		{"lmHeadWS/output short", headCase(true, func(k *gateKit, a *headArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"quantQ8_1/width=0", quantCase(false, func(k *gateKit, a *quantArgs) { a.width = 0 })},
		{"quantQ8_1/rows=0", quantCase(false, func(k *gateKit, a *quantArgs) { a.rows = 0 })},
		{"quantQ8_1/width%128", quantCase(false, func(k *gateKit, a *quantArgs) { a.width = 96 })},
		{"quantQ8_1/source short", quantCase(false, func(k *gateKit, a *quantArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"quantQ8_1/digits short", quantCase(false, func(k *gateKit, a *quantArgs) { a.qs = k.buf(a.qsBytes - 1) })},
		{"quantQ8_1/scales short", quantCase(false, func(k *gateKit, a *quantArgs) { a.ds = k.buf(a.dsBytes - 1) })},
		{"quantTiled/width%128", quantCase(true, func(k *gateKit, a *quantArgs) { a.width = 96 })},
		{"quantTiled/tiled destination short", quantCase(true, func(k *gateKit, a *quantArgs) { a.qs = k.buf(a.qsBytes - 1) })},
		{"quantTiled/source short", quantCase(true, func(k *gateKit, a *quantArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"quantTiled/scales short", quantCase(true, func(k *gateKit, a *quantArgs) { a.ds = k.buf(a.dsBytes - 1) })},
		{"quantTiled/misaligned source offset", quantCase(true, func(k *gateKit, a *quantArgs) { a.xOff = 2 })},

		{"siluQuant/width=0", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.width = 0 })},
		{"siluQuant/rows=0", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.rows = 0 })},
		{"siluQuant/width%128", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.width = 96 })},
		{"siluQuant/gate short", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.gate = k.buf(a.gateBytes - 1) })},
		{"siluQuant/up short", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.up = k.buf(a.upBytes - 1) })},
		{"siluQuant/digits short", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.qs = k.buf(a.qsBytes - 1) })},
		{"siluQuant/scales short", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.ds = k.buf(a.dsBytes - 1) })},
		{"siluQuant/misaligned gate offset", siluQuantCase(false, func(k *gateKit, a *siluQuantArgs) { a.gateOff = 4 })},
		{"siluQuantTiled/width%128", siluQuantCase(true, func(k *gateKit, a *siluQuantArgs) { a.width = 96 })},
		{"siluQuantTiled/tiled destination short", siluQuantCase(true, func(k *gateKit, a *siluQuantArgs) { a.qs = k.buf(a.qsBytes - 1) })},
		{"siluQuantTiled/misaligned destination offset", siluQuantCase(true, func(k *gateKit, a *siluQuantArgs) { a.qsOff = 8 })},
		{"siluQuantTiled/misaligned gate offset", siluQuantCase(true, func(k *gateKit, a *siluQuantArgs) { a.gateOff = 8 })},

		{"siluF16/n=0", siluF16Case(func(k *gateKit, a *siluF16Args) { a.n = 0 })},
		{"siluF16/gate short", siluF16Case(func(k *gateKit, a *siluF16Args) { a.gate = k.buf(a.gateBytes - 1) })},
		{"siluF16/up short", siluF16Case(func(k *gateKit, a *siluF16Args) { a.up = k.buf(a.upBytes - 1) })},
		{"siluF16/output short", siluF16Case(func(k *gateKit, a *siluF16Args) { a.out = k.buf(a.outBytes - 1) })},
		{"siluF16/misaligned gate offset", siluF16Case(func(k *gateKit, a *siluF16Args) { a.gateOff = 2 })},
		{"siluF16/misaligned output offset", siluF16Case(func(k *gateKit, a *siluF16Args) { a.outOff = 1 })},

		{"swiglu/n_in=0", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.nIn = 0 })},
		{"swiglu/n_out=0", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.nOut = 0 })},
		{"swiglu/batch=0", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.batch = 0 })},
		{"swiglu/unsupported dtype", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.dtype = unknown })},
		{"swiglu/gate short", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.gate = k.buf(a.gateBytes - 1) })},
		{"swiglu/up short", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.up = k.buf(a.upBytes - 1) })},
		{"swiglu/input short", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"swiglu/output short", swigluCase(false, func(k *gateKit, a *swigluArgs) { a.out = k.buf(a.outBytes - 1) })},
		{"swigluF16/misaligned output offset", swigluCase(true, func(k *gateKit, a *swigluArgs) { a.outOff = 2 })},
		{"swigluF16/output short", swigluCase(true, func(k *gateKit, a *swigluArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"swigluTiled/dtype", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.dtype = tensor.F16 })},
		{"swigluTiled/n_in%128", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.nIn = 192 })},
		{"swigluTiled/n_out%64", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.nOut = 96 })},
		{"swigluTiled/batch<64", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.batch = 32 })},
		{"swigluTiled/misaligned gate offset", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.gateOff = 1 })},
		{"swigluTiled/misaligned digits offset", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.qsOff = 8 })},
		{"swigluTiled/misaligned scale offset", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.dsOff = 4 })},
		{"swigluTiled/weight short", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.gate = k.buf(a.gateBytes - 1) })},
		{"swigluTiled/digits short", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.qs = k.buf(a.qsBytes - 1) })},
		{"swigluTiled/scales short", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.ds = k.buf(a.dsBytes - 1) })},
		{"swigluTiled/tiled output short", swigluTiledCase(func(k *gateKit, a *swigluTiledArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"int8Gemv/n_in=0", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.nIn = 0 })},
		{"int8Gemv/n_out=0", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.nOut = 0 })},
		{"int8Gemv/n_in%256", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.nIn = 128 })},
		{"int8Gemv/unsupported dtype", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.dtype = tensor.F16 })},
		{"int8Gemv/misaligned weight offset", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.wOff = 8 })},
		{"int8Gemv/weight short", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"int8Gemv/digits short", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"int8Gemv/scales short", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.ds = k.buf(a.dsBytes - 1) })},
		{"int8Gemv/output short", int8GemvCase(false, func(k *gateKit, a *int8GemvArgs) { a.out = k.buf(a.outBytes - 1) })},
		{"int8GemvFused/activation short", int8GemvCase(true, func(k *gateKit, a *int8GemvArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"int8GemvFused/output short", int8GemvCase(true, func(k *gateKit, a *int8GemvArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"prefillPair/n_in=0", prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.nIn = 0 })},
		{"prefillPair/n_out=0", prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.nOut = 0 })},
		{"prefillPair/rows=0", prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.rows = 0 })},
		{"prefillPair/weight short", prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.a = k.buf(a.aBytes - 1) })},
		{"prefillPair/activation short", prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"prefillPair/output short", prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.outA = k.buf(a.outBytes - 1) })},
		{"prefillPair/misaligned activation offset", prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.xOff = 4 })},
		{"qsaIndexer/rot dim", qsaIndexerCase(func(k *gateKit, a *qsaIndexerArgs) { a.rotDim = 0 })},
		{"qsaIndexer/rows", qsaIndexerCase(func(k *gateKit, a *qsaIndexerArgs) { a.rows = 0 })},
		{"qsaIndexer/ratio", qsaIndexerCase(func(k *gateKit, a *qsaIndexerArgs) { a.paging.Ratio = 1 })},
		{"qsaSelect/heads", qsaSelectCase(func(k *gateKit, a *qsaSelectArgs) { a.heads = 0 })},
		{"qsaSelect/dim", qsaSelectCase(func(k *gateKit, a *qsaSelectArgs) { a.dim = 0 })},
		{"qsaSelect/budget", qsaSelectCase(func(k *gateKit, a *qsaSelectArgs) { a.budget = 0 })},
		{"qsaSelect/rows", qsaSelectCase(func(k *gateKit, a *qsaSelectArgs) { a.rows = 0 })},
		{"qsaSelect/ratio", qsaSelectCase(func(k *gateKit, a *qsaSelectArgs) { a.paging.Ratio = 0 })},
		{"qsaAttention/kv heads", qsaAttentionCase(func(k *gateKit, a *qsaAttentionArgs) { a.kvHeads = 0 })},
		{"qsaAttention/heads", qsaAttentionCase(func(k *gateKit, a *qsaAttentionArgs) { a.heads = 0 })},
		{"qsaAttention/dim", qsaAttentionCase(func(k *gateKit, a *qsaAttentionArgs) { a.dim = 0 })},
		{"qsaAttention/budget", qsaAttentionCase(func(k *gateKit, a *qsaAttentionArgs) { a.budget = 0 })},
		{"qsaAttention/rows", qsaAttentionCase(func(k *gateKit, a *qsaAttentionArgs) { a.rows = 0 })},
		{"qsaAttention/ratio", qsaAttentionCase(func(k *gateKit, a *qsaAttentionArgs) { a.paging.Ratio = 0 })},
		{"hcUpMix/rank", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.rank = 0 })},
		{"hcUpMix/hidden", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.hidden = 0 })},
		{"hcUpMix/streams", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.streams = 2 })},
		{"hcUpMix/rows", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.rows = 0 })},
		{"hcUpMix/dtype", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.dtype = tensor.F16 })},
		{"hcUpMix/rank%64", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.rank = 96 })},
		{"hcUpMix/rank K align", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.dtype = tensor.Q4_K })},
		{"hcUpMix/scale", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) {
			a.input = HCUpMixInputFP32ScaledSilu
			a.scale = float32(math.NaN())
		})},
		{"hcUpMix/F16 input short", hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) {
			a.input = HCUpMixInputF16
			a.x = k.buf(511)
		})},
		{"hcWriteNorm/hidden", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.hidden = 0 })},
		{"hcWriteNorm/streams", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.streams = 2 })},
		{"hcWriteNorm/rows", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.rows = 0 })},
		{"hcWriteNorm/hidden%4", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.hidden = 250 })},
		{"hcWriteNorm/stage", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.stage = HCRestageMode(2) })},
		{"hcWriteNorm/inject dtype", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.injectDType = tensor.F16 })},
		{"hcWriteNorm/QS short", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.qs = k.buf(4095) })},
		{"hcWriteNorm/DS short", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.ds = k.buf(1023) })},
		{"hcWriteNorm/residual short", hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.residual = k.buf(16383) })},
		{"hcNormQuant/hidden", hcNormQuantCase(func(k *gateKit, a *hcNormQuantArgs) { a.hidden = 0 })},
		{"hcNormQuant/streams", hcNormQuantCase(func(k *gateKit, a *hcNormQuantArgs) { a.streams = 2 })},
		{"hcNormQuant/rows", hcNormQuantCase(func(k *gateKit, a *hcNormQuantArgs) { a.rows = 0 })},
		{"hcNormQuant/inject dtype", hcNormQuantCase(func(k *gateKit, a *hcNormQuantArgs) { a.injectDType = tensor.F16 })},
		{"hcNormQuant/QS short", hcNormQuantCase(func(k *gateKit, a *hcNormQuantArgs) { a.qs = k.buf(4095) })},
		{"hcNormQuant/DS short", hcNormQuantCase(func(k *gateKit, a *hcNormQuantArgs) { a.ds = k.buf(1023) })},
		{"hcNormQuantTiled/QS short", hcNormQuantCase(func(k *gateKit, a *hcNormQuantArgs) {
			a.tiled = true
			a.qs = k.buf(4607)
		})},
		{"kvWritePaged/kv dim", kvWriteCase(func(k *gateKit, a *kvWriteArgs) { a.kvDim = 0 })},
		{"kvWritePaged/block size", kvWriteCase(func(k *gateKit, a *kvWriteArgs) { a.blockSize = 0 })},
		{"kvWritePaged/capacity", kvWriteCase(func(k *gateKit, a *kvWriteArgs) { a.capacity = 0 })},
		{"kvWritePaged/dtype", kvWriteCase(func(k *gateKit, a *kvWriteArgs) { a.dtype = tensor.Q4_K })},
		{"attentionPaged/kv heads", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.kvHeads = 0 })},
		{"attentionPaged/heads", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.heads = 0 })},
		{"attentionPaged/head dim", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.headDim = 0 })},
		{"attentionPaged/gqa", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.heads = 3 })},
		{"attentionPaged/kv dim", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.kvDim = 64 })},
		{"attentionPaged/score stride", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.scoreStride = 16 })},
		{"attentionPaged/capacity", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.capacity = 0 })},
		{"attentionPaged/block size", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.blockSize = 0 })},
		{"attentionPaged/dtype", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.dtype = tensor.Q4_K })},
		{"attentionPaged/scale", attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.scale = float32(math.NaN()) })},
		{"blasAttention/rows", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.rows = 0 })},
		{"blasAttention/heads", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.heads = 0 })},
		{"blasAttention/kv heads", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.kvHeads = 0 })},
		{"blasAttention/head dim", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.headDim = 0 })},
		{"blasAttention/gqa", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.heads = 3 })},
		{"blasAttention/kv dim", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.kvDim = 64 })},
		{"blasAttention/capacity", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) {
			a.capacity = 4
			a.blockSize = 4
		})},
		{"blasAttention/head width", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.headDim = 257; a.kvDim = 514 })},
		{"blasAttention/scratch short", blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.scratch = k.buf(25599) })},
		{"prefillPaged/dtype", prefillPagedCase(func(k *gateKit, a *prefillPagedArgs) { a.dtype = tensor.Q4_K })},
		{"splitAttention/missing scratch", splitAttentionCase(func(k *gateKit, a *splitAttentionArgs) { a.partial = nil })},
		{"recurrent/rows", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.rows = 0 })},
		{"recurrent/groups", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.groups = 0 })},
		{"recurrent/heads", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.heads = 0 })},
		{"recurrent/state", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.stateSize = 0 })},
		{"recurrent/kernel", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.kernel = 1 })},
		{"recurrent/inner", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.inner = 500 })},
		{"recurrent/conv dim", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.convDim = 1000 })},
		{"recurrent/state power of two", recurrentCase(func(k *gateKit, a *recurrentArgs) {
			a.stateSize = 192
			a.inner = 768
			a.convDim = 1536
		})},
		{"recurrent/state too wide", recurrentCase(func(k *gateKit, a *recurrentArgs) {
			a.stateSize = 2048
			a.inner = 8192
			a.convDim = 16384
		})},
		{"recurrent/row-split state", recurrentCase(func(k *gateKit, a *recurrentArgs) {
			a.variant = GDNRowSplit
			a.scratch = nil
		})},
		{"recurrent/row-split scratch", recurrentCase(func(k *gateKit, a *recurrentArgs) {
			a.variant = GDNRowSplit
		})},
		{"recurrent/conv kernel", recurrentCase(func(k *gateKit, a *recurrentArgs) {
			a.convApplied = true
			a.kernel = 2
		})},
		{"recurrent/conv width", recurrentCase(func(k *gateKit, a *recurrentArgs) {
			a.convApplied = true
			a.stateSize = 2
			a.heads = 3
			a.groups = 1
			a.inner = 6
			a.convDim = 10
		})},
		{"recurrent/conv offset", recurrentCase(func(k *gateKit, a *recurrentArgs) {
			a.convApplied = true
			a.qkvOff = 8
		})},
		{"recurrent/scratch short", recurrentCase(func(k *gateKit, a *recurrentArgs) { a.scratch = k.buf(32767) })},
		{"hcReplicate/hidden", hcDimsCase("replicate", func(a *hcDims) { a.hidden = 0 })},
		{"hcReplicate/streams", hcDimsCase("replicate", func(a *hcDims) { a.streams = 0 })},
		{"hcReplicate/rows", hcDimsCase("replicate", func(a *hcDims) { a.rows = 0 })},
		{"hcConcat/hidden", hcDimsCase("concat", func(a *hcDims) { a.hidden = 0 })},
		{"hcConcat/streams", hcDimsCase("concat", func(a *hcDims) { a.streams = 0 })},
		{"hcConcat/rows", hcDimsCase("concat", func(a *hcDims) { a.rows = 0 })},
		{"hcNorm/hidden", hcDimsCase("norm", func(a *hcDims) { a.hidden = 0 })},
		{"hcNorm/streams", hcDimsCase("norm", func(a *hcDims) { a.streams = 0 })},
		{"hcNorm/rows", hcDimsCase("norm", func(a *hcDims) { a.rows = 0 })},
		{"hcNormBF16/hidden", hcDimsCase("normBF16", func(a *hcDims) { a.hidden = 0 })},
		{"hcNormBF16/streams", hcDimsCase("normBF16", func(a *hcDims) { a.streams = 0 })},
		{"hcNormBF16/rows", hcDimsCase("normBF16", func(a *hcDims) { a.rows = 0 })},
		{"hcWriteNorm/hidden", hcDimsCase("writeNorm", func(a *hcDims) { a.hidden = 0 })},
		{"hcWriteNorm/streams", hcDimsCase("writeNorm", func(a *hcDims) { a.streams = 0 })},
		{"hcWriteNorm/rows", hcDimsCase("writeNorm", func(a *hcDims) { a.rows = 0 })},
		{"hcNormScales/hidden", hcDimsCase("normScales", func(a *hcDims) { a.hidden = 0 })},
		{"hcNormScales/streams", hcDimsCase("normScales", func(a *hcDims) { a.streams = 0 })},
		{"hcNormScales/rows", hcDimsCase("normScales", func(a *hcDims) { a.rows = 0 })},
		{"hcWriteNormScales/hidden", hcDimsCase("writeNormScales", func(a *hcDims) { a.hidden = 0 })},
		{"hcWriteNormScales/streams", hcDimsCase("writeNormScales", func(a *hcDims) { a.streams = 0 })},
		{"hcWriteNormScales/rows", hcDimsCase("writeNormScales", func(a *hcDims) { a.rows = 0 })},
		{"hcReadMix/hidden", hcDimsCase("readMix", func(a *hcDims) { a.hidden = 0 })},
		{"hcReadMix/streams", hcDimsCase("readMix", func(a *hcDims) { a.streams = 0 })},
		{"hcReadMix/rows", hcDimsCase("readMix", func(a *hcDims) { a.rows = 0 })},
		{"hcWriteCombine/hidden", hcDimsCase("writeCombine", func(a *hcDims) { a.hidden = 0 })},
		{"hcWriteCombine/streams", hcDimsCase("writeCombine", func(a *hcDims) { a.streams = 0 })},
		{"hcWriteCombine/rows", hcDimsCase("writeCombine", func(a *hcDims) { a.rows = 0 })},
		{"hcScaleSilu/elements", hcDimsCase("scaleSilu", func(a *hcDims) { a.hidden = 0 })},
		{"hcUpReadMix/rank", hcDimsCase("upReadMix", func(a *hcDims) { a.hidden = 0 })},
		{"hcUpReadMix/width", hcDimsCase("upReadMix", func(a *hcDims) { a.streams = 0 })},
		{"hcUpReadMix/mixes", hcDimsCase("upReadMix", func(a *hcDims) { a.rows = 0 })},
		{"hcUpReadMixRecon/rank", hcDimsCase("upReadMixRecon", func(a *hcDims) { a.hidden = 0 })},
		{"hcUpReadMixRecon/width", hcDimsCase("upReadMixRecon", func(a *hcDims) { a.streams = 0 })},
		{"hcUpReadMixRecon/mixes", hcDimsCase("upReadMixRecon", func(a *hcDims) { a.rows = 0 })},
		{"hcNormScales/missing bf16", func(k *gateKit) error {
			return k.plan().AddHCNormScalesAt(k.buf(4096), k.buf(4096), nil, k.buf(4096),
				k.buf(4096), k.buf(4096), [9]uint64{}, 64, 4, 2, 1e-6, false)
		}},
		{"hcNormScales/missing scales", func(k *gateKit) error {
			return k.plan().AddHCNormScalesAt(k.buf(4096), k.buf(4096), k.buf(4096), nil,
				k.buf(4096), k.buf(4096), [9]uint64{}, 64, 4, 2, 1e-6, false)
		}},
		{"hcNormScales/missing injection", func(k *gateKit) error {
			return k.plan().AddHCNormScalesAt(k.buf(4096), k.buf(4096), k.buf(4096), k.buf(4096),
				nil, nil, [9]uint64{}, 64, 4, 2, 1e-6, false)
		}},
		{"hcWriteNormScales/missing bf16", func(k *gateKit) error {
			return k.plan().AddHCWriteNormScalesAt(k.buf(4096), k.buf(4096), k.buf(4096),
				k.buf(4096), nil, k.buf(4096), k.buf(4096), k.buf(4096), [9]uint64{},
				64, 4, 2, 1e-6, false)
		}},
		{"hcWriteNormScales/missing scales", func(k *gateKit) error {
			return k.plan().AddHCWriteNormScalesAt(k.buf(4096), k.buf(4096), k.buf(4096),
				k.buf(4096), k.buf(4096), nil, k.buf(4096), k.buf(4096), [9]uint64{},
				64, 4, 2, 1e-6, false)
		}},
		{"hcUpReadMixRecon/missing residual", func(k *gateKit) error {
			return k.plan().AddHCUpReadMixReconAt(k.buf(4096), k.buf(4096), nil, k.buf(4096),
				k.buf(4096), k.buf(4096), k.buf(4096), [8]uint64{}, 64, 64, 4, 2)
		}},
		{"hcUpReadMixRecon/missing scales", func(k *gateKit) error {
			return k.plan().AddHCUpReadMixReconAt(k.buf(4096), k.buf(4096), k.buf(4096), nil,
				k.buf(4096), k.buf(4096), k.buf(4096), [8]uint64{}, 64, 64, 4, 2)
		}},
		{"moeGateUp/hidden", moeGateUpCase(false, func(a *moeGroupedArgs) { a.hidden = 0 })},
		{"moeGateUp/ffn", moeGateUpCase(false, func(a *moeGroupedArgs) { a.ffn = 0 })},
		{"moeGateUp/rows", moeGateUpCase(false, func(a *moeGroupedArgs) { a.rows = 0 })},
		{"moeGateUp/experts", moeGateUpCase(false, func(a *moeGroupedArgs) { a.experts = 0 })},
		{"moeGateUp/used", moeGateUpCase(false, func(a *moeGroupedArgs) { a.used = 0 })},
		{"moeGateUp/used above experts", moeGateUpCase(false, func(a *moeGroupedArgs) { a.used = 16 })},
		{"moeGateUp/dtype", moeGateUpCase(false, func(a *moeGroupedArgs) { a.dtype = tensor.DType(200) })},
		{"moeGateUpWS/hidden", moeGateUpCase(true, func(a *moeGroupedArgs) { a.hidden = 0 })},
		{"moeGateUpWS/ffn", moeGateUpCase(true, func(a *moeGroupedArgs) { a.ffn = 0 })},
		{"moeGateUpWS/rows", moeGateUpCase(true, func(a *moeGroupedArgs) { a.rows = 0 })},
		{"moeGateUpWS/experts", moeGateUpCase(true, func(a *moeGroupedArgs) { a.experts = 0 })},
		{"moeGateUpWS/used", moeGateUpCase(true, func(a *moeGroupedArgs) { a.used = 0 })},
		{"moeGateUpWS/used above experts", moeGateUpCase(true, func(a *moeGroupedArgs) { a.used = 16 })},
		{"moeGateUpWS/dtype", moeGateUpCase(true, func(a *moeGroupedArgs) { a.dtype = tensor.DType(200) })},
		{"moeDown/ffn", moeDownCase(false, func(a *moeGroupedArgs) { a.ffn = 0 })},
		{"moeDown/hidden", moeDownCase(false, func(a *moeGroupedArgs) { a.hidden = 0 })},
		{"moeDown/rows", moeDownCase(false, func(a *moeGroupedArgs) { a.rows = 0 })},
		{"moeDown/experts", moeDownCase(false, func(a *moeGroupedArgs) { a.experts = 0 })},
		{"moeDown/used", moeDownCase(false, func(a *moeGroupedArgs) { a.used = 0 })},
		{"moeDown/used above experts", moeDownCase(false, func(a *moeGroupedArgs) { a.used = 16 })},
		{"moeDown/dtype", moeDownCase(false, func(a *moeGroupedArgs) { a.dtype = tensor.DType(200) })},
		{"moeDownWS/ffn", moeDownCase(true, func(a *moeGroupedArgs) { a.ffn = 0 })},
		{"moeDownWS/hidden", moeDownCase(true, func(a *moeGroupedArgs) { a.hidden = 0 })},
		{"moeDownWS/rows", moeDownCase(true, func(a *moeGroupedArgs) { a.rows = 0 })},
		{"moeDownWS/experts", moeDownCase(true, func(a *moeGroupedArgs) { a.experts = 0 })},
		{"moeDownWS/used", moeDownCase(true, func(a *moeGroupedArgs) { a.used = 0 })},
		{"moeDownWS/used above experts", moeDownCase(true, func(a *moeGroupedArgs) { a.used = 16 })},
		{"moeDownWS/dtype", moeDownCase(true, func(a *moeGroupedArgs) { a.dtype = tensor.DType(200) })},
		{"moeGateUpQ8/hidden", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.hidden = 0 })},
		{"moeGateUpQ8/ffn", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.ffn = 0 })},
		{"moeGateUpQ8/rows", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.rows = 0 })},
		{"moeGateUpQ8/experts", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.experts = 0 })},
		{"moeGateUpQ8/used", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.used = 0 })},
		{"moeGateUpQ8/used above experts", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.used = 16 })},
		{"moeGateUpQ8/norm tile short", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.normQ8 = k.buf(1023) })},
		{"moeGateUpQ8/norm scales short", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.normDS = k.buf(255) })},
		{"moeGateUpQ8/dtype", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.dtype = tensor.Q4_K })},
		{"moeGateUpQ8/K alignment", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.hidden = 192 })},
		{"moeGateUpQ8/output width", moeGateUpQ8Case(func(k *gateKit, a *moeQ8Args) { a.ffn = 192 })},
		{"moeDownQ8/ffn", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.ffn = 0 })},
		{"moeDownQ8/hidden", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.hidden = 0 })},
		{"moeDownQ8/rows", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.rows = 0 })},
		{"moeDownQ8/experts", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.experts = 0 })},
		{"moeDownQ8/used", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.used = 0 })},
		{"moeDownQ8/used above experts", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.used = 16 })},
		{"moeDownQ8/activation tile short", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.actQ8 = k.buf(2047) })},
		{"moeDownQ8/activation scales short", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.actDS = k.buf(511) })},
		{"moeDownQ8/dtype", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.dtype = tensor.Q4_K })},
		{"moeDownQ8/K alignment", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.ffn = 192 })},
		{"moeDownQ8/output width", moeDownQ8Case(func(k *gateKit, a *moeQ8Args) { a.hidden = 192 })},
		{"moeGateUpMMQ/hidden", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.hidden = 0 })},
		{"moeGateUpMMQ/ffn", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.ffn = 0 })},
		{"moeGateUpMMQ/rows", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.rows = 0 })},
		{"moeGateUpMMQ/experts", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.experts = 0 })},
		{"moeGateUpMMQ/used", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.used = 0 })},
		{"moeGateUpMMQ/used above experts", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.used = 16 })},
		{"moeGateUpMMQ/tile", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.tileJ = 48 })},
		{"moeGateUpMMQ/dtype", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.dtype = tensor.F16 })},
		{"moeGateUpMMQ/K alignment", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.hidden = 192 })},
		{"moeGateUpMMQ/output width", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.ffn = 192 })},
		{"moeGateUpMMQ/norm tile short", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.normQ8 = k.buf(1023) })},
		{"moeGateUpMMQ/norm scales short", moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.normDS = k.buf(255) })},
		{"moeDownMMQ/ffn", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.ffn = 0 })},
		{"moeDownMMQ/hidden", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.hidden = 0 })},
		{"moeDownMMQ/rows", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.rows = 0 })},
		{"moeDownMMQ/experts", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.experts = 0 })},
		{"moeDownMMQ/used", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.used = 0 })},
		{"moeDownMMQ/used above experts", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.used = 16 })},
		{"moeDownMMQ/tile", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.tileJ = 48 })},
		{"moeDownMMQ/dtype", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.dtype = tensor.F16 })},
		{"moeDownMMQ/K alignment", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.ffn = 192 })},
		{"moeDownMMQ/output width", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.hidden = 192 })},
		{"moeDownMMQ/activation tile short", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.actQ8 = k.buf(2047) })},
		{"moeDownMMQ/activation scales short", moeDownMMQCase(func(k *gateKit, a *moeMMQArgs) { a.actDS = k.buf(511) })},
		{"moeRouteSelected/rows", moeRouteSelectedCase(func(a *moeSelectedArgs) { a.rows = 0 })},
		{"moeRouteSelected/experts", moeRouteSelectedCase(func(a *moeSelectedArgs) { a.experts = 0 })},
		{"moeRouteSelected/used", moeRouteSelectedCase(func(a *moeSelectedArgs) { a.used = 0 })},
		{"moeRouteSelected/used above experts", moeRouteSelectedCase(func(a *moeSelectedArgs) { a.used = 16 })},
		{"moeRouteSelected/expert count", moeRouteSelectedCase(func(a *moeSelectedArgs) { a.experts = 2048 })},
		{"moeReduce/hidden", moeReduceCase(func(k *gateKit, a *moeSelectedArgs) { a.hidden = 0 })},
		{"moeReduce/rows", moeReduceCase(func(k *gateKit, a *moeSelectedArgs) { a.rows = 0 })},
		{"moeReduce/used", moeReduceCase(func(k *gateKit, a *moeSelectedArgs) { a.used = 0 })},
		{"moeReduce/partial shared", func(k *gateKit) error {
			buf := func() *Buffer { return k.buf(1 << 20) }
			return k.plan().AddMoEReduceSharedAddMode(buf(), buf(), buf(), buf(), nil, nil,
				128, 4, 2, false, tensor.F32, 0)
		}},
		{"moeSharedAdd/hidden", moeSharedAddCase(func(a *moeSelectedArgs) { a.hidden = 0 })},
		{"moeSharedAdd/rows", moeSharedAddCase(func(a *moeSelectedArgs) { a.rows = 0 })},
		{"moeGateUpSelected/hidden", moeGateUpSelectedCase(func(a *moeSelectedArgs) { a.hidden = 0 })},
		{"moeGateUpSelected/ffn", moeGateUpSelectedCase(func(a *moeSelectedArgs) { a.ffn = 0 })},
		{"moeGateUpSelected/rows", moeGateUpSelectedCase(func(a *moeSelectedArgs) { a.rows = 0 })},
		{"moeGateUpSelected/used", moeGateUpSelectedCase(func(a *moeSelectedArgs) { a.used = 0 })},
		{"moeGateUpSelected/experts", moeGateUpSelectedCase(func(a *moeSelectedArgs) { a.experts = 0 })},
		{"moeGateUpSelected/used above experts", moeGateUpSelectedCase(func(a *moeSelectedArgs) { a.used = 16 })},
		{"moeDownSelected/ffn", moeDownSelectedCase(func(a *moeSelectedArgs) { a.ffn = 0 })},
		{"moeDownSelected/hidden", moeDownSelectedCase(func(a *moeSelectedArgs) { a.hidden = 0 })},
		{"moeDownSelected/rows", moeDownSelectedCase(func(a *moeSelectedArgs) { a.rows = 0 })},
		{"moeDownSelected/used", moeDownSelectedCase(func(a *moeSelectedArgs) { a.used = 0 })},
		{"moeDownSelected/experts", moeDownSelectedCase(func(a *moeSelectedArgs) { a.experts = 0 })},
		{"moeDownSelected/used above experts", moeDownSelectedCase(func(a *moeSelectedArgs) { a.used = 16 })},
		{"moeGateUpF16/hidden", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.hidden = 0 })},
		{"moeGateUpF16/ffn", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.ffn = 0 })},
		{"moeGateUpF16/rows", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.rows = 0 })},
		{"moeGateUpF16/experts", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.experts = 0 })},
		{"moeGateUpF16/used", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.used = 0 })},
		{"moeGateUpF16/used above experts", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.used = 16 })},
		{"moeGateUpF16/dtype", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.dtype = tensor.DType(200) })},
		{"moeGateUpF16/K width", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.hidden = 192 })},
		{"moeGateUpF16/N width", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.ffn = 192 })},
		{"moeGateUpF16/norm tile short", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.norm = k.buf(2047) })},
		{"moeGateUpF16/out tile short", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.out = k.buf(4095) })},
		{"moeGateUpF16/tiles without flag", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.tiles = k.buf(1 << 20) })},
		{"moeGateUpF16/tiled without tiles", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.flags |= MoEFlagF16Tiles })},
		{"moeGateUpF16/tiled and reference", moeGateUpF16Case(true, func(k *gateKit, a *moeF16Args) { a.flags |= MoEF16FlagReference })},
		{"moeGateUpF16/wide without tiles", moeGateUpF16Case(false, func(k *gateKit, a *moeF16Args) { a.flags |= MoEF16FlagWide })},
		{"moeGateUpF16Tiles/missing tiles", func(k *gateKit) error {
			big := func() *Buffer { return k.buf(1 << 20) }
			return k.plan().AddMoEGateUpF16Tiles(big(), big(), big(), big(), big(), big(),
				big(), nil, 256, 256, 4, 8, 2, tensor.Q4_K, 0)
		}},
		{"moeDownF16/ffn", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.ffn = 0 })},
		{"moeDownF16/hidden", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.hidden = 0 })},
		{"moeDownF16/rows", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.rows = 0 })},
		{"moeDownF16/experts", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.experts = 0 })},
		{"moeDownF16/used", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.used = 0 })},
		{"moeDownF16/used above experts", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.used = 16 })},
		{"moeDownF16/dtype", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.dtype = tensor.DType(200) })},
		{"moeDownF16/K width", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.ffn = 192 })},
		{"moeDownF16/N width", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.hidden = 64 })},
		{"moeDownF16/activation tile short", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.act = k.buf(4095) })},
		{"moeDownF16/output tile short", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.out = k.buf(8191) })},
		{"moeDownF16/tiles without flag", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.tiles = k.buf(1 << 20) })},
		{"moeDownF16/tiled without tiles", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.flags |= MoEFlagF16Tiles })},
		{"moeDownF16/tiled and reference", moeDownF16Case(true, func(k *gateKit, a *moeF16Args) { a.flags |= MoEF16FlagReference })},
		{"moeDownF16/wide without tiles", moeDownF16Case(false, func(k *gateKit, a *moeF16Args) { a.flags |= MoEF16FlagWide })},
		{"moeDownF16/wide hidden width", moeDownF16Case(true, func(k *gateKit, a *moeF16Args) {
			a.flags |= MoEF16FlagWide
			a.hidden = 128
		})},
		{"moeDownF16Tiles/missing tiles", func(k *gateKit) error {
			big := func() *Buffer { return k.buf(1 << 20) }
			return k.plan().AddMoEDownF16Tiles(big(), big(), big(), big(), big(), big(),
				big(), nil, 256, 256, 4, 8, 2, tensor.Q4_K, 0)
		}},
		{"moeReduceHC/hidden", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.hidden = 0 })},
		{"moeReduceHC/streams", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.streams = 2 })},
		{"moeReduceHC/rows", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.rows = 0 })},
		{"moeReduceHC/used", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.used = 0 })},
		{"moeReduceHC/stage", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.stage = HCRestageMode(2) })},
		{"moeReduceHC/shared gate dtype", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.sharedGateDType = tensor.F16 })},
		{"moeReduceHC/inject dtype", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.injectDType = tensor.F16 })},
		{"moeReduceHC/tiled QS short", moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) {
			a.layout = Q8TiledLayout
			a.qs = k.buf(18431)
		})},
		{"attn/n_in=0", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.nIn = 0 })},
		{"attn/n_out=0", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.nOut = 0 })},
		{"attn/rows=0", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.rows = 0 })},
		{"attn/unsupported dtype", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.dtype = unknown })},
		{"attn/K%64", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.nIn = 200 })},
		{"attn/N%256", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.nOut = 192 })},
		{"attn/rows<128", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.rows = 64 })},
		{"attn/displacement", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.displacement = 1 << 25 })},
		{"attn/weight short", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.weight = k.buf(a.weightBytes - 1) })},
		{"attn/activation short", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.activation = k.buf(a.activationBytes - 1) })},
		{"attnNorm/head dim", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.headDim = 0 })},
		{"attnNorm/head dim tile", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.headDim = 192 })},
		{"attnNorm/rot dim odd", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.rotDim = 33 })},
		{"attnNorm/head stride", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.headStride = 32 })},
		{"attnNorm/n_out stride", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) {
			a.headDim = 128
			a.headStride = 192
		})},
		{"attnNorm/epsilon", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.epsilon = 0 })},
		{"attnNorm/rope base", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.ropeBase = -1 })},
		{"attnNorm/norm weight short", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.normWeight = k.buf(a.normBytes - 1) })},
		{"attnNorm/output short", attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.output = k.buf(a.outputBytes - 1) })},
		{"attnKey/block size", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.blockSize = 0 })},
		{"attnKey/capacity", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.capacity = 64 })},
		{"attnKey/pool dtype", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.poolDType = unknown })},
		{"attnKey/pool short", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.output = k.buf(a.poolBytes - 1) })},
		{"attnKey/table short", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.table = k.buf(a.tableBytes - 1) })},
		{"attnKey/head dim", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.headDim = 0 })},
		{"attnKey/rot dim odd", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.rotDim = 33 })},
		{"attnKey/epsilon", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.epsilon = 0 })},
		{"attnKey/norm weight short", attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.normWeight = k.buf(a.normBytes - 1) })},
		{"attnValue/pool short", attnCase(AttentionProjectionValue, func(k *gateKit, a *attnArgs) { a.output = k.buf(a.poolBytes - 1) })},
		{"gemm/n_in=0", gemmCase(func(k *gateKit, a *gemmArgs) { a.nIn = 0 })},
		{"gemm/n_out=0", gemmCase(func(k *gateKit, a *gemmArgs) { a.nOut = 0 })},
		{"gemm/batch=0", gemmCase(func(k *gateKit, a *gemmArgs) { a.batch = 0 })},
		{"gemm/weight short", gemmCase(func(k *gateKit, a *gemmArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"gemm/input short", gemmCase(func(k *gateKit, a *gemmArgs) { a.x = k.buf(a.xBytes - 1) })},
		{"gemm/output short", gemmCase(func(k *gateKit, a *gemmArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"gemmPath/n_in=0", gemmPathCase(func(k *gateKit, a *gemmArgs) { a.nIn = 0 })},
		{"gemmPath/batch=0", gemmPathCase(func(k *gateKit, a *gemmArgs) { a.batch = 0 })},
		{"gemmPath/unknown path", gemmPathCase(func(k *gateKit, a *gemmArgs) { a.path = route.GemmPath(9) })},
		{"gemmPath/unsupported dtype", gemmPathCase(func(k *gateKit, a *gemmArgs) { a.dtype = unknown })},
		{"gemmPath/legacy flag shape", gemmPathCase(func(k *gateKit, a *gemmArgs) {
			a.dtype = tensor.F32
			a.path = route.GemmF32Native
			a.flags = GemmFlagRouterLegacy
		})},
		{"gemmPath/wide F16 dtype", gemmPathCase(func(k *gateKit, a *gemmArgs) {
			a.dtype = unknown
			wideF16(k, a)
		})},
		{"gemmPath/wide F16 K%64", gemmPathCase(func(k *gateKit, a *gemmArgs) {
			a.nIn = 200
			wideF16(k, a)
		})},
		{"gemmPath/wide F16 N%128", gemmPathCase(func(k *gateKit, a *gemmArgs) {
			a.nOut = 192
			wideF16(k, a)
		})},
		{"gemmPath/wide F16 rows", gemmPathCase(func(k *gateKit, a *gemmArgs) {
			wideF16(k, a)
			a.batch = 64
		})},
		{"gemmPath/weight short", gemmPathCase(func(k *gateKit, a *gemmArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"gemmPath/output short", gemmPathCase(func(k *gateKit, a *gemmArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"blas/n_in=0", blasCase(func(k *gateKit, a *blasArgs) { a.nIn = 0 })},
		{"blas/batch=0", blasCase(func(k *gateKit, a *blasArgs) { a.batch = 0 })},
		{"blas/weight short", blasCase(func(k *gateKit, a *blasArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"blas/activation short", blasCase(func(k *gateKit, a *blasArgs) { a.x16 = k.buf(a.x16Bytes - 1) })},
		{"blas/scratch short", blasCase(func(k *gateKit, a *blasArgs) { a.out16 = k.buf(a.out16Bytes - 1) })},
		{"blas/output short", blasCase(func(k *gateKit, a *blasArgs) { a.out = k.buf(a.outBytes - 1) })},
		{"blas/misaligned weight offset", blasCase(func(k *gateKit, a *blasArgs) { a.wOff = 1 })},

		{"mmq/n_in=0", mmqCase(func(k *gateKit, a *mmqArgs) { a.nIn = 0 })},
		{"mmq/n_out=0", mmqCase(func(k *gateKit, a *mmqArgs) { a.nOut = 0 })},
		{"mmq/batch=0", mmqCase(func(k *gateKit, a *mmqArgs) { a.batch = 0 })},
		{"mmq/unsupported dtype", mmqCase(func(k *gateKit, a *mmqArgs) { a.dtype = tensor.F16 })},
		{"mmq/K alignment", mmqCase(func(k *gateKit, a *mmqArgs) { a.nIn = 128 })},
		{"mmq/weight short", mmqCase(func(k *gateKit, a *mmqArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"mmq/digits short", mmqCase(func(k *gateKit, a *mmqArgs) { a.qs = k.buf(a.qsBytes - 1) })},
		{"mmq/scales short", mmqCase(func(k *gateKit, a *mmqArgs) { a.ds = k.buf(a.dsBytes - 1) })},
		{"mmq/output short", mmqCase(func(k *gateKit, a *mmqArgs) { a.out = k.buf(a.outBytes - 1) })},

		{"tiledMmq/dtype", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.dtype = tensor.F16 })},
		{"tiledMmq/n_in=0", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.nIn = 0 })},
		{"tiledMmq/K%128", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.nIn = 192 })},
		{"tiledMmq/N%128", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.nOut = 96 })},
		{"tiledMmq/rows<64", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.batch = 32 })},
		{"tiledMmq/misaligned weight offset", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.wOff = 8 })},
		{"tiledMmq/misaligned activation offset", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.xTiledOff = 8 })},
		{"tiledMmq/weight short", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.w = k.buf(a.wBytes - 1) })},
		{"tiledMmq/activation short", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.xTiled = k.buf(a.xTiledBytes - 1) })},
		{"tiledMmq/output short", tiledMmqCase(false, func(k *gateKit, a *tiledMmqArgs) { a.out = k.buf(a.outBytes - 1) })},
		{"tiledMmqSilu/rows<96", tiledMmqCase(true, func(k *gateKit, a *tiledMmqArgs) { a.batch = 64 })},
		{"tiledMmqSilu/misaligned output offset", tiledMmqCase(true, func(k *gateKit, a *tiledMmqArgs) { a.outOff = 8 })},

		{"f16Act/n_in=0", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.nIn = 0 })},
		{"f16Act/batch=0", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.batch = 0 })},
		{"f16Act/unsupported dtype", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.dtype = unknown })},
		{"f16Act/K%64", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.nIn = 200 })},
		{"f16Act/N%128", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.nOut = 192 })},
		{"f16Act/rows<128", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.batch = 64 })},
		{"f16Act/channel tile", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.channelTile = 64 })},
		{"f16Act/thread count", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.threads = 128 })},
		{"f16Act/256-tile N%256", f16ActCase(false, func(k *gateKit, a *f16ActArgs) {
			a.channelTile = 256
			a.nOut = 384
		})},
		{"f16Act/activation short", f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.x16 = k.buf(a.x16Bytes - 1) })},
		{"ssmConv/n_in=0", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.nIn = 0 })},
		{"ssmConv/unsupported dtype", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.dtype = unknown })},
		{"ssmConv/N%256", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.nOut = 192 })},
		{"ssmConv/K%64", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.nIn = 200 })},
		{"ssmConv/rows<128", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.batch = 64 })},
		{"ssmConv/misaligned conv output offset", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.convOutOff = 8 })},
		{"ssmConv/misaligned raw output offset", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.rawOutOff = 8 })},
		{"ssmConv/misaligned tap offset", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.convOff = 8 })},
		{"ssmConv/activation short", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.x16 = k.buf(a.x16Bytes - 1) })},
		{"ssmConv/conv output short", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.convOut = k.buf(a.outBytes - 1) })},
		{"ssmConv/raw output short", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.rawOut = k.buf(a.outBytes - 1) })},
		{"ssmConv/taps short", f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.convWeights = k.buf(a.tapBytes - 1) })},
	}
}

type gemmArgs struct {
	w, x, out                *Buffer
	wOff, xOff, outOff       uint64
	nIn, nOut, batch         int64
	dtype                    tensor.DType
	path                     route.GemmPath
	flags                    uint32
	schedule                 route.F32RouterSchedule
	wBytes, xBytes, outBytes uint64
}

func gemmPathCase(mutate func(k *gateKit, a *gemmArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := gemmArgs{
			nIn: 256, nOut: 64, batch: 4, dtype: tensor.F16, path: route.GemmWMMA,
			wBytes: 512 * 64, xBytes: 4 * 256 * 4, outBytes: 4 * 64 * 4,
		}
		a.w, a.x, a.out = k.buf(a.wBytes), k.buf(a.xBytes), k.buf(a.outBytes)
		mutate(k, &a)
		return k.plan().AddGemmPathFlagsScheduleAt(a.w, a.wOff, a.x, a.xOff, a.out, a.outOff,
			a.nIn, a.nOut, a.batch, a.dtype, a.path, a.flags, a.schedule)
	}
}

func wideF16(k *gateKit, a *gemmArgs) {
	a.path = route.GemmF16
	a.batch = 128
	a.w = k.buf(512 * 64)
	a.x = k.buf(128 * uint64(a.nIn) * 4)
	a.out = k.buf(128 * uint64(a.nOut) * 4)
}

func gemmCase(mutate func(k *gateKit, a *gemmArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := gemmArgs{
			nIn: 256, nOut: 64, batch: 4, dtype: tensor.F16, path: route.GemmWMMA,
			wBytes: 512 * 64, xBytes: 4 * 256 * 4, outBytes: 4 * 64 * 4,
		}
		a.w, a.x, a.out = k.buf(a.wBytes), k.buf(a.xBytes), k.buf(a.outBytes)
		mutate(k, &a)
		return k.plan().AddGemmPathFlagsScheduleAt(a.w, a.wOff, a.x, a.xOff, a.out, a.outOff,
			a.nIn, a.nOut, a.batch, a.dtype, a.path, a.flags, a.schedule)
	}
}

type blasArgs struct {
	w, x16, out16, out                     *Buffer
	wOff, outOff                           uint64
	nIn, nOut, batch                       int64
	wBytes, x16Bytes, out16Bytes, outBytes uint64
}

func blasCase(mutate func(k *gateKit, a *blasArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := blasArgs{
			nIn: 256, nOut: 64, batch: 4,
			wBytes: 512 * 64, x16Bytes: 4 * 256 * 2, out16Bytes: 64 * 4 * 2,
			outBytes: 4 * 64 * 4,
		}
		a.w, a.x16, a.out16, a.out = k.buf(a.wBytes), k.buf(a.x16Bytes),
			k.buf(a.out16Bytes), k.buf(a.outBytes)
		mutate(k, &a)
		return k.plan().AddGemmBlasAt(a.w, a.wOff, a.x16, a.out16, a.out, a.outOff,
			a.nIn, a.nOut, a.batch)
	}
}

type mmqArgs struct {
	w, qs, ds, out                     *Buffer
	wOff, qsOff, dsOff, outOff         uint64
	nIn, nOut, batch                   int64
	dtype                              tensor.DType
	wBytes, qsBytes, dsBytes, outBytes uint64
}

func mmqCase(mutate func(k *gateKit, a *mmqArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := mmqArgs{
			nIn: 256, nOut: 64, batch: 4, dtype: tensor.Q4_K,
			wBytes: 144 * 64, qsBytes: 4 * 256, dsBytes: 4 * 8 * 8, outBytes: 4 * 64 * 4,
		}
		a.w, a.qs, a.ds, a.out = k.buf(a.wBytes), k.buf(a.qsBytes),
			k.buf(a.dsBytes), k.buf(a.outBytes)
		mutate(k, &a)
		decision, err := route.ResolveMMQDirectDecision(a.dtype, a.nIn, a.nOut, a.batch, 0, 0)
		if err != nil {
			return err
		}
		return k.plan().AddGemmMmqDecisionAt(a.w, a.wOff, a.qs, a.qsOff, a.ds, a.dsOff,
			a.out, a.outOff, a.nIn, a.nOut, a.batch, a.dtype, decision)
	}
}

type tiledMmqArgs struct {
	w, xTiled, out                *Buffer
	wOff, xTiledOff, outOff       uint64
	nIn, nOut, batch              int64
	dtype                         tensor.DType
	scale                         float32
	wBytes, xTiledBytes, outBytes uint64
}

func tiledMmqCase(silu bool, mutate func(k *gateKit, a *tiledMmqArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		tiled, err := Q8TiledLayoutBytes(64, 256)
		if err != nil {
			k.t.Fatalf("tiled bytes: %v", err)
		}
		outElement := uint64(4)
		batch := int64(64)
		if silu {
			outElement = 2
			batch = 96
		}
		a := tiledMmqArgs{
			nIn: 256, nOut: 128, batch: batch, dtype: tensor.Q8_0, scale: 1,
			wBytes: 272 * 128, xTiledBytes: tiled,
			outBytes: uint64(batch) * 128 * outElement,
		}
		a.w, a.xTiled, a.out = k.buf(a.wBytes), k.buf(a.xTiledBytes), k.buf(a.outBytes)
		mutate(k, &a)
		if silu {
			decision, err := route.ResolveMMQDirectDecision(tensor.Q8_0, a.nIn, a.nOut, a.batch, 0, 0)
			if err != nil {
				return err
			}
			return k.plan().AddGemmMmqHcSiluF16At(a.w, a.wOff, a.xTiled, a.xTiledOff,
				a.out, a.outOff, a.nIn, a.nOut, a.batch, a.scale, decision)
		}
		decision, err := route.ResolveMMQDirectDecision(a.dtype, a.nIn, a.nOut, a.batch, 0, 0)
		if err != nil {
			return err
		}
		return k.plan().AddGemmMmqTiledAt(a.w, a.wOff, a.xTiled, a.xTiledOff,
			a.out, a.outOff, a.nIn, a.nOut, a.batch, a.dtype, decision)
	}
}

type f16ActArgs struct {
	w, x16, out                          *Buffer
	wOff, x16Off, outOff                 uint64
	nIn, nOut, batch                     int64
	dtype                                tensor.DType
	channelTile, threads                 uint32
	variant                              GemmF16Variant
	convOut, rawOut, convWeights         *Buffer
	convOutOff, rawOutOff, convOff       uint64
	wBytes, x16Bytes, outBytes, tapBytes uint64
}

func f16ActCase(ssm bool, mutate func(k *gateKit, a *f16ActArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := f16ActArgs{
			nIn: 256, nOut: 256, batch: 128, dtype: tensor.F16,
			channelTile: 256, threads: 512,
			variant: GemmF16Default,
			wBytes:  512 * 256, x16Bytes: 128 * 256 * 2, outBytes: 128 * 256 * 4,
			tapBytes: 256 * 4 * 4,
		}
		a.w, a.x16, a.out = k.buf(a.wBytes), k.buf(a.x16Bytes), k.buf(a.outBytes)
		if ssm {
			a.convOut, a.rawOut = k.buf(a.outBytes), k.buf(a.outBytes)
			a.convWeights = k.buf(a.tapBytes)
		}
		mutate(k, &a)
		if ssm {
			return k.plan().AddGemmF16ActSSMConvAt(a.w, a.wOff, a.x16, a.x16Off,
				a.convOut, a.convOutOff, a.rawOut, a.rawOutOff, a.convWeights, a.convOff,
				a.nIn, a.nOut, a.batch, a.dtype, a.variant)
		}
		return k.plan().AddGemmF16ActRasterAt(a.w, a.wOff, a.x16, a.x16Off, a.out, a.outOff,
			a.nIn, a.nOut, a.batch, a.dtype, a.channelTile, a.threads, a.variant, false)
	}
}

type attnArgs struct {
	weight, activation, output                                                  *Buffer
	weightOff, activationOff, outputOff                                         uint64
	normWeight, table                                                           *Buffer
	normOff, tableOff                                                           uint64
	nIn, nOut, rows                                                             int64
	dtype                                                                       tensor.DType
	mode                                                                        AttentionProjectionMode
	headDim, headStride, rotDim                                                 int64
	epsilon, ropeBase                                                           float32
	displacement                                                                uint32
	blockSize                                                                   int
	capacity                                                                    int64
	poolDType                                                                   tensor.DType
	variant                                                                     GemmF16Variant
	weightBytes, activationBytes, outputBytes, normBytes, tableBytes, poolBytes uint64
}

func attnCase(mode AttentionProjectionMode, mutate func(k *gateKit, a *attnArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := attnArgs{
			nIn: 256, nOut: 256, rows: 128, dtype: tensor.F16,
			mode: mode, headDim: 64, headStride: 64, rotDim: 32,
			epsilon: 1e-6, ropeBase: 10000, displacement: 0,
			blockSize: 16, capacity: 256, poolDType: tensor.F16,
			variant:         GemmF16Default,
			weightBytes:     512 * 256,
			activationBytes: 128 * 256 * 2,
			outputBytes:     128 * 256 * 4,
			normBytes:       64 * 4,
			tableBytes:      16 * 4,
			poolBytes:       16 * 16 * 256 * 2,
		}
		if mode == AttentionProjectionValue {
			// the value projection carries no head layout
			a.headDim, a.headStride, a.rotDim = 0, 0, 0
		}
		a.weight, a.activation = k.buf(a.weightBytes), k.buf(a.activationBytes)
		a.output = k.buf(a.outputBytes)
		if mode == AttentionProjectionNormRope || mode == AttentionProjectionKey {
			a.normWeight = k.buf(a.normBytes)
		}
		if mode == AttentionProjectionKey || mode == AttentionProjectionValue {
			a.table = k.buf(a.tableBytes)
		}
		mutate(k, &a)
		return k.plan().AddGemmF16AttnAt(AttentionProjectionArgs{
			Weight: a.weight, Activation: a.activation, Output: a.output,
			WeightOff: a.weightOff, ActivationOff: a.activationOff, OutputOff: a.outputOff,
			NormWeight: a.normWeight, NormOff: a.normOff,
			Table: a.table, TableOff: a.tableOff,
			NIn: a.nIn, NOut: a.nOut, Rows: a.rows, DType: a.dtype,
			Mode: a.mode, HeadDim: a.headDim, HeadStride: a.headStride, RotDim: a.rotDim,
			Epsilon: a.epsilon, RoPEBase: a.ropeBase, Displacement: a.displacement,
			BlockSize: a.blockSize, Capacity: a.capacity, PoolDType: a.poolDType,
			Variant: a.variant,
		})
	}
}

type qsaIndexerArgs struct {
	rawK, norm, tail, pool, table *Buffer
	dim, rotDim, rows             int64
	epsilon, ropeBase             float32
	paging                        QSAPaging
}

func qsaIndexerCase(mutate func(k *gateKit, a *qsaIndexerArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := qsaIndexerArgs{
			dim: 64, rotDim: 32, rows: 4, epsilon: 1e-6, ropeBase: 10000,
			paging: QSAPaging{BlockSize: 16, Capacity: 32, Ratio: 8, DType: tensor.F16},
		}
		a.rawK, a.norm, a.tail = k.buf(1024), k.buf(256), k.buf(1792)
		a.pool, a.table = k.buf(512), k.buf(8)
		mutate(k, &a)
		return k.plan().AddQSAIndexerWrite(QSAIndexerWriteArgs{
			RawK: a.rawK, Norm: a.norm, Tail: a.tail, Pool: a.pool, Table: a.table,
			Dim: a.dim, RotDim: a.rotDim, Rows: a.rows,
			Epsilon: a.epsilon, RoPEBase: a.ropeBase, Paging: a.paging,
		})
	}
}

type qsaSelectArgs struct {
	query, pool, table, selected, scratch *Buffer
	heads, dim, budget, rows              int64
	paging                                QSAPaging
}

func qsaSelectCase(mutate func(k *gateKit, a *qsaSelectArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := qsaSelectArgs{
			heads: 2, dim: 64, budget: 4, rows: 4,
			paging: QSAPaging{BlockSize: 16, Capacity: 32, Ratio: 8, DType: tensor.F16},
		}
		a.query, a.pool, a.table = k.buf(2048), k.buf(512), k.buf(8)
		a.selected, a.scratch = k.buf(64), k.buf(64)
		mutate(k, &a)
		return k.plan().AddQSASelect(QSASelectArgs{
			Query: a.query, Pool: a.pool, Table: a.table,
			Selected: a.selected, Scratch: a.scratch,
			Heads: a.heads, Dim: a.dim, Budget: a.budget, Rows: a.rows,
			Paging: a.paging,
		})
	}
}

type qsaAttentionArgs struct {
	query, keyPool, valuePool, output, table, selected *Buffer
	kvHeads, heads, dim, budget, rows                  int64
	scale                                              float32
	paging                                             QSAPaging
	variant                                            QSAVariant
}

func qsaAttentionCase(mutate func(k *gateKit, a *qsaAttentionArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := qsaAttentionArgs{
			kvHeads: 2, heads: 2, dim: 64, budget: 4, rows: 4, scale: 1,
			paging:  QSAPaging{BlockSize: 16, Capacity: 32, Ratio: 8, DType: tensor.F16},
			variant: QSADefault,
		}
		a.query, a.keyPool, a.valuePool = k.buf(4096), k.buf(8192), k.buf(8192)
		a.output, a.table, a.selected = k.buf(2048), k.buf(8), k.buf(64)
		mutate(k, &a)
		return k.plan().AddQSAAttention(QSAAttentionArgs{
			Query: a.query, KeyPool: a.keyPool, ValuePool: a.valuePool,
			Output: a.output, Table: a.table, Selected: a.selected,
			KVHeads: a.kvHeads, Heads: a.heads, Dim: a.dim, Budget: a.budget,
			Rows: a.rows, Scale: a.scale, Paging: a.paging, Variant: a.variant,
		})
	}
}

type copyArgs struct {
	dst, src       *Buffer
	dstOff, srcOff uint64
	n              int64
}

func copyCase(mutate func(k *gateKit, a *copyArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := copyArgs{n: 64}
		a.dst, a.src = k.buf(1024), k.buf(1024)
		mutate(k, &a)
		return k.plan().AddCopyAt(a.dst, a.dstOff, a.src, a.srcOff, a.n)
	}
}

type hcUpMixArgs struct {
	out, x, weight, residual, scales, normWeight *Buffer
	rank, hidden, streams, rows                  int64
	dtype                                        tensor.DType
	variant                                      HCMixVariant
	input                                        HCUpReadMixInput
	scale                                        float32
}

func hcUpMixCase(mutate func(k *gateKit, a *hcUpMixArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := hcUpMixArgs{
			rank: 64, hidden: 256, streams: 4, rows: 4,
			dtype: tensor.Q8_0, variant: HCMixDefault, input: HCUpMixInputFP32,
		}
		a.out, a.x, a.weight = k.buf(4096), k.buf(1024), k.buf(69632)
		a.residual, a.scales, a.normWeight = k.buf(16384), k.buf(64), k.buf(4096)
		mutate(k, &a)
		return k.plan().AddHCUpReadMixQ8(HCUpReadMixArgs{
			Out: BufferSlot{Buf: a.out}, X: BufferSlot{Buf: a.x},
			Weight: BufferSlot{Buf: a.weight}, Residual: BufferSlot{Buf: a.residual},
			Scales: BufferSlot{Buf: a.scales}, NormWeight: BufferSlot{Buf: a.normWeight},
			Rank: a.rank, Hidden: a.hidden, Streams: a.streams, Rows: a.rows,
			DType: a.dtype, Variant: a.variant, Input: a.input, Scale: a.scale,
		})
	}
}

type hcWriteNormArgs struct {
	residual, subOut, inject, normWeight, injectW, injectOut, scales, qs, ds *Buffer
	hidden, streams, rows                                                    int64
	eps                                                                      float32
	injectDType                                                              tensor.DType
	layout                                                                   Q8ActivationLayout
	stage                                                                    HCRestageMode
}

func hcWriteNormCase(mutate func(k *gateKit, a *hcWriteNormArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := hcWriteNormArgs{
			hidden: 256, streams: 4, rows: 4, eps: 1e-6,
			injectDType: tensor.Q8_0, layout: Q8RowMajorLayout, stage: HCStageRowLDS,
		}
		a.residual, a.subOut, a.inject = k.buf(16384), k.buf(4096), k.buf(64)
		a.normWeight, a.injectW, a.injectOut = k.buf(4096), k.buf(4352), k.buf(64)
		a.scales, a.qs, a.ds = k.buf(64), k.buf(4096), k.buf(1024)
		mutate(k, &a)
		return k.plan().AddHCWriteNormQuantQ8(HCWriteNormQuantArgs{
			Residual: BufferSlot{Buf: a.residual}, SubOut: BufferSlot{Buf: a.subOut},
			Inject: BufferSlot{Buf: a.inject}, NormWeight: BufferSlot{Buf: a.normWeight},
			InjectW: BufferSlot{Buf: a.injectW}, InjectOut: BufferSlot{Buf: a.injectOut},
			Scales: BufferSlot{Buf: a.scales}, QS: BufferSlot{Buf: a.qs},
			DS:     BufferSlot{Buf: a.ds},
			Hidden: a.hidden, Streams: a.streams, Rows: a.rows, Eps: a.eps,
			InjectDType: a.injectDType, Layout: a.layout, Stage: a.stage,
		})
	}
}

type hcNormQuantArgs struct {
	residual, normWeight, injectW, injectOut, scales, qs, ds *Buffer
	hidden, streams, rows                                    int64
	eps                                                      float32
	injectDType                                              tensor.DType
	tiled                                                    bool
}

func hcNormQuantCase(mutate func(k *gateKit, a *hcNormQuantArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := hcNormQuantArgs{
			hidden: 256, streams: 4, rows: 4, eps: 1e-6, injectDType: tensor.Q8_0,
		}
		a.residual, a.normWeight, a.injectW = k.buf(16384), k.buf(4096), k.buf(4352)
		a.injectOut, a.scales, a.qs, a.ds = k.buf(64), k.buf(64), k.buf(4096), k.buf(1024)
		mutate(k, &a)
		if a.tiled {
			return k.plan().AddHCNormQuantQ8TiledAt(a.residual, a.normWeight, a.injectW,
				a.injectOut, a.scales, a.qs, a.ds, [7]uint64{}, a.hidden, a.streams,
				a.rows, a.eps, a.injectDType)
		}
		return k.plan().AddHCNormQuantQ8TypedAt(a.residual, a.normWeight, a.injectW,
			a.injectOut, a.scales, a.qs, a.ds, [7]uint64{}, a.hidden, a.streams,
			a.rows, a.eps, a.injectDType)
	}
}

type kvWriteArgs struct {
	k, v, kPool, vPool, table *Buffer
	kvDim, capacity           int64
	blockSize                 int
	dtype                     tensor.DType
}

func kvWriteCase(mutate func(k *gateKit, a *kvWriteArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := kvWriteArgs{
			kvDim: 128, capacity: 32, blockSize: 16, dtype: tensor.F16,
		}
		a.k, a.v = k.buf(512), k.buf(512)
		a.kPool, a.vPool, a.table = k.buf(8192), k.buf(8192), k.buf(8)
		mutate(k, &a)
		return k.plan().AddKVWritePagedFormatAt(a.k, a.v, a.kPool, a.vPool, a.table,
			a.kvDim, a.capacity, a.blockSize, a.dtype)
	}
}

type attentionPagedArgs struct {
	q, kPool, vPool, out, scores, table *Buffer
	kvHeads, heads, headDim, kvDim      int
	scoreStride, capacity, blockSize    int
	scale                               float32
	dtype                               tensor.DType
}

func attentionPagedCase(mutate func(k *gateKit, a *attentionPagedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := attentionPagedArgs{
			kvHeads: 2, heads: 2, headDim: 64, kvDim: 128,
			scoreStride: 32, capacity: 32, blockSize: 16, scale: 1,
			dtype: tensor.F16,
		}
		a.q, a.kPool, a.vPool = k.buf(1024), k.buf(8192), k.buf(8192)
		a.out, a.scores, a.table = k.buf(512), k.buf(256), k.buf(8)
		mutate(k, &a)
		return k.plan().AddAttentionPagedFormatAt(a.q, a.kPool, a.vPool, a.out, a.scores,
			a.table, a.kvHeads, a.heads, a.headDim, a.kvDim, a.scoreStride,
			a.capacity, a.blockSize, a.scale, a.dtype)
	}
}

type blasAttentionArgs struct {
	q, kPool, vPool, out, table, scratch *Buffer
	kvHeads, heads, headDim, kvDim       int
	rows, capacity, blockSize            int
	scale                                float32
	displacement                         uint32
}

func blasAttentionCase(mutate func(k *gateKit, a *blasAttentionArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := blasAttentionArgs{
			kvHeads: 2, heads: 2, headDim: 64, kvDim: 128,
			rows: 8, capacity: 32, blockSize: 16, scale: 1,
		}
		a.q, a.out = k.buf(4096), k.buf(4096)
		a.kPool, a.vPool, a.table = k.buf(8192), k.buf(8192), k.buf(8)
		a.scratch = k.buf(25600)
		mutate(k, &a)
		return k.plan().AddAttentionPrefillPagedBlasOffsetFormatAt(a.q, 0, a.kPool, a.vPool,
			a.out, 0, a.table, a.scratch, a.kvHeads, a.heads, a.headDim, a.kvDim,
			a.rows, a.capacity, a.blockSize, a.scale, a.displacement,
			float32(route.AttentionPrefillBLASMinPrefix))
	}
}

type prefillPagedArgs struct {
	q, kPool, vPool, out, table    *Buffer
	kvHeads, heads, headDim, kvDim int
	rows, capacity, blockSize      int
	scale                          float32
	dtype                          tensor.DType
}

func prefillPagedCase(mutate func(k *gateKit, a *prefillPagedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := prefillPagedArgs{
			kvHeads: 2, heads: 2, headDim: 64, kvDim: 128,
			rows: 8, capacity: 32, blockSize: 16, scale: 1, dtype: tensor.F16,
		}
		a.q, a.kPool, a.vPool = k.buf(8192), k.buf(8192), k.buf(8192)
		a.out, a.table = k.buf(4096), k.buf(8)
		mutate(k, &a)
		return k.plan().AddAttentionPrefillPagedResolvedAt(a.q, 0, a.kPool, a.vPool, a.out, 0,
			a.table, nil, a.kvHeads, a.heads, a.headDim, a.kvDim, a.rows, a.capacity,
			a.blockSize, a.scale, a.dtype, 0, false, AttentionPrefillPagedRoute{Tiled: true})
	}
}

type splitAttentionArgs struct {
	q, kPool, vPool, out, table, partial *Buffer
	kvHeads, heads, headDim, kvDim       int
	rows, capacity, blockSize            int
	scale                                float32
	dtype                                tensor.DType
	position                             int64
}

func splitAttentionCase(mutate func(k *gateKit, a *splitAttentionArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := splitAttentionArgs{
			kvHeads: 1, heads: 4, headDim: 256, kvDim: 256,
			rows: 512, capacity: 512, blockSize: 16, scale: 1,
			dtype: tensor.F16, position: 8192,
		}
		a.q, a.kPool, a.vPool = k.buf(4194304), k.buf(262144), k.buf(262144)
		a.out, a.table = k.buf(2097152), k.buf(128)
		a.partial = k.buf(8429568)
		mutate(k, &a)
		decision := route.ResolveAttentionPrefillSplit(int64(a.rows), a.dtype,
			a.position, int64(a.capacity))
		splits := 0
		if decision.Select {
			splits = 4
		}
		minRows, minPrefix, q8MinPosition := route.AttentionPrefillWMMAThresholds(a.dtype, int64(a.rows))
		return k.plan().AddAttentionPrefillPagedResolvedAt(a.q, 0, a.kPool, a.vPool, a.out, 0,
			a.table, a.partial, a.kvHeads, a.heads, a.headDim, a.kvDim, a.rows, a.capacity,
			a.blockSize, a.scale, a.dtype, 0, false, AttentionPrefillPagedRoute{
				Tiled:             !route.AttentionPrefillWMMAEligible(int64(a.heads), int64(a.kvHeads), int64(a.headDim), int64(a.blockSize), a.dtype, false),
				SplitCount:        splits,
				WmmaMinRows:       float32(minRows),
				RouteMinPrefix:    float32(minPrefix),
				WmmaQ8MinPosition: float32(q8MinPosition),
			})
	}
}

type recurrentArgs struct {
	convState, state, qkv, z, alpha, beta, convWeights     *Buffer
	dt, a, norm, conv, out, scratch                        *Buffer
	qkvOff, outOff                                         uint64
	rows, groups, heads, stateSize, convDim, inner, kernel int64
	variant                                                GDNVariant
	convApplied                                            bool
}

func recurrentCase(mutate func(k *gateKit, a *recurrentArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := recurrentArgs{
			rows: 32, groups: 2, heads: 4, stateSize: 128,
			convDim: 1024, inner: 512, kernel: 4, variant: GDNDefault,
		}
		a.convState, a.state, a.qkv, a.z = k.buf(12288), k.buf(262144),
			k.buf(131072), k.buf(65536)
		a.alpha, a.beta, a.convWeights = k.buf(512), k.buf(512), k.buf(16384)
		a.dt, a.a, a.norm = k.buf(16), k.buf(16), k.buf(512)
		a.conv, a.out, a.scratch = k.buf(65536), k.buf(131072), k.buf(32768)
		mutate(k, &a)
		return k.plan().AddRecurrentChunkWithGate(RecurrentChunkArgs{
			ConvState: a.convState, State: a.state, QKV: a.qkv, QKVOff: a.qkvOff,
			Z: a.z, Alpha: a.alpha, Beta: a.beta, ConvWeights: a.convWeights,
			DT: a.dt, A: a.a, Norm: a.norm, Conv: a.conv, Out: a.out, OutOff: a.outOff,
			Scratch: a.scratch, Variant: a.variant, ConvApplied: a.convApplied,
			Rows: a.rows, Groups: a.groups, Heads: a.heads, StateSize: a.stateSize,
			ConvDim: a.convDim, Inner: a.inner, Kernel: a.kernel,
			Eps: 1e-6, QScale: 1,
		}, GateSiLU)
	}
}

type hcDims struct {
	hidden, streams, rows int64
}

// hcDimsCase builds an HC operation whose only defect is a zero dimension, so
// the native validator rejects it before it looks at any span.
func hcDimsCase(builder string, mutate func(a *hcDims)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := hcDims{hidden: 64, streams: 4, rows: 2}
		mutate(&a)
		p := k.plan()
		buf := func() *Buffer { return k.buf(4096) }
		switch builder {
		case "replicate":
			return p.AddHCReplicateAt(buf(), buf(), 0, 0, a.hidden, a.streams, a.rows)
		case "concat":
			return p.AddHCConcatAt(buf(), buf(), buf(), 0, 0, 0, a.hidden, a.streams, a.rows)
		case "norm":
			return p.AddHCNormAt(buf(), buf(), buf(), 0, 0, 0, a.hidden, a.streams, a.rows, 1e-6)
		case "normBF16":
			return p.AddHCNormBF16At(buf(), buf(), buf(), buf(), buf(), buf(), [6]uint64{},
				a.hidden, a.streams, a.rows, 1e-6, false)
		case "writeNorm":
			return p.AddHCWriteNormAt(buf(), buf(), buf(), buf(), buf(), buf(), buf(), buf(),
				[8]uint64{}, a.hidden, a.streams, a.rows, 1e-6, false)
		case "normScales":
			return p.AddHCNormScalesAt(buf(), buf(), buf(), buf(), buf(), buf(), [9]uint64{},
				a.hidden, a.streams, a.rows, 1e-6, false)
		case "writeNormScales":
			return p.AddHCWriteNormScalesAt(buf(), buf(), buf(), buf(), buf(), buf(), buf(), buf(),
				[9]uint64{}, a.hidden, a.streams, a.rows, 1e-6, false)
		case "readMix":
			return p.AddHCReadMixAt(buf(), buf(), buf(), 0, 0, 0, a.hidden, a.streams, a.rows)
		case "writeCombine":
			return p.AddHCWriteCombineAt(buf(), buf(), buf(), 0, 0, 0, a.hidden, a.streams, a.rows)
		case "scaleSilu":
			return p.AddHCScaleSiLUAt(buf(), 0, a.hidden, 0.5)
		case "upReadMix":
			return p.AddHCUpReadMixAt(buf(), buf(), buf(), buf(), buf(), [5]uint64{},
				a.hidden, a.streams, a.rows, a.streams, false)
		case "upReadMixRecon":
			return p.AddHCUpReadMixReconAt(buf(), buf(), buf(), buf(), buf(), buf(), buf(),
				[8]uint64{}, a.hidden, a.streams, a.rows, a.streams)
		}
		panic("unknown HC builder " + builder)
	}
}

type moeGroupedArgs struct {
	hidden, ffn, rows, experts, used int64
	dtype                            tensor.DType
}

func moeGateUpCase(ws bool, mutate func(a *moeGroupedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeGroupedArgs{
			hidden: 128, ffn: 256, rows: 4, experts: 8, used: 2, dtype: tensor.Q4_K,
		}
		mutate(&a)
		p := k.plan()
		buf := func() *Buffer { return k.buf(4096) }
		if ws {
			return p.AddMoEGateUpGroupedWSCompact(buf(), buf(), buf(), buf(), buf(), buf(),
				buf(), buf(), buf(), a.hidden, a.ffn, a.rows, a.experts, a.used, a.dtype)
		}
		return p.addMoEGateUpGrouped(buf(), buf(), buf(), buf(), buf(), buf(), buf(), buf(),
			buf(), a.hidden, a.ffn, a.rows, a.experts, a.used, a.dtype)
	}
}

func moeDownCase(ws bool, mutate func(a *moeGroupedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeGroupedArgs{
			hidden: 128, ffn: 256, rows: 4, experts: 8, used: 2, dtype: tensor.Q4_K,
		}
		mutate(&a)
		p := k.plan()
		buf := func() *Buffer { return k.buf(4096) }
		if ws {
			return p.AddMoEDownGroupedWSCompact(buf(), buf(), buf(), buf(), buf(), buf(),
				buf(), a.ffn, a.hidden, a.rows, a.experts, a.used, a.dtype)
		}
		return p.addMoEDownGrouped(buf(), buf(), buf(), buf(), buf(), buf(), buf(),
			a.ffn, a.hidden, a.rows, a.experts, a.used, a.dtype)
	}
}

type moeQ8Args struct {
	hidden, ffn, rows, experts, used int64
	dtype                            tensor.DType
	normQ8, normDS                   *Buffer
	actQ8, actDS                     *Buffer
}

func moeGateUpQ8Case(mutate func(k *gateKit, a *moeQ8Args)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeQ8Args{
			hidden: 256, ffn: 256, rows: 4, experts: 8, used: 2, dtype: tensor.IQ3S,
		}
		a.normQ8, a.normDS = k.buf(1024), k.buf(256)
		mutate(k, &a)
		big := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().addMoEGateUpQ8(a.normQ8, a.normDS, big(), big(), big(), big(), big(),
			big(), big(), big(), a.hidden, a.ffn, a.rows, a.experts, a.used, a.dtype)
	}
}

func moeDownQ8Case(mutate func(k *gateKit, a *moeQ8Args)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeQ8Args{
			hidden: 256, ffn: 256, rows: 4, experts: 8, used: 2, dtype: tensor.IQ3S,
		}
		a.actQ8, a.actDS = k.buf(2048), k.buf(512)
		mutate(k, &a)
		big := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().addMoEDownQ8(a.actQ8, a.actDS, big(), big(), big(), big(), big(),
			big(), a.ffn, a.hidden, a.rows, a.experts, a.used, a.dtype)
	}
}

type moeMMQArgs struct {
	hidden, ffn, rows, experts, used, tileJ int64
	dtype                                   tensor.DType
	directAll                               bool
	normQ8, normDS                          *Buffer
	actQ8, actDS                            *Buffer
}

func moeGateUpMMQCase(mutate func(k *gateKit, a *moeMMQArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeMMQArgs{
			hidden: 256, ffn: 256, rows: 4, experts: 8, used: 2, tileJ: 32,
			dtype: tensor.Q4_K,
		}
		a.normQ8, a.normDS = k.buf(1024), k.buf(256)
		mutate(k, &a)
		big := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().AddMoEGateUpMMQCompactTilesFlags(a.normQ8, a.normDS, big(), big(),
			big(), big(), big(), big(), big(), big(), big(),
			a.hidden, a.ffn, a.rows, a.experts, a.used, a.tileJ, a.dtype, 0, a.directAll)
	}
}

func moeDownMMQCase(mutate func(k *gateKit, a *moeMMQArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeMMQArgs{
			hidden: 256, ffn: 256, rows: 4, experts: 8, used: 2, tileJ: 32,
			dtype: tensor.Q4_K,
		}
		a.actQ8, a.actDS = k.buf(2048), k.buf(512)
		mutate(k, &a)
		big := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().addMoEDownMMQ(a.actQ8, a.actDS, big(), big(), big(), big(), big(),
			big(), big(), a.ffn, a.hidden, a.rows, a.experts, a.used, a.tileJ, a.dtype, 0)
	}
}

type moeSelectedArgs struct {
	hidden, ffn, rows, used, experts int64
	dtype                            tensor.DType
}

func moeRouteSelectedCase(mutate func(a *moeSelectedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeSelectedArgs{rows: 4, experts: 8, used: 2}
		mutate(&a)
		buf := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().AddMoERouteSelectedRows(buf(), buf(), buf(), a.rows, a.experts, a.used)
	}
}

func moeReduceCase(mutate func(k *gateKit, a *moeSelectedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeSelectedArgs{hidden: 128, rows: 4, used: 2}
		mutate(k, &a)
		buf := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().AddMoEReduceSharedAddMode(buf(), buf(), buf(), nil, nil, nil,
			a.hidden, a.rows, a.used, false, tensor.F32, 0)
	}
}

func moeSharedAddCase(mutate func(a *moeSelectedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeSelectedArgs{hidden: 128, rows: 4}
		mutate(&a)
		buf := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().AddMoESharedAddTyped(buf(), buf(), buf(), buf(), a.hidden, a.rows,
			tensor.F32)
	}
}

func moeGateUpSelectedCase(mutate func(a *moeSelectedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeSelectedArgs{hidden: 256, ffn: 256, rows: 4, used: 2, experts: 8,
			dtype: tensor.Q4_K}
		mutate(&a)
		buf := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().AddMoEGateUpSelected(buf(), buf(), buf(), buf(), buf(),
			a.hidden, a.ffn, a.rows, a.used, a.experts, a.dtype)
	}
}

func moeDownSelectedCase(mutate func(a *moeSelectedArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeSelectedArgs{hidden: 256, ffn: 256, rows: 4, used: 2, experts: 8,
			dtype: tensor.Q4_K}
		mutate(&a)
		buf := func() *Buffer { return k.buf(1 << 20) }
		return k.plan().AddMoEDownSelected(buf(), buf(), buf(), buf(),
			a.ffn, a.hidden, a.rows, a.used, a.experts, a.dtype)
	}
}

type moeF16Args struct {
	hidden, ffn, rows, experts, used int64
	dtype                            tensor.DType
	flags                            uint32
	norm, out, act                   *Buffer
	tiles                            *Buffer
}

func moeGateUpF16Case(tiled bool, mutate func(k *gateKit, a *moeF16Args)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeF16Args{
			hidden: 256, ffn: 256, rows: 4, experts: 8, used: 2, dtype: tensor.Q4_K,
		}
		a.norm, a.out = k.buf(2048), k.buf(4096)
		if tiled {
			a.tiles = k.buf(1 << 20)
			a.flags |= MoEFlagF16Tiles
		}
		mutate(k, &a)
		big := func() *Buffer { return k.buf(1 << 20) }
		if a.tiles != nil || tiled {
			return k.plan().AddMoEGateUpF16Tiles(a.norm, big(), big(), big(), big(), a.out,
				big(), a.tiles, a.hidden, a.ffn, a.rows, a.experts, a.used, a.dtype, a.flags)
		}
		return k.plan().AddMoEGateUpF16(a.norm, big(), big(), big(), big(), a.out, big(),
			a.hidden, a.ffn, a.rows, a.experts, a.used, a.dtype, a.flags)
	}
}

func moeDownF16Case(tiled bool, mutate func(k *gateKit, a *moeF16Args)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeF16Args{
			hidden: 256, ffn: 256, rows: 4, experts: 8, used: 2, dtype: tensor.Q4_K,
		}
		a.act, a.out = k.buf(4096), k.buf(8192)
		if tiled {
			a.tiles = k.buf(1 << 20)
			a.flags |= MoEFlagF16Tiles
		}
		mutate(k, &a)
		big := func() *Buffer { return k.buf(1 << 20) }
		if a.tiles != nil || tiled {
			return k.plan().AddMoEDownF16Tiles(a.act, big(), big(), big(), big(), a.out,
				big(), a.tiles, a.ffn, a.hidden, a.rows, a.experts, a.used, a.dtype, a.flags)
		}
		return k.plan().AddMoEDownF16(a.act, big(), big(), big(), big(), a.out, big(),
			a.ffn, a.hidden, a.rows, a.experts, a.used, a.dtype, a.flags)
	}
}

type moeReduceHCArgs struct {
	hidden, streams, rows, used  int64
	sharedGateDType, injectDType tensor.DType
	layout                       Q8ActivationLayout
	stage                        HCRestageMode
	expertFormat                 MoEExpertRowFormat
	qs                           *Buffer
}

func moeReduceHCCase(mutate func(k *gateKit, a *moeReduceHCArgs)) func(k *gateKit) error {
	return func(k *gateKit) error {
		a := moeReduceHCArgs{
			hidden: 256, streams: 4, rows: 4, used: 2,
			sharedGateDType: tensor.F32, injectDType: tensor.Q8_0,
			layout: Q8RowMajorLayout, stage: HCStageRowLDS,
			expertFormat: MoEExpertRowF32,
		}
		a.qs = k.buf(4096)
		mutate(k, &a)
		slot := func(bytes uint64) BufferSlot { return BufferSlot{Buf: k.buf(bytes)} }
		return k.plan().AddMoEReduceHCCombineQ8(MoEReduceHCCombineArgs{
			Residual: slot(16384), ExpertOut: slot(8192), Weights: slot(32),
			SharedOut: slot(4096), SharedGate: slot(1024), SharedNorm: slot(4096),
			Inject: slot(64), NormWeight: slot(4096), InjectW: slot(4352),
			InjectOut: slot(64), Scales: slot(64), QS: BufferSlot{Buf: a.qs},
			DS:     slot(1024),
			Hidden: a.hidden, Streams: a.streams, Rows: a.rows, Used: a.used,
			Eps: 1e-6, SharedGateDType: a.sharedGateDType, InjectDType: a.injectDType,
			ExpertFormat: a.expertFormat, Layout: a.layout, Stage: a.stage,
		})
	}
}

func goOnlyCases() []goOnlyCase {
	return []goOnlyCase{
		{
			name: "pairRows/rows=1",
			gap:  "the native pair validator accepts a single-row block; this builder is the multi-row form",
			run:  pairCase(1, true, func(k *gateKit, a *pairArgs) { a.rows = 1 }),
		},
		{
			name: "gemmPath/schedule on non-F32",
			gap:  "the F32 router schedule is valid only on the native F32 path",
			run: gemmPathCase(func(k *gateKit, a *gemmArgs) {
				a.schedule = route.F32ScheduleScalar
			}),
		},
		{
			name: "f16Act/unknown variant",
			gap:  "the builder maps a variant to one of two route specs, so an unknown variant never reaches the native route check",
			run:  f16ActCase(false, func(k *gateKit, a *f16ActArgs) { a.variant = GemmF16Variant(9) }),
		},
		{
			name: "ssmConv/misaligned activation offset",
			gap:  "the fused convolution reads its F16 activation with 16-byte loads; the native span only requires 2",
			run:  f16ActCase(true, func(k *gateKit, a *f16ActArgs) { a.x16Off = 8 }),
		},
		{
			name: "gemm/AUTO path",
			gap:  "the planner resolves AUTO before planning; the backend rejects the AUTO path",
			run:  gemmCase(func(k *gateKit, a *gemmArgs) { a.path = route.GemmAuto }),
		},
		{
			name: "attnValue/head layout",
			gap:  "the builder zeroes the head layout for the value projection, so the native validator never sees it",
			run: attnCase(AttentionProjectionValue, func(k *gateKit, a *attnArgs) {
				a.headDim, a.rotDim = 64, 32
			}),
		},
		{
			name: "attnNorm/block table present",
			gap:  "the query projection binds no table, so the native validator never sees one",
			run: attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) {
				a.table = k.buf(a.tableBytes)
			}),
		},
		{
			name: "attnValue/norm weights present",
			gap:  "the value projection binds no norm weights, so the native validator never sees them",
			run: attnCase(AttentionProjectionValue, func(k *gateKit, a *attnArgs) {
				a.normWeight = k.buf(a.normBytes)
			}),
		},
		{
			name: "attn/unknown mode",
			gap:  "the mode selects the epilogue flags, so an unknown mode never reaches the native flag check",
			run:  attnCase(AttentionProjectionMode(9), func(k *gateKit, a *attnArgs) {}),
		},
		{
			name: "attn/unknown variant",
			gap:  "the builder maps a variant to one of two route specs",
			run:  attnCase(AttentionProjectionNormRope, func(k *gateKit, a *attnArgs) { a.variant = GemmF16Variant(9) }),
		},
		{
			name: "attn/missing table",
			gap:  "the Go side dereferences the table before submission",
			run:  attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.table = nil }),
		},
		{
			name: "attn/missing norm weights",
			gap:  "the Go side dereferences the norm weights before submission",
			run:  attnCase(AttentionProjectionKey, func(k *gateKit, a *attnArgs) { a.normWeight = nil }),
		},
		{
			name: "qsaIndexer/dim",
			gap:  "the native indexer spans accept a zero-width row, so the width check stays",
			run:  qsaIndexerCase(func(k *gateKit, a *qsaIndexerArgs) { a.dim = 0 }),
		},
		{
			name: "qsaAttention/unknown variant",
			gap:  "the builder maps a variant to one of three route specs",
			run:  qsaAttentionCase(func(k *gateKit, a *qsaAttentionArgs) { a.variant = QSAVariant(9) }),
		},
		{
			name: "copy/misaligned offset",
			gap:  "the native elementwise validator checks count, null buffers, and spans only",
			run:  copyCase(func(k *gateKit, a *copyArgs) { a.dstOff = 2 }),
		},
		{
			name: "copy/overlapping ranges",
			gap:  "the native elementwise validator does not compare the two ranges",
			run: copyCase(func(k *gateKit, a *copyArgs) {
				a.src = a.dst
				a.srcOff = 4
				a.n = 64
			}),
		},
		{
			name: "hcUpMix/variant",
			gap:  "the builder maps a variant to one of two route specs",
			run:  hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.variant = HCMixVariant(9) }),
		},
		{
			name: "hcUpMix/input mode",
			gap:  "the builder maps the input enum to the F16 flag and the input-mode field",
			run:  hcUpMixCase(func(k *gateKit, a *hcUpMixArgs) { a.input = HCUpReadMixInput(9) }),
		},
		{
			name: "hcWriteNorm/layout",
			gap:  "the builder maps the layout enum to the tiled flag",
			run:  hcWriteNormCase(func(k *gateKit, a *hcWriteNormArgs) { a.layout = Q8ActivationLayout(2) }),
		},
		{
			name: "kvWritePaged/block size above capacity",
			gap:  "the native paged validators bound the block size by int32 only",
			run:  kvWriteCase(func(k *gateKit, a *kvWriteArgs) { a.blockSize = 64 }),
		},
		{
			name: "attentionPaged/block size above capacity",
			gap:  "the native paged validators bound the block size by int32 only",
			run:  attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.blockSize = 64 }),
		},
		{
			name: "attentionPaged/head dim above 256",
			gap:  "the builder-level capability check is pinned by TestAttentionHeadDimUnsupported on a zero-value plan",
			run:  attentionPagedCase(func(k *gateKit, a *attentionPagedArgs) { a.headDim = 257; a.kvDim = 257 }),
		},
		{
			name: "blasAttention/block size above capacity",
			gap:  "the native paged validators bound the block size by int32 only",
			run:  blasAttentionCase(func(k *gateKit, a *blasAttentionArgs) { a.blockSize = 64 }),
		},
		{
			name: "recurrent/unknown variant",
			gap:  "the builder maps a variant to a route, so an unknown variant never reaches the native route check",
			run:  recurrentCase(func(k *gateKit, a *recurrentArgs) { a.variant = GDNVariant(9) }),
		},
		{
			name: "recurrent/nil buffer",
			gap:  "the Go side rejects a nil operand before it binds a slot",
			run:  recurrentCase(func(k *gateKit, a *recurrentArgs) { a.conv = nil }),
		},
		{
			name: "moeGateUpMMQ/tile",
			gap:  "the builder rejects an assignment tile width outside the measured set before the native mode check",
			run:  moeGateUpMMQCase(func(k *gateKit, a *moeMMQArgs) { a.tileJ = 48 }),
		},
		{
			name: "moeReduceHC/expert format",
			gap:  "the builder maps the expert row format to the F16 output flag, so an unknown format never reaches the native flag check",
			run:  moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.expertFormat = MoEExpertRowFormat(9) }),
		},
		{
			name: "moeReduceHC/layout",
			gap:  "the builder maps the layout enum to the tiled flag",
			run:  moeReduceHCCase(func(k *gateKit, a *moeReduceHCArgs) { a.layout = Q8ActivationLayout(2) }),
		},
		{
			name: "prefillPair/unknown variant",
			gap:  "the builder maps a variant to one of two route specs, so an unknown variant never reaches the native route check",
			run:  prefillPairCase(func(k *gateKit, a *prefillPairArgs) { a.variant = PrefillPairVariant(9) }),
		},
	}
}

func TestGemvNativeGate(t *testing.T) {
	device := newGateKit(t)
	for _, tc := range nativeGateCases() {
		t.Run("native/"+tc.name, func(t *testing.T) {
			// a per-case kit releases that case's buffers when the case ends, so
			// the table does not accumulate device memory across 300 cases
			k := *device
			k.t = t
			err := tc.run(&k)
			if err == nil {
				t.Fatal("an invalid operation was accepted")
			}
			if !strings.Contains(err.Error(), "plan_add") {
				t.Fatalf("rejected before yuuka_plan_add: %v", err)
			}
		})
	}
	for _, tc := range goOnlyCases() {
		t.Run("goOnly/"+tc.name, func(t *testing.T) {
			k := *device
			k.t = t
			if err := tc.run(&k); err == nil {
				t.Fatalf("an invalid operation was accepted (native gap: %s)", tc.gap)
			}
		})
	}
}
