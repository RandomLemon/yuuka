//go:build hip && linux

package qwen4exp

import (
	"cmp"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip/route"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// TestQwen4FastTailPrefillRoutes pins the medium final-tail admission: a
// standalone short prompt keeps tier 1, while a final tail of 16..127 rows
// after a fast prefix takes the lower-row fast selector only at the eligible
// positions and only when PrefillFastNumerics is on and the opt-out is off.
func TestQwen4FastTailPrefillRoutes(t *testing.T) {
	base := func(opts Qwen4ExpOptions) *Qwen4Model {
		return &Qwen4Model{
			opts:        qwen4ModelOpts(core.Options{}, opts),
			prefillRows: qwen4FastPrefillRowCap,
		}
	}
	fast := base(Qwen4ExpOptions{PrefillFastNumerics: true})
	for _, test := range []struct {
		name     string
		m        *Qwen4Model
		rows     int64
		position int
		want     bool
	}{
		{"standalone 65 rows stays tier 1", fast, 65, 0, false},
		{"tail under the floor", fast, qwen4FastTailMinRows - 1, 512, false},
		{"tail at the floor", fast, qwen4FastTailMinRows, 512, true},
		{"tail at 127 rows", fast, qwen4FastPrefillMinRows - 1, 2048, true},
		{"128 rows takes the normal fast route", fast, qwen4FastPrefillMinRows, 2048, false},
		{"position below the fast floor", fast, 65, qwen4FastPrefillMinRows - 1, false},
		{"position at the fast floor", fast, 65, qwen4FastPrefillMinRows, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.fastTailRows(test.rows, test.position); got != test.want {
				t.Fatalf("fastTailRows(%d, %d) = %t, want %t",
					test.rows, test.position, got, test.want)
			}
		})
	}
	for _, test := range []struct {
		name string
		m    *Qwen4Model
	}{
		{"fast numerics off", base(Qwen4ExpOptions{})},
		{"tail opt-out", base(Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableTailFast: true}}})},
		{"small prefill chunk", func() *Qwen4Model {
			m := base(Qwen4ExpOptions{PrefillFastNumerics: true})
			m.prefillRows = qwen4FastPrefillMinRows - 1
			return m
		}()},
	} {
		t.Run(test.name, func(t *testing.T) {
			if test.m.fastTailRows(65, 512) {
				t.Fatal("fastTailRows accepted a disabled or undersized configuration")
			}
		})
	}
	if !fast.fastTailRows(65, 512) {
		t.Fatal("fastTailRows rejected the enabled tail")
	}
	bcTail := &qwen4PlanBuildContext{Mode: prefillTailLogit}
	bcLast := &qwen4PlanBuildContext{Mode: prefillLastLogit}
	if !fast.fastTailPrefill(bcTail, 65) {
		t.Fatal("fastTailPrefill rejected the tail plan mode")
	}
	if fast.fastTailPrefill(bcTail, qwen4FastPrefillMinRows) || fast.fastTailPrefill(bcTail, qwen4FastTailMinRows-1) {
		t.Fatal("fastTailPrefill accepted rows outside 16..127")
	}
	if fast.fastTailPrefill(bcLast, 65) {
		t.Fatal("fastTailPrefill accepted a normal last-logit plan")
	}
	if fast.fastPrefill(65) {
		t.Fatal("fastPrefill lowered the standalone fast floor")
	}

	// The lower-row fast selector accepts the measured routes only in the tail
	// mode; the normal non-tail plan keeps the tier-1 route, and the opt-out
	// keeps it for a tail plan as well.
	tail := &Qwen4Model{
		opts:        qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}),
		prefillRows: qwen4FastPrefillRowCap,
	}
	if got := fast.selectQwen4PrefillPath(bcLast, tensor.Q8_0, 64, 2048, 12288); got != route.PrefillBatchedGemv {
		t.Fatalf("tier-1 tail path = %s, want batched-gemv", got)
	}
	if got := tail.selectQwen4PrefillPath(bcTail, tensor.Q8_0, 64, 2048, 12288); got != route.PrefillMMQ {
		t.Fatalf("fast tail path = %s, want mmq", got)
	}
	optedOut := &Qwen4Model{
		opts:        qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableTailFast: true}}}),
		prefillRows: qwen4FastPrefillRowCap,
	}
	if got := optedOut.selectQwen4PrefillPath(bcTail, tensor.Q8_0, 64, 2048, 12288); got != route.PrefillBatchedGemv {
		t.Fatalf("opted-out tail path = %s, want batched-gemv", got)
	}
	if got := tail.selectQwen4PrefillPath(bcTail, tensor.Q8_0, qwen4FastTailMinRows-1, 2048, 12288); got == route.PrefillMMQ {
		t.Fatalf("below the tail floor took mmq: %s", got)
	}
	if got := tail.selectQwen4PrefillPath(bcTail, tensor.Q8_0, qwen4FastPrefillMinRows, 2048, 12288); got != route.PrefillMMQ {
		t.Fatalf("128-row fast route = %s, want mmq", got)
	}
}

// TestRealQwen4ExpPrefillFastTailNumerics gates the lower-row fast final tail
// on the real checkpoint. It is opt-in through YUUKA_TEST_QWEN4_MODEL and
// YUUKA_TEST_QWEN4_FAST_TAIL=1. The tail route is non-bitwise by design; each
// cell gates top-10 overlap >= 8/10, identical 16-token greedy continuations,
// repeated-prefill determinism, and a cosine floor of 0.98 against the tier-1
// tail (the measured GSQ cells record 0.989-0.998). A standalone 65-row prompt
// must remain bitwise identical to the tier-1 arm.
func TestRealQwen4ExpPrefillFastTailNumerics(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" || os.Getenv("YUUKA_TEST_QWEN4_FAST_TAIL") != "1" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL and YUUKA_TEST_QWEN4_FAST_TAIL=1 for the fast-tail gate")
	}
	if testing.Short() {
		t.Skip("skipping real-model fast-tail gate in -short mode")
	}
	const prefix = 2048
	const capacity = prefix + 192
	reader := openQwen4TestReader(t, path)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := modelqwen4exp.Load(reader)
	qwen4OK(t, err)
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	stream, err := tok.Encode(strings.Repeat(
		"The quick brown fox jumps over the lazy dog. ", capacity))
	qwen4OK(t, err)
	if len(stream) < capacity {
		t.Fatalf("tokenized prompt too short: %d < %d", len(stream), capacity)
	}
	r, err := NewQwen4RuntimeWithOptions(spec, capacity,
		core.Options{PrefillChunk: qwen4FastPrefillRowCap},
		Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{RowLimit: qwen4FastPrefillRowCap}}})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()

	type armResult struct {
		logits []float32
		greedy []int32
		ms     time.Duration
	}
	run := func(disable bool, tailRows int) armResult {
		t.Helper()
		r.model.opts.Tuning.Prefill.DisableTailFast = disable
		qwen4OK(t, r.session.closePrefillPlans())
		replay := func() ([]float32, time.Duration, error) {
			qwen4OK(t, r.session.Reset())
			if _, err := r.session.Prefill(stream[:prefix], false); err != nil {
				return nil, 0, err
			}
			start := time.Now()
			logits, err := r.session.Prefill(stream[prefix:prefix+tailRows], true)
			return slices.Clone(logits), time.Since(start), err
		}
		if _, _, err := replay(); err != nil {
			t.Fatal(err)
		}
		var logits []float32
		var elapsed time.Duration
		for i := 0; i < 3; i++ {
			var err error
			logits, elapsed, err = replay()
			qwen4OK(t, err)
		}
		qwen4OK(t, r.session.Reset())
		_, err := r.session.Prefill(stream[:prefix], false)
		qwen4OK(t, err)
		next, err := r.session.Prefill(stream[prefix:prefix+tailRows], true)
		qwen4OK(t, err)
		greedy := make([]int32, 16)
		for i := range greedy {
			greedy[i] = qwen4Argmax(next)
			next, err = r.session.Decode(greedy[i])
			qwen4OK(t, err)
		}
		return armResult{logits: logits, greedy: greedy, ms: elapsed}
	}
	cosine := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / math.Sqrt(na*nb)
	}
	top10Overlap := func(a, b []float32) int {
		rank := func(x []float32) []int {
			idx := make([]int, len(x))
			for i := range idx {
				idx[i] = i
			}
			slices.SortStableFunc(idx, func(i, j int) int {
				return cmp.Compare(x[j], x[i])
			})
			return idx[:10]
		}
		seen := make(map[int]bool, 10)
		for _, i := range rank(a) {
			seen[i] = true
		}
		overlap := 0
		for _, i := range rank(b) {
			if seen[i] {
				overlap++
			}
		}
		return overlap
	}
	for _, tailRows := range []int{32, 65, 127} {
		base := run(true, tailRows)
		fast := run(false, tailRows)
		cos := cosine(base.logits, fast.logits)
		overlap := top10Overlap(base.logits, fast.logits)
		equal := slices.Equal(base.greedy, fast.greedy)
		t.Logf("fast tail=%d tier1=%v fast=%v cosine=%.6f top10=%d/10 greedy_equal=%t",
			tailRows, base.ms, fast.ms, cos, overlap, equal)
		if cos < 0.98 || overlap < 8 || !equal {
			t.Errorf("fast tail=%d: cosine=%.6f top10=%d/10 greedy_equal=%t",
				tailRows, cos, overlap, equal)
		}
		// A repeated fast prefill must be bitwise deterministic.
		r.model.opts.Tuning.Prefill.DisableTailFast = false
		qwen4OK(t, r.session.closePrefillPlans())
		first := run(false, tailRows)
		second := run(false, tailRows)
		if !slices.Equal(first.logits, second.logits) {
			t.Errorf("fast tail=%d is not deterministic across repeated prefill", tailRows)
		}
	}
	// A standalone prompt below the fast floor stays on tier 1 even when the
	// fast tail option is enabled.
	r.model.opts.Tuning.Prefill.DisableTailFast = false
	qwen4OK(t, r.session.closePrefillPlans())
	qwen4OK(t, r.session.Reset())
	standalone, err := r.session.Prefill(stream[:65], true)
	qwen4OK(t, err)
	standalone = slices.Clone(standalone)
	if countPlanKeys(r.session.plans.Production(), prefillTailLogit, -1) != 0 {
		t.Fatal("standalone 65-row prompt built a fast tail plan")
	}
	r.model.opts.Tuning.Prefill.DisableTailFast = true
	qwen4OK(t, r.session.closePrefillPlans())
	qwen4OK(t, r.session.Reset())
	tier1, err := r.session.Prefill(stream[:65], true)
	qwen4OK(t, err)
	if !slices.Equal(standalone, tier1) {
		t.Fatal("standalone 65-row prompt changed under the fast tail option")
	}
	r.model.opts.Tuning.Prefill.DisableTailFast = false
}
