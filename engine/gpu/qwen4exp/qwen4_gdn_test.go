//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4PrefillPairVariant pins the P6 beta/alpha pair selector: generic
// dtypes with a rank divisible by 32 and Q8_0 from 1024 rows take the
// 64-output wide kernel by default, while the opt-out, other ranks, and short
// Q8_0 arms keep the route-0 paired kernel.
func TestQwen4PrefillPairVariant(t *testing.T) {
	fast := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true})}
	for _, test := range []struct {
		name  string
		dtype tensor.DType
		rank  int64
		rows  int64
		want  hip.PrefillPairVariant
	}{
		{"q8_0 2048 rows", tensor.Q8_0, 32, 2048, hip.PrefillPairWide},
		{"q8_0 1024 rows", tensor.Q8_0, 32, qwen4PairWideMinRows, hip.PrefillPairWide},
		{"q8_0 short", tensor.Q8_0, 32, qwen4PairWideMinRows - 1, hip.PrefillPairDefault},
		{"bf16 128 rows", tensor.BF16, 32, 128, hip.PrefillPairWide},
		{"q4_k 512 rows", tensor.Q4_K, 32, 512, hip.PrefillPairWide},
		{"rank 16", tensor.BF16, 16, 512, hip.PrefillPairDefault},
		{"rank 48", tensor.BF16, 48, 512, hip.PrefillPairDefault},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := fast.qwen4PrefillPairVariant(test.dtype, test.rank, test.rows); got != test.want {
				t.Fatalf("pair variant = %v, want %v", got, test.want)
			}
		})
	}
	optedOut := &Qwen4Model{opts: qwen4ModelOpts(core.Options{}, Qwen4ExpOptions{
		PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisablePairWide: true}},
	})}
	for _, dtype := range []tensor.DType{tensor.Q8_0, tensor.BF16, tensor.Q4_K} {
		if got := optedOut.qwen4PrefillPairVariant(dtype, 32, 2048); got != hip.PrefillPairDefault {
			t.Fatalf("opted-out %s pair variant = %v, want default", dtype, got)
		}
	}
}

// TestQwen4PrefillGDNRowSplit pins the P5.4 recurrent route selector and its
// fast-route admission: the default selects the fused row-split kernel, the
// opt-out keeps the prepared route, and outside the fast gfx1151 128-state
// geometry the prepared/chunk routes stay in place.
func TestQwen4PrefillGDNRowSplit(t *testing.T) {
	if got := qwen4GDNVariant(false); got != hip.GDNRowSplit {
		t.Fatalf("default GDN variant = %v, want row-split", got)
	}
	if got := qwen4GDNVariant(true); got != hip.GDNDefault {
		t.Fatalf("opted-out GDN variant = %v, want default", got)
	}
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("qwen4exp fast GDN row-split admission is gfx1151-only, got %s", arch)
	}
	c := &modelqwen4exp.Config{SSMStateSize: 128, SSMConvKernel: 4}
	m := func(opts core.Options, q4 Qwen4ExpOptions, cfg *modelqwen4exp.Config) *Qwen4Model {
		return &Qwen4Model{
			ModelBase: core.ModelBase{Device: device},
			config:    cfg,
			opts:      qwen4ModelOpts(opts, q4),
		}
	}
	fast := m(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, c)
	for _, test := range []struct {
		name string
		m    *Qwen4Model
		rows int64
		want bool
	}{
		{"fast floor", fast, qwen4FastPrefillMinRows, true},
		{"fast cap", fast, qwen4FastPrefillRowCap, true},
		{"below fast floor", fast, qwen4FastPrefillMinRows - 1, false},
		{"opted out", m(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DisableGDNRowSplit: true}}}, c), 512, false},
		{"legacy delta net", m(core.Options{LegacyDeltaNet: true}, Qwen4ExpOptions{PrefillFastNumerics: true}, c), 512, false},
		{"not fast", m(core.Options{}, Qwen4ExpOptions{}, c), 512, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.qwen4PrefillGDNRowSplitEligible(&qwen4PlanBuildContext{}, test.rows); got != test.want {
				t.Fatalf("qwen4PrefillGDNRowSplitEligible(%d) = %t, want %t",
					test.rows, got, test.want)
			}
		})
	}
	other := *c
	other.SSMStateSize = 64
	if m(core.Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, &other).
		qwen4PrefillGDNRowSplitEligible(&qwen4PlanBuildContext{}, 512) {
		t.Fatal("row-split recurrent route selected for a 64-wide state")
	}
}
