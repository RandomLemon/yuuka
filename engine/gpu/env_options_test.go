//go:build hip && linux

package gpu

import (
	"slices"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/internal/config"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/tensor"
)

func TestApplyRuntimeEnvPrecedenceAndValidate(t *testing.T) {
	env, err := config.ParseRuntimeEnv(func(k string) (string, bool) {
		m := map[string]string{
			"YUUKA_QWEN4_PREFILL_ROW_LIMIT": "1024",
			"YUUKA_QWEN4_NO_QSA_PIPELINE":   "1",
			"YUUKA_QWEN4_DENSE_TILE":        "128",
			"YUUKA_QWEN4_DENSE_THREADS":     "256",
		}
		v, ok := m[k]
		return v, ok
	})
	if err != nil {
		t.Fatal(err)
	}

	// Zero programmatic fields get env numeric values; bool opt-ins apply.
	opts := Options{}
	q4 := Qwen4ExpOptions{}
	applyRuntimeEnv(&opts, &q4, env)
	if q4.Tuning.Prefill.RowLimit != 1024 || !q4.Tuning.Attention.DisablePipeline ||
		q4.Tuning.Prefill.DenseTile != 128 || q4.Tuning.Prefill.DenseThreads != 256 {
		t.Fatalf("env merge on zero opts = %+v", q4)
	}

	// Explicit programmatic numeric values and true bools are preserved.
	q4Prog := Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{RowLimit: 2048, DenseTile: 256, DenseThreads: 512}}}
	applyRuntimeEnv(&opts, &q4Prog, env)
	if q4Prog.Tuning.Prefill.RowLimit != 2048 || q4Prog.Tuning.Prefill.DenseTile != 256 || q4Prog.Tuning.Prefill.DenseThreads != 512 {
		t.Fatalf("explicit programmatic numeric options overwritten by env: %+v", q4Prog)
	}
	// Env never silently clears programmatic true.
	envFalse, _ := config.ParseRuntimeEnv(func(string) (string, bool) { return "", false })
	q4True := Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Attention: AttentionTuning{DisablePipeline: true}}}
	applyRuntimeEnv(&opts, &q4True, envFalse)
	if !q4True.Tuning.Attention.DisablePipeline {
		t.Fatal("unset env cleared programmatic DisablePrefillQSAPipeline=true")
	}

	// Validate mutual exclusion and domain checks.
	valid := Qwen4ExpOptions{}
	if err := valid.Validate(Options{}); err != nil {
		t.Fatalf("zero Qwen4ExpOptions failed Validate: %v", err)
	}
	badCases := []struct {
		name string
		opts Options
		q4   Qwen4ExpOptions
	}{
		{"verify selected conflict", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{MoE: MoETuning{VerifySelected: true, DisableVerifySelected: true}}}},
		{"packed hc down conflict", Options{}, Qwen4ExpOptions{PackedHCDown: true, DisablePackedHCDown: true}},
		{"expert route vs force q8", Options{ForceMoEQ8: true}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{MoE: MoETuning{ExpertRoute: hip.MoEPrefillRouteF16}}}},
		{"bad dense tile", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DenseTile: 64}}}},
		{"bad dense threads", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{DenseThreads: 128}}}},
		{"negative row limit", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{RowLimit: -5}}}},
		{"bad router order", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{MoE: MoETuning{RouterOrder: 3}}}},
		{"bad MMQ direct J", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{MMQDirectTileJ: 16}}}},
		{"bad MMQ swizzle", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{MMQDirectSwizzle: 3}}}},
		{"bad MoE direct-all schedule", Options{}, Qwen4ExpOptions{Tuning: Qwen4TuningOptions{MoE: MoETuning{DirectAllSchedule: 3}}}},
	}
	for _, tc := range badCases {
		if err := tc.q4.Validate(tc.opts); err == nil {
			t.Fatalf("%s passed Validate, want error", tc.name)
		}
	}
}

func TestSessionGraphModeTriStatePure(t *testing.T) {
	cases := []struct {
		modelGraph bool
		opts       SessionOptions
		want       bool
		wantErr    bool
	}{
		{true, SessionOptions{}, true, false},
		{false, SessionOptions{}, false, false},
		{true, SessionOptions{GraphMode: GraphModeForceOff}, false, false},
		{false, SessionOptions{GraphMode: GraphModeForceOn}, true, false},
		{false, SessionOptions{GraphMode: GraphModeInherit, EnableGraph: true}, true, false},
		{true, SessionOptions{GraphMode: GraphMode(99)}, false, true},
	}
	for i, tc := range cases {
		got, err := resolveSessionGraphMode(tc.modelGraph, tc.opts)
		if (err != nil) != tc.wantErr || got != tc.want {
			t.Fatalf("case %d: got (%v, %v), want (%v, wantErr=%v)", i, got, err, tc.want, tc.wantErr)
		}
	}
}

func TestSessionGraphModeOverridesModelOnDevice(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)

	// Model-level EnableGraph=true must not override session GraphModeForceOff.
	gpu, err := OpenQwen4(model, Options{
		BlockSize: 16, Blocks: 16, PrefillChunk: 8, EnableGraph: true, GraphMinSteps: 1,
		KVType: tensor.F32, KVTypeSet: true,
	}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gpu.Close()) }()

	table := memory.NewTable(gpu.Allocator())
	defer table.Release()
	qwen4OK(t, table.Cover(64))
	s, err := gpu.NewSession(table, 0, nil, SessionOptions{GraphMode: GraphModeForceOff, GraphMinSteps: 1})
	qwen4OK(t, err)
	_, err = s.Prefill(qwen4Tokens(8), true)
	qwen4OK(t, err)
	_, err = s.Decode(5)
	qwen4OK(t, err)
	_, err = s.Decode(6)
	qwen4OK(t, err)
	if s.graphEnabled || s.GraphActive() {
		t.Fatal("GraphModeForceOff failed to override model EnableGraph=true")
	}
	qwen4OK(t, s.Close())

	// Model-level EnableGraph=false with session GraphModeForceOn captures.
	table2 := memory.NewTable(gpu.Allocator())
	defer table2.Release()
	qwen4OK(t, table2.Cover(64))
	s2, err := gpu.NewSession(table2, 0, nil, SessionOptions{GraphMode: GraphModeForceOn, GraphMinSteps: 1})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, s2.Close()) }()
	_, err = s2.Prefill(qwen4Tokens(8), true)
	qwen4OK(t, err)
	_, err = s2.Decode(5)
	qwen4OK(t, err)
	_, err = s2.Decode(6)
	qwen4OK(t, err)
	if !s2.graphEnabled || !s2.GraphActive() {
		t.Fatalf("GraphModeForceOn did not enable graph: enabled=%v active=%v", s2.graphEnabled, s2.GraphActive())
	}

	// Invalid GraphMode is rejected by NewSession.
	table3 := memory.NewTable(gpu.Allocator())
	defer table3.Release()
	qwen4OK(t, table3.Cover(32))
	if _, err := gpu.NewSession(table3, 0, nil, SessionOptions{GraphMode: GraphMode(77)}); err == nil {
		t.Fatal("invalid GraphMode accepted by NewSession")
	}
}

func TestOpenQwen4ParsesEnvOnceAndReportsEffectiveConfig(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)

	t.Setenv("YUUKA_QWEN4_NO_QSA_PIPELINE", "1")
	t.Setenv("YUUKA_QWEN4_MTP_PROFILE", "true") // only exact "1" enables profiling
	t.Setenv("YUUKA_QWEN4_REDUCE_COMBINE_BLOCK", "256")

	gpu, err := OpenQwen4(model, Options{
		BlockSize: 16, Blocks: 4, PrefillChunk: 512, KVType: tensor.F32, KVTypeSet: true,
	}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gpu.Close()) }()

	if !gpu.runtimeEnv.DisablePrefillQSAPipeline || !gpu.opts.Tuning.Attention.DisablePipeline {
		t.Fatal("promoted YUUKA_QWEN4_NO_QSA_PIPELINE=1 did not reach model options in OpenQwen4")
	}
	if gpu.runtimeEnv.MTPProfile {
		t.Fatal("YUUKA_QWEN4_MTP_PROFILE=true (not '1') enabled profiling")
	}
	block, count := gpu.qwen4ReduceCombineTile(1000)
	if count != 4 || block != 250 {
		t.Fatalf("ReduceCombineBlock=256 tile for 1000 rows = block=%d count=%d, want 250/4", block, count)
	}

	cfgMap := gpu.EffectiveConfig()
	if cfgMap["abi"] != hip.RequiredABI || cfgMap["kv_format"] != tensor.F32.String() {
		t.Fatalf("EffectiveConfig abi/kv_format = %+v", cfgMap)
	}
	envList, ok := cfgMap["env_overrides"].([]string)
	if !ok || !slices.Contains(envList, "YUUKA_QWEN4_NO_QSA_PIPELINE") || !slices.Contains(envList, "YUUKA_QWEN4_REDUCE_COMBINE_BLOCK") {
		t.Fatalf("EffectiveConfig env_overrides = %v", cfgMap["env_overrides"])
	}
	// Sensitive values are never in env_overrides (only known uppercase names).
	for _, name := range envList {
		if !strings.HasPrefix(name, "YUUKA_QWEN4_") {
			t.Fatalf("unexpected non-env-name entry in env_overrides: %q", name)
		}
	}
}

func TestOpenQwen4FailsOnInvalidRuntimeEnv(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	for _, kv := range [][2]string{
		{"YUUKA_QWEN4_PREFILL_ROW_LIMIT", "0"},
		{"YUUKA_QWEN4_PREFILL_ROW_LIMIT", "nope"},
		{"YUUKA_QWEN4_REDUCE_COMBINE_BLOCK", "-16"},
		{"YUUKA_QWEN4_DENSE_TILE", "77"},
	} {
		t.Run(kv[0]+"="+kv[1], func(t *testing.T) {
			t.Setenv(kv[0], kv[1])
			m, err := OpenQwen4(model, Options{BlockSize: 16, Blocks: 4}, Qwen4ExpOptions{})
			if err == nil || m != nil || !strings.Contains(err.Error(), kv[0]) {
				if m != nil {
					_ = m.Close()
				}
				t.Fatalf("OpenQwen4 with %s=%s returned m=%v err=%v, want named env error", kv[0], kv[1], m != nil, err)
			}
		})
	}
}

func TestOpenQwen4AppliesMigratedKernelPolicyEnv(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	t.Setenv("YUUKA_QWEN4_NO_DENSE_LARGE_RASTER", "1")
	t.Setenv("YUUKA_GDN_ROW_PAIR", "0")
	t.Setenv("YUUKA_F32_ROUTER_ROWMAJOR", "1")
	t.Setenv("YUUKA_MMQ_DIRECT_J", "64")
	gpu, err := OpenQwen4(model, Options{
		BlockSize: 16, Blocks: 4, PrefillChunk: 128, KVType: tensor.F32, KVTypeSet: true,
	}, Qwen4ExpOptions{})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, gpu.Close()) }()
	if !gpu.opts.Tuning.Prefill.DisableDenseLargeRaster || !gpu.opts.Tuning.Prefill.DisableGDNRowPair ||
		gpu.opts.Tuning.MoE.RouterOrder != 1 || gpu.opts.Tuning.Prefill.MMQDirectTileJ != 64 {
		t.Fatalf("migrated env not applied at Open: %+v", gpu.opts)
	}
}
