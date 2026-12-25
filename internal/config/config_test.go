package config

import (
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

func TestParseProductionRuntimeEnv(t *testing.T) {
	got, err := ParseRuntimeEnv(func(string) (string, bool) { return "", false })
	if err != nil {
		t.Fatal(err)
	}
	if got.MTPAdaptiveDepth || len(got.AppliedEnv) != 0 {
		t.Fatalf("unset env = %+v, want zero", got)
	}

	for _, tc := range []struct {
		val  string
		want bool
	}{
		{"", false}, {"0", false}, {"true", false}, {"TRUE", false},
		{"yes", false}, {"2", false}, {"1", true},
	} {
		env, err := ParseRuntimeEnv(func(k string) (string, bool) {
			if k == "YUUKA_QWEN4_MTP_ADAPTIVE" {
				return tc.val, true
			}
			return "", false
		})
		if err != nil {
			t.Fatalf("MTP_ADAPTIVE=%q error: %v", tc.val, err)
		}
		if env.MTPAdaptiveDepth != tc.want {
			t.Fatalf("MTP_ADAPTIVE=%q gave %v, want %v", tc.val, env.MTPAdaptiveDepth, tc.want)
		}
		if tc.val != "" {
			if !slices.Contains(env.AppliedEnv, "YUUKA_QWEN4_MTP_ADAPTIVE") {
				t.Fatalf("AppliedEnv missing production var for %q", tc.val)
			}
		} else if len(env.AppliedEnv) != 0 {
			t.Fatalf("empty string counted in AppliedEnv: %v", env.AppliedEnv)
		}
	}
}

func TestParseRuntimeEnvIgnoresRetiredMeasurementEnv(t *testing.T) {
	retired := map[string]string{
		"YUUKA_QWEN4_PREFILL_ROW_LIMIT":     "nope",
		"YUUKA_QWEN4_DENSE_TILE":            "77",
		"YUUKA_QWEN4_NO_QSA_PIPELINE":       "1",
		"YUUKA_QWEN4_REDUCE_COMBINE_BLOCK":  "-4",
		"YUUKA_QWEN4_HC_RECON":              "yes",
		"YUUKA_QWEN4_MTP_PROFILE":           "1",
		"YUUKA_QWEN4_NO_DENSE_LARGE_RASTER": "1",
		"YUUKA_F32_ROUTER_ROWMAJOR":         "3",
		"YUUKA_GDN_ROW_PAIR":                "2",
		"YUUKA_MMQ_DIRECT_J":                "16",
	}
	env, err := ParseRuntimeEnv(func(k string) (string, bool) {
		v, ok := retired[k]
		return v, ok
	})
	if err != nil {
		t.Fatalf("retired measurement env returned error: %v", err)
	}
	if env.MTPAdaptiveDepth || len(env.AppliedEnv) != 0 {
		t.Fatalf("retired env affected production RuntimeEnv: %+v", env)
	}
}

func TestClassifyEnvAndLists(t *testing.T) {
	rt := RuntimeEnvNames()
	to := TestOnlyEnvNames()
	cEnvs := CEnvNames()
	if !slices.IsSorted(rt) || !slices.IsSorted(to) {
		t.Fatalf("env name lists must be sorted: rt sorted=%v to sorted=%v", slices.IsSorted(rt), slices.IsSorted(to))
	}
	rtSet := map[string]bool{}
	for _, n := range rt {
		if rtSet[n] {
			t.Fatalf("duplicate runtime env %s", n)
		}
		rtSet[n] = true
		class, ok := ClassifyEnv(n)
		if !ok || class != EnvClassProduction {
			t.Fatalf("ClassifyEnv(%s) = %q/%v, want production/true", n, class, ok)
		}
	}
	toSet := map[string]bool{}
	for _, n := range to {
		if toSet[n] || rtSet[n] {
			t.Fatalf("duplicate or overlapping test-only env %s", n)
		}
		toSet[n] = true
		if !IsTestOnlyEnvName(n) {
			t.Fatalf("IsTestOnlyEnvName(%q) false for catalog entry", n)
		}
		class, ok := ClassifyEnv(n)
		if !ok || class != EnvClassTestOnly {
			t.Fatalf("ClassifyEnv(%s) = %q/%v, want test-only/true", n, class, ok)
		}
	}
	for _, n := range cEnvs {
		if rtSet[n] || toSet[n] {
			t.Fatalf("C env %s overlaps runtime/test-only list", n)
		}
		class, ok := ClassifyEnv(n)
		if !ok || class != EnvClassC {
			t.Fatalf("ClassifyEnv(%s) = %q/%v, want c-side/true", n, class, ok)
		}
	}
	if !IsTestOnlyEnvName("YUUKA_TEST_MODEL") || IsTestOnlyEnvName("YUUKA_QWEN4_NOT_REAL") {
		t.Fatal("IsTestOnlyEnvName prefix handling broken")
	}
	if class, ok := ClassifyEnv("YUUKA_TEST_MODEL"); !ok || class != EnvClassTestOnly {
		t.Fatalf("ClassifyEnv(YUUKA_TEST_MODEL) = %q/%v", class, ok)
	}
	if _, ok := ClassifyEnv("YUUKA_QWEN4_NOT_REAL"); ok {
		t.Fatal("unknown env classified")
	}
}

func TestEnvClassificationConsistencyAndDocsWhitelist(t *testing.T) {
	rtSet := map[string]bool{}
	for _, n := range RuntimeEnvNames() {
		rtSet[n] = true
	}
	toSet := map[string]bool{}
	for _, n := range TestOnlyEnvNames() {
		toSet[n] = true
	}
	cSet := map[string]bool{}
	for _, n := range CEnvNames() {
		cSet[n] = true
	}

	// Every env explicitly referenced or set in *_test.go under YUUKA_QWEN4_ or
	// YUUKA_TEST_ must be classified in production runtime or test-only sets.
	reTest := regexp.MustCompile(`"(YUUKA_(?:QWEN4|TEST)_[A-Z0-9_]+)"`)
	repoRoot := filepath.Join("..", "..")
	_ = filepath.WalkDir(repoRoot, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "build" {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, "_test.go") || strings.HasSuffix(path, "internal/config/config_test.go") {
			return nil
		}
		data, rerr := os.ReadFile(path)
		if rerr != nil {
			return rerr
		}
		for _, m := range reTest.FindAllStringSubmatch(string(data), -1) {
			name := m[1]
			if name == "YUUKA_QWEN4_NO" {
				continue // glob literal YUUKA_QWEN4_NO_* in harness scripts
			}
			if strings.HasPrefix(name, "YUUKA_TEST_") || rtSet[name] || toSet[name] || cSet[name] {
				continue
			}
			t.Errorf("test file %s references unclassified env %s (add to runtimeSpecs or testOnlyQwen4EnvNames)", path, name)
		}
		return nil
	})

	// Every full YUUKA_QWEN4_*/YUUKA_TEST_*/C env token in main design docs must
	// be a real classified name (or documented glob YUUKA_QWEN4_NO).
	reDoc := regexp.MustCompile(`YUUKA_(?:QWEN4|TEST)_[A-Z0-9]+(?:_[A-Z0-9]+)*`)
	docs := []string{
		filepath.Join(repoRoot, "AGENTS.md"),
		filepath.Join(repoRoot, "docs/architecture.md"),
		filepath.Join(repoRoot, "docs/kernels.md"),
		filepath.Join(repoRoot, "docs/serving.md"),
		filepath.Join(repoRoot, "docs/testing.md"),
	}
	allowedDoc := map[string]bool{}
	maps.Copy(allowedDoc, rtSet)
	maps.Copy(allowedDoc, toSet)
	maps.Copy(allowedDoc, cSet)
	for _, doc := range docs {
		data, rerr := os.ReadFile(doc)
		if rerr != nil {
			t.Fatal(rerr)
		}
		seen := map[string]bool{}
		for _, name := range reDoc.FindAllString(string(data), -1) {
			if name == "YUUKA_QWEN4_NO" {
				continue // glob YUUKA_QWEN4_NO_* in docs
			}
			if strings.HasPrefix(name, "YUUKA_TEST_") || allowedDoc[name] {
				continue
			}
			if !seen[name] {
				t.Errorf("doc %s mentions unclassified or non-runtime env %s", doc, name)
				seen[name] = true
			}
		}
	}

	// Production engine/gpu files (core and the architecture packages) must
	// never call os.Getenv/os.LookupEnv.
	reGetenv := regexp.MustCompile(`os\.(Getenv|LookupEnv)\s*\(`)
	gpuRoot := filepath.Join(repoRoot, "engine", "gpu")
	walkErr := filepath.WalkDir(gpuRoot, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if reGetenv.Match(data) {
			rel, _ := filepath.Rel(repoRoot, path)
			t.Errorf("engine/gpu production file %s still calls os.Getenv/os.LookupEnv directly", rel)
		}
		return nil
	})
	if walkErr != nil {
		t.Fatal(walkErr)
	}
}

func TestRetiredRuntimeEnvClassification(t *testing.T) {
	if got := CEnvNames(); len(got) != 0 {
		t.Fatalf("CEnvNames still non-empty: %v", got)
	}
	retired := []string{
		"YUUKA_QWEN4_PREFILL_ROW_LIMIT", "YUUKA_QWEN4_DENSE_TILE",
		"YUUKA_QWEN4_DENSE_THREADS", "YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE",
		"YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE", "YUUKA_QWEN4_REDUCE_COMBINE_BLOCK",
		"YUUKA_QWEN4_HC_RECON", "YUUKA_QWEN4_MTP_PROFILE",
		"YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP", "YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE",
		"YUUKA_QWEN4_NO_MOE_OUT_F16", "YUUKA_QWEN4_NO_PREFILL_TAIL_FAST",
		"YUUKA_QWEN4_NO_QSA_PIPELINE", "YUUKA_QWEN4_NO_QSA_DENSE_SPLIT",
		"YUUKA_QWEN4_NO_GDN_ROWSPLIT", "YUUKA_QWEN4_NO_HC_MIX_RETILE",
		"YUUKA_QWEN4_NO_DENSE_PREFETCH", "YUUKA_QWEN4_NO_MOE_F16_WIDE",
		"YUUKA_QWEN4_NO_HC_COMBINE_NORM", "YUUKA_QWEN4_NO_W8A8",
		"YUUKA_QWEN4_NO_ATTENTION_FUSION", "YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION",
		"YUUKA_QWEN4_NO_MOE_TILES", "YUUKA_QWEN4_NO_ROUTER_TILE",
		"YUUKA_QWEN4_DISABLE_HC_Q8", "YUUKA_QWEN4_DISABLE_DENSE_F16",
		"YUUKA_QWEN4_DISABLE_MOE_F16", "YUUKA_QWEN4_DISABLE_SSM_CONV",
		"YUUKA_QWEN4_DISABLE_REDUCE_COMBINE", "YUUKA_QWEN4_DISABLE_QSA_PACKED",
		"YUUKA_QWEN4_DISABLE_VERIFY_STREAMING", "YUUKA_QWEN4_MOE_F16_REFERENCE",
		"YUUKA_QWEN4_HC_NORM_BF16", "YUUKA_QWEN4_NO_DENSE_LARGE_RASTER",
		"YUUKA_F32_ROUTER_ROWMAJOR", "YUUKA_GDN_ROW_PAIR", "YUUKA_MMQ_DIRECT_J",
	}
	for _, name := range retired {
		class, ok := ClassifyEnv(name)
		if !ok || class != EnvClassTestOnly {
			t.Errorf("retired env %s class = %q/%v, want test-only/true", name, class, ok)
		}
		if slices.Contains(RuntimeEnvNames(), name) {
			t.Errorf("retired env %s still in production RuntimeEnvNames", name)
		}
	}
}
