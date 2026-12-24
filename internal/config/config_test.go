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

func TestParseRuntimeEnvDefaultsAndTruthRules(t *testing.T) {
	got, err := ParseRuntimeEnv(func(string) (string, bool) { return "", false })
	if err != nil {
		t.Fatal(err)
	}
	want := RuntimeEnv{HCRestageRecon: true}
	if !reflectRuntimeEnvEqual(got, want) {
		t.Fatalf("unset env = %+v, want %+v", got, want)
	}

	// Exact "1" truth rule across all opt-out boolean variables.
	boolNames := []string{
		"YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP", "YUUKA_QWEN4_NO_QSA_PIPELINE",
		"YUUKA_QWEN4_NO_GDN_ROWSPLIT", "YUUKA_QWEN4_MTP_PROFILE",
	}
	for _, name := range boolNames {
		for _, tc := range []struct {
			val  string
			want bool
		}{{"", false}, {"0", false}, {"true", false}, {"TRUE", false}, {"yes", false}, {"2", false}, {"1", true}} {
			env, err := ParseRuntimeEnv(func(k string) (string, bool) {
				if k == name {
					return tc.val, true
				}
				return "", false
			})
			if err != nil {
				t.Fatalf("%s=%q error: %v", name, tc.val, err)
			}
			switch name {
			case "YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP":
				if env.DisableSharedExpertOverlap != tc.want {
					t.Fatalf("%s=%q gave %v", name, tc.val, env.DisableSharedExpertOverlap)
				}
			case "YUUKA_QWEN4_NO_QSA_PIPELINE":
				if env.DisablePrefillQSAPipeline != tc.want {
					t.Fatalf("%s=%q gave %v", name, tc.val, env.DisablePrefillQSAPipeline)
				}
			case "YUUKA_QWEN4_NO_GDN_ROWSPLIT":
				if env.DisablePrefillGDNRowSplit != tc.want {
					t.Fatalf("%s=%q gave %v", name, tc.val, env.DisablePrefillGDNRowSplit)
				}
			case "YUUKA_QWEN4_MTP_PROFILE":
				if env.MTPProfile != tc.want {
					t.Fatalf("%s=%q gave %v (must be exact 1)", name, tc.val, env.MTPProfile)
				}
			}
			if tc.val != "" {
				if !slices.Contains(env.AppliedEnv, name) {
					t.Fatalf("AppliedEnv missing %s for value %q", name, tc.val)
				}
			} else if slices.Contains(env.AppliedEnv, name) {
				t.Fatalf("empty string counted as AppliedEnv for %s", name)
			}
		}
	}

	// Default-on HCRestageRecon.
	for val, wantRecon := range map[string]bool{"": true, "1": true, "0": false} {
		env, err := ParseRuntimeEnv(func(k string) (string, bool) {
			if k == "YUUKA_QWEN4_HC_RECON" {
				return val, true
			}
			return "", false
		})
		if err != nil || env.HCRestageRecon != wantRecon {
			t.Fatalf("HC_RECON=%q: recon=%v err=%v, want %v", val, env.HCRestageRecon, err, wantRecon)
		}
	}
	if _, err := ParseRuntimeEnv(func(k string) (string, bool) {
		return map[string]string{"YUUKA_QWEN4_HC_RECON": "yes"}[k], k == "YUUKA_QWEN4_HC_RECON"
	}); err == nil {
		t.Fatal("HC_RECON=yes accepted, want error")
	}
}

func TestParseRuntimeEnvRowLimitAndNumericValidation(t *testing.T) {
	for _, valid := range []string{"1", "8192", "16384"} {
		env, err := ParseRuntimeEnv(func(k string) (string, bool) {
			return map[string]string{"YUUKA_QWEN4_PREFILL_ROW_LIMIT": valid}[k], k == "YUUKA_QWEN4_PREFILL_ROW_LIMIT"
		})
		if err != nil {
			t.Fatalf("row limit %q rejected: %v", valid, err)
		}
		// compare int
		switch valid {
		case "1":
			if env.PrefillRowLimit != 1 {
				t.Fatal(env)
			}
		case "8192":
			if env.PrefillRowLimit != 8192 {
				t.Fatal(env)
			}
		case "16384":
			if env.PrefillRowLimit != 16384 {
				t.Fatal(env)
			}
		}
	}
	for _, invalid := range []string{"0", "-5", "-1", "nope", " 8192", "8192.5"} {
		_, err := ParseRuntimeEnv(func(k string) (string, bool) {
			return map[string]string{"YUUKA_QWEN4_PREFILL_ROW_LIMIT": invalid}[k], k == "YUUKA_QWEN4_PREFILL_ROW_LIMIT"
		})
		if err == nil || !strings.Contains(err.Error(), "YUUKA_QWEN4_PREFILL_ROW_LIMIT") {
			t.Fatalf("row limit %q error = %v, want named variable error", invalid, err)
		}
	}
	// Invalid REDUCE_COMBINE_BLOCK must error (was silently ignored before).
	_, err := ParseRuntimeEnv(func(k string) (string, bool) {
		return map[string]string{"YUUKA_QWEN4_REDUCE_COMBINE_BLOCK": "-4"}[k], k == "YUUKA_QWEN4_REDUCE_COMBINE_BLOCK"
	})
	if err == nil || !strings.Contains(err.Error(), "YUUKA_QWEN4_REDUCE_COMBINE_BLOCK") {
		t.Fatalf("REDUCE_COMBINE_BLOCK=-4 error = %v", err)
	}
	// DENSE_TILE / DENSE_THREADS restricted values.
	for _, bad := range []struct{ k, v string }{
		{"YUUKA_QWEN4_DENSE_TILE", "64"}, {"YUUKA_QWEN4_DENSE_TILE", "bad"},
		{"YUUKA_QWEN4_DENSE_THREADS", "128"}, {"YUUKA_QWEN4_DENSE_THREADS", "1024"},
	} {
		_, err := ParseRuntimeEnv(func(k string) (string, bool) {
			return map[string]string{bad.k: bad.v}[k], k == bad.k
		})
		if err == nil {
			t.Fatalf("%s=%s accepted, want error", bad.k, bad.v)
		}
	}
}

func reflectRuntimeEnvEqual(a, b RuntimeEnv) bool {
	// slices.Equal for AppliedEnv plus comparable struct fields.
	return a.PrefillRowLimit == b.PrefillRowLimit &&
		a.DisableSharedExpertOverlap == b.DisableSharedExpertOverlap &&
		a.HCRestageRecon == b.HCRestageRecon &&
		a.DisablePrefillQSAPipeline == b.DisablePrefillQSAPipeline &&
		slices.Equal(a.AppliedEnv, b.AppliedEnv)
}

func TestEnvClassificationConsistencyAndDocsWhitelist(t *testing.T) {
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
	}
	for _, n := range cEnvs {
		if rtSet[n] || toSet[n] {
			t.Fatalf("C env %s overlaps runtime/test-only list", n)
		}
	}
	if !IsTestOnlyEnvName("YUUKA_TEST_MODEL") || IsTestOnlyEnvName("YUUKA_QWEN4_NOT_REAL") {
		t.Fatal("IsTestOnlyEnvName prefix handling broken")
	}

	// Every env explicitly referenced or set in *_test.go under YUUKA_QWEN4_ or
	// YUUKA_TEST_ must be classified in runtime, test-only, or C-side sets.
	reTest := regexp.MustCompile(`"(YUUKA_(?:QWEN4|TEST)_[A-Z0-9_]+)"`)
	cSet := map[string]bool{}
	for _, n := range cEnvs {
		cSet[n] = true
	}
	// Walk full repository root (internal/config -> ../..).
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
	// be a real whitelisted name (or documented glob YUUKA_QWEN4_NO).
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
	for _, n := range cEnvs {
		allowedDoc[n] = true
	}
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

	// Production engine/gpu files must never call os.Getenv/os.LookupEnv after
	// Step 4.1 centralizes env parsing at model Open.
	reGetenv := regexp.MustCompile(`os\.(Getenv|LookupEnv)\s*\(`)
	entries, rerr := os.ReadDir(filepath.Join(repoRoot, "engine", "gpu"))
	if rerr != nil {
		t.Fatal(rerr)
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		data, rerr := os.ReadFile(filepath.Join(repoRoot, "engine", "gpu", name))
		if rerr != nil {
			t.Fatal(rerr)
		}
		if reGetenv.Match(data) {
			t.Errorf("engine/gpu production file %s still calls os.Getenv/os.LookupEnv directly", name)
		}
	}
}

func TestMigratedCEnvOptionsInRuntimeParser(t *testing.T) {
	if got := CEnvNames(); len(got) != 0 {
		t.Fatalf("CEnvNames still non-empty after Step 4.3 migration: %v", got)
	}
	// All four migrated env names are in runtime specs now.
	rtSet := map[string]bool{}
	for _, n := range RuntimeEnvNames() {
		rtSet[n] = true
	}
	for _, n := range []string{
		"YUUKA_QWEN4_NO_DENSE_LARGE_RASTER", "YUUKA_GDN_ROW_PAIR",
		"YUUKA_F32_ROUTER_ROWMAJOR", "YUUKA_MMQ_DIRECT_J",
	} {
		if !rtSet[n] {
			t.Fatalf("migrated env %s missing from RuntimeEnvNames", n)
		}
	}

	// GDN row pair default-on: unset or "1" keeps enabled (Disable=false), "0" disables.
	for val, wantDis := range map[string]bool{"": false, "1": false, "0": true} {
		env, err := ParseRuntimeEnv(func(k string) (string, bool) {
			return val, k == "YUUKA_GDN_ROW_PAIR"
		})
		if err != nil || env.DisableGDNRowPair != wantDis {
			t.Fatalf("GDN_ROW_PAIR=%q -> disable=%v err=%v, want %v", val, env.DisableGDNRowPair, err, wantDis)
		}
	}
	// Router order: "" -> 0 measured, "1" -> 1 row-major, "0" -> 2 column-major.
	for val, wantOrder := range map[string]int{"": 0, "1": 1, "0": 2} {
		env, err := ParseRuntimeEnv(func(k string) (string, bool) {
			return val, k == "YUUKA_F32_ROUTER_ROWMAJOR"
		})
		if err != nil || env.F32RouterOrder != wantOrder {
			t.Fatalf("F32_ROUTER_ROWMAJOR=%q -> order=%d err=%v, want %d", val, env.F32RouterOrder, err, wantOrder)
		}
	}
	// MMQ direct J: "" or "0" -> 0 auto, "32"/"64" explicit.
	for val, wantJ := range map[string]int{"": 0, "0": 0, "32": 32, "64": 64} {
		env, err := ParseRuntimeEnv(func(k string) (string, bool) {
			return val, k == "YUUKA_MMQ_DIRECT_J"
		})
		if err != nil || env.MMQDirectTileJ != wantJ {
			t.Fatalf("MMQ_DIRECT_J=%q -> j=%d err=%v, want %d", val, env.MMQDirectTileJ, err, wantJ)
		}
	}
	// Invalid values error with env name.
	for _, bad := range [][2]string{
		{"YUUKA_GDN_ROW_PAIR", "2"}, {"YUUKA_F32_ROUTER_ROWMAJOR", "3"},
		{"YUUKA_MMQ_DIRECT_J", "16"}, {"YUUKA_MMQ_DIRECT_J", "bad"},
	} {
		_, err := ParseRuntimeEnv(func(k string) (string, bool) {
			return map[string]string{bad[0]: bad[1]}[k], k == bad[0]
		})
		if err == nil || !strings.Contains(err.Error(), bad[0]) {
			t.Fatalf("%s=%s error = %v, want named env error", bad[0], bad[1], err)
		}
	}
	// Dense large raster opt-out: exact "1" only.
	env, err := ParseRuntimeEnv(func(k string) (string, bool) {
		return "1", k == "YUUKA_QWEN4_NO_DENSE_LARGE_RASTER"
	})
	if err != nil || !env.DisableDenseLargeRaster {
		t.Fatalf("NO_DENSE_LARGE_RASTER=1 not parsed: %+v %v", env, err)
	}
}
