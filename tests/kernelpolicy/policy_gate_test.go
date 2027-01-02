package kernelpolicy

import (
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestNoGetenvInKernelOrBridgeProduction asserts AGENTS/architecture rule that
// kernel and bridge production translation units never read environment
// variables at launch or dispatch time: every A/B or route choice must arrive as
// an explicit plan flag/route/field validated at yuuka_plan_add.
func TestNoGetenvInKernelOrBridgeProduction(t *testing.T) {
	repoRoot := filepath.Join("..", "..")
	dirs := []string{
		filepath.Join(repoRoot, "kernels", "hip"),
		filepath.Join(repoRoot, "backend", "hip", "bridge"),
	}
	exts := map[string]bool{".hip": true, ".cpp": true, ".h": true, ".hpp": true, ".cuh": true}
	found := []string{}
	for _, root := range dirs {
		err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				return nil
			}
			if !exts[filepath.Ext(path)] {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			for i, line := range strings.Split(string(data), "\n") {
				trim := strings.TrimSpace(line)
				if strings.HasPrefix(trim, "//") || strings.HasPrefix(trim, "*") {
					continue
				}
				if strings.Contains(trim, "getenv(") {
					rel, _ := filepath.Rel(repoRoot, path)
					found = append(found, rel+":"+itoa(i+1)+": "+trim)
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(found) > 0 {
		t.Fatalf("C++/HIP production sources still read getenv (must be plan params instead):\n%s",
			strings.Join(found, "\n"))
	}

	// Also Go bridge package must not read process env on runtime paths.
	bFiles, err := filepath.Glob(filepath.Join(repoRoot, "backend", "hip", "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range bFiles {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(data), "os.Getenv(") || strings.Contains(string(data), "os.LookupEnv(") {
			t.Errorf("backend/hip Go production file %s reads process env directly", f)
		}
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

func TestTensorAndCPUBackendImportBoundaries(t *testing.T) {
	root := filepath.Join("..", "..")
	parseImports := func(rel string, wantFn func(path string) bool) {
		t.Helper()
		files, err := filepath.Glob(filepath.Join(root, rel, "*.go"))
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			src, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			fset := token.NewFileSet()
			astf, err := parser.ParseFile(fset, f, src, parser.ImportsOnly)
			if err != nil {
				t.Fatalf("%s: %v", f, err)
			}
			for _, imp := range astf.Imports {
				p := strings.Trim(imp.Path.Value, `"`)
				if wantFn(p) {
					t.Errorf("%s imports forbidden dependency %q", f, p)
				}
			}
		}
	}
	parseImports("tensor", func(p string) bool {
		return strings.Contains(p, "/backend/") || strings.Contains(p, "/model/")
	})
	parseImports(filepath.Join("tensor", "quant"), func(p string) bool {
		return strings.Contains(p, "/backend/") || strings.Contains(p, "/model/")
	})
	parseImports(filepath.Join("backend", "cpu"), func(p string) bool {
		return strings.Contains(p, "/backend/hip") || strings.Contains(p, "/model/") || strings.Contains(p, "yuuka/gguf")
	})
}

func TestRootModelPackageImportBoundaries(t *testing.T) {
	root := filepath.Join("..", "..")
	for _, rel := range []string{"model/qwen35", "model/qwen4exp"} {
		files, err := filepath.Glob(filepath.Join(root, rel, "*.go"))
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			src, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			fset := token.NewFileSet()
			af, err := parser.ParseFile(fset, rel+"/"+filepath.Base(f), src, parser.ImportsOnly)
			if err != nil {
				t.Fatalf("%s: %v", f, err)
			}
			for _, imp := range af.Imports {
				p := strings.Trim(imp.Path.Value, `"`)
				if strings.HasSuffix(p, "/ref") ||
					strings.Contains(p, "yuuka/backend/") ||
					strings.HasSuffix(p, "/engine/cpu") ||
					strings.HasSuffix(p, "/serving") {
					t.Errorf("root model file %s imports forbidden package %q", f, p)
				}
			}
		}
	}
}

func TestEngineAndCoreServingLayerImports(t *testing.T) {
	root := filepath.Join("..", "..")
	check := func(rel string, forbidden func(p string) bool) {
		t.Helper()
		files, err := filepath.Glob(filepath.Join(root, rel, "*.go"))
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			src, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			fset := token.NewFileSet()
			af, err := parser.ParseFile(fset, f, src, parser.ImportsOnly)
			if err != nil {
				t.Fatalf("%s: %v", f, err)
			}
			for _, imp := range af.Imports {
				p := strings.Trim(imp.Path.Value, `"`)
				if forbidden(p) {
					t.Errorf("%s imports forbidden layer dependency %q", f, p)
				}
			}
		}
	}
	check("engine", func(p string) bool {
		return strings.Contains(p, "yuuka/model/") || strings.Contains(p, "yuuka/engine/cpu") || strings.Contains(p, "yuuka/engine/gpu") || strings.Contains(p, "yuuka/backend/")
	})
	check("serving", func(p string) bool {
		return strings.Contains(p, "yuuka/gguf") || strings.Contains(p, "yuuka/model/") || strings.Contains(p, "yuuka/tensor") || strings.Contains(p, "yuuka/engine/gpu") || strings.Contains(p, "yuuka/engine/cpu")
	})
	check(filepath.Join("internal", "httpserver"), func(p string) bool {
		return strings.Contains(p, "yuuka/backend/") ||
			strings.Contains(p, "yuuka/gguf") ||
			strings.Contains(p, "yuuka/model/") ||
			strings.Contains(p, "yuuka/engine/gpu") ||
			strings.Contains(p, "yuuka/engine/cpu")
	})
}

// TestEngineGPUArchitecturePackageBoundaries pins the phase-6 engine/gpu split:
// core owns shared scaffolding, the architecture packages import core and their
// own root model package, and architecture packages never import each other,
// serving, internal/modelload, backend/cpu, backend/npu, GGUF parsing, or the
// CPU reference package. Every engine/gpu Go file keeps the HIP/Linux build
// constraint.
func TestEngineGPUArchitecturePackageBoundaries(t *testing.T) {
	root := filepath.Join("..", "..")
	checkTree := func(rel string, forbidden func(p string) bool) {
		t.Helper()
		dir := filepath.Join(root, rel)
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") || strings.HasSuffix(entry.Name(), "_test.go") {
				continue
			}
			path := filepath.Join(dir, entry.Name())
			src, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			fset := token.NewFileSet()
			af, err := parser.ParseFile(fset, path, src, parser.ImportsOnly)
			if err != nil {
				t.Fatalf("%s: %v", path, err)
			}
			for _, imp := range af.Imports {
				p := strings.Trim(imp.Path.Value, `"`)
				if forbidden(p) {
					t.Errorf("%s imports forbidden package %q", path, p)
				}
			}
		}
	}
	checkTree(filepath.Join("engine", "gpu", "core"), func(p string) bool {
		return strings.HasPrefix(p, "github.com/yuuka-ai/yuuka/backend/") && !strings.HasPrefix(p, "github.com/yuuka-ai/yuuka/backend/hip") ||
			strings.Contains(p, "yuuka/gguf") ||
			strings.Contains(p, "yuuka/model/") ||
			strings.Contains(p, "yuuka/serving") ||
			strings.Contains(p, "yuuka/internal/modelload") ||
			strings.Contains(p, "yuuka/engine/gpu/qwen35") ||
			strings.Contains(p, "yuuka/engine/gpu/qwen4exp")
	})
	checkTree(filepath.Join("engine", "gpu", "qwen35"), func(p string) bool {
		return strings.Contains(p, "yuuka/backend/cpu") ||
			strings.Contains(p, "yuuka/backend/npu") ||
			strings.Contains(p, "yuuka/gguf") ||
			strings.Contains(p, "yuuka/engine/gpu/qwen4exp") ||
			strings.Contains(p, "yuuka/serving") ||
			strings.Contains(p, "yuuka/internal/modelload") ||
			strings.Contains(p, "yuuka/model/qwen4exp") ||
			strings.Contains(p, "yuuka/model/qwen35/ref")
	})
	checkTree(filepath.Join("engine", "gpu", "qwen4exp"), func(p string) bool {
		return strings.Contains(p, "yuuka/backend/cpu") ||
			strings.Contains(p, "yuuka/backend/npu") ||
			strings.Contains(p, "yuuka/gguf") ||
			strings.Contains(p, "yuuka/engine/gpu/qwen35") ||
			strings.Contains(p, "yuuka/serving") ||
			strings.Contains(p, "yuuka/internal/modelload") ||
			strings.Contains(p, "yuuka/model/qwen35") ||
			strings.Contains(p, "yuuka/model/qwen4exp/ref")
	})

	// All three packages keep the HIP/Linux build constraint on every Go file,
	// including profile-gated harnesses (which extend the same prefix).
	for _, rel := range []string{
		filepath.Join("engine", "gpu", "core"),
		filepath.Join("engine", "gpu", "route"),
		filepath.Join("engine", "gpu", "qwen35"),
		filepath.Join("engine", "gpu", "qwen4exp"),
	} {
		dir := filepath.Join(root, rel)
		err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() || !strings.HasSuffix(path, ".go") {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			first := strings.SplitN(string(data), "\n", 2)[0]
			if !strings.HasPrefix(first, "//go:build hip && linux") {
				t.Errorf("%s missing //go:build hip && linux constraint (first line %q)", path, first)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestSingleCgoLinkDirectiveFile(t *testing.T) {
	files, err := filepath.Glob(filepath.Join("..", "..", "backend", "hip", "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, f := range files {
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		n := strings.Count(string(src), "#cgo LDFLAGS")
		if n > 0 && filepath.Base(f) != "hip_link.go" {
			t.Errorf("%s contains #cgo LDFLAGS; directives belong only in hip_link.go", f)
		}
		count += n
	}
	if count != 1 {
		t.Fatalf("found %d #cgo LDFLAGS directives, want exactly 1 in hip_link.go", count)
	}
}

func TestHIPWorkflowForkSafety(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", ".github", "workflows", "hip.yml"))
	if err != nil {
		t.Fatal(err)
	}
	text := string(data)
	if strings.Contains(text, "pull_request_target:") {
		t.Error("hip.yml must not use pull_request_target")
	}
	for _, want := range []string{
		"contents: read",
		"github.event.pull_request.head.repo.full_name == github.repository",
		"github.event.label.name == 'run-hip'",
		"timeout-minutes:",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("hip.yml missing required safety element %q", want)
		}
	}
}

// TestNoMeasuredPolicyTablesInNativeDispatch asserts ABI 54 planner ownership:
// measured route/tile/split tables live only in Go, so C++ bridge production
// sources must not mention or call the former native policy helpers.
func TestNoMeasuredPolicyTablesInNativeDispatch(t *testing.T) {
	repoRoot := filepath.Join("..", "..")
	dir := filepath.Join(repoRoot, "backend", "hip", "bridge")
	forbidden := []string{
		"mmq_policy.h",
		"mmq_measured_direct_shape",
		"mmq_direct_q8_tile_j",
		"mmq_direct_swizzle",
		"mmq_direct_serves",
		"attention_prefill_measured_splits",
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if name == "mmq_policy.cpp" || name == "mmq_policy.h" {
			t.Errorf("native measured policy file %s must stay removed", name)
			continue
		}
		if filepath.Ext(name) != ".cpp" && filepath.Ext(name) != ".h" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		text := string(data)
		for _, needle := range forbidden {
			if strings.Contains(text, needle) {
				t.Errorf("native bridge source %s still references measured policy helper %q", name, needle)
			}
		}
	}
}

// TestBackendDoesNotImportRoutePolicy pins the D2 boundary: measured route
// selection lives in engine/gpu/route; the cgo backend keeps structural plan
// validation and capability traits only and never imports the policy package.
func TestBackendDoesNotImportRoutePolicy(t *testing.T) {
	root := filepath.Join("..", "..")
	files, err := filepath.Glob(filepath.Join(root, "backend", "hip", "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		fset := token.NewFileSet()
		af, err := parser.ParseFile(fset, f, src, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		for _, imp := range af.Imports {
			p := strings.Trim(imp.Path.Value, `"`)
			if p == "github.com/yuuka-ai/yuuka/engine/gpu/route" {
				t.Errorf("%s imports measured route policy; backend must consume explicit plan values", f)
			}
		}
	}
}
