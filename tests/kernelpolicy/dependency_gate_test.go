package kernelpolicy

import (
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// goListDeps runs `go list -deps` for one package pattern with optional build
// tags and returns the dependency import paths.
func goListDeps(t *testing.T, tags, pkg string) []string {
	t.Helper()
	args := []string{"list", "-deps"}
	if tags != "" {
		args = append(args, "-tags", tags)
	}
	args = append(args, pkg)
	cmd := exec.Command("go", args...)
	cmd.Dir = filepath.Join("..", "..")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go %s: %v\n%s", strings.Join(args, " "), err, out)
	}
	var deps []string
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if line != "" {
			deps = append(deps, line)
		}
	}
	return deps
}

// TestCgoFreeBoundaryTransitiveDependencies pins the transitive layer property
// the design documents claim: the root engine, core serving, and HTTP server
// reach no cgo/HIP backend dependency even when built with `-tags hip`.
// Direct-import restrictions are enforced separately by AST checks; a package
// such as tokenizer may pull gguf and tensor transitively, so those are not
// transitive boundaries.
func TestCgoFreeBoundaryTransitiveDependencies(t *testing.T) {
	forbidden := []string{
		"github.com/yuuka-ai/yuuka/backend/hip",
		"github.com/yuuka-ai/yuuka/serving/hipbackend",
		"github.com/yuuka-ai/yuuka/serving/cpu",
		"github.com/yuuka-ai/yuuka/engine/gpu",
	}
	for _, tags := range []string{"", "hip"} {
		for _, pkg := range []string{"./serving", "./engine", "./internal/httpserver"} {
			deps := goListDeps(t, tags, pkg)
			set := make(map[string]bool, len(deps))
			for _, dep := range deps {
				set[dep] = true
			}
			for _, want := range forbidden {
				if set[want] {
					t.Errorf("go list -deps -tags %q %s includes forbidden dependency %s", tags, pkg, want)
				}
			}
			// The standard library net/http package may pull runtime/cgo
			// through net when CGO_ENABLED=1; the cgo-free contract applies to
			// the core serving and engine packages, whose dependency closure
			// must stay pure Go under both tag sets.
			if pkg != "./internal/httpserver" && set["runtime/cgo"] {
				t.Errorf("go list -deps -tags %q %s includes runtime/cgo", tags, pkg)
			}
		}
	}
}

// TestServingAndEngineDirectImportsRestated pins the direct-import boundary
// that stays valid alongside the transitive cgo-free property. It documents
// that serving and root engine do not directly import cgo/HIP packages,
// backend implementations, or model packages.
func TestServingAndEngineDirectImportsRestated(t *testing.T) {
	for _, tags := range []string{"", "hip"} {
		for _, pkg := range []string{"./serving", "./engine"} {
			cmd := exec.Command("go", "list", "-f", `{{join .Imports "\n"}}`, pkg)
			if tags != "" {
				cmd = exec.Command("go", "list", "-tags", tags, "-f", `{{join .Imports "\n"}}`, pkg)
			}
			cmd.Dir = filepath.Join("..", "..")
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("go list imports %s: %v\n%s", pkg, err, out)
			}
			for _, imp := range strings.Split(strings.TrimSpace(string(out)), "\n") {
				if strings.Contains(imp, "yuuka/backend/") ||
					strings.Contains(imp, "yuuka/engine/gpu") ||
					strings.Contains(imp, "yuuka/engine/cpu") ||
					strings.Contains(imp, "yuuka/model/") ||
					strings.Contains(imp, "yuuka/gguf") ||
					strings.Contains(imp, "yuuka/tensor") {
					t.Errorf("direct import %s in %s (tags %q) violates direct-import boundary", imp, pkg, tags)
				}
			}
		}
	}
}
