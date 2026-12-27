package kernelpolicy

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// skipOnError is one t.Skip call that sits inside an `if err != nil` guard in a
// function that is not a device probe.
type skipOnError struct {
	pos      token.Position
	function string
}

// skipVisitor walks one parsed test file and reports skip calls that guard an
// error. It keeps a separate child visitor for an `if err != nil` body so the
// guarded context does not leak into sibling statements.
type skipVisitor struct {
	fset     *token.FileSet
	function string
	inErrIf  bool
	found    *[]skipOnError
}

func (v *skipVisitor) Visit(n ast.Node) ast.Visitor {
	switch x := n.(type) {
	case *ast.FuncDecl:
		child := *v
		if x.Name != nil {
			child.function = x.Name.Name
		}
		return &child
	case *ast.IfStmt:
		// Init and Cond belong to the enclosing context; only the body is
		// guarded by the error check.
		if x.Init != nil {
			ast.Walk(v, x.Init)
		}
		ast.Walk(v, x.Cond)
		body := *v
		if condIsErrNotNil(x.Cond) {
			body.inErrIf = true
		}
		ast.Walk(&body, x.Body)
		if x.Else != nil {
			ast.Walk(v, x.Else)
		}
		return nil
	case *ast.CallExpr:
		if v.inErrIf && isSkipCall(x) && !strings.HasSuffix(v.function, "RequireHIP") {
			*v.found = append(*v.found, skipOnError{pos: v.fset.Position(x.Pos()), function: v.function})
		}
	}
	return v
}

// isSkipCall reports whether the call is a testing skip entry point.
func isSkipCall(call *ast.CallExpr) bool {
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	switch sel.Sel.Name {
	case "Skip", "Skipf", "SkipNow":
		return true
	}
	return false
}

// condIsErrNotNil reports whether a condition compares an error-like operand
// with nil, for example `err != nil` or `openErr != nil`.
func condIsErrNotNil(cond ast.Expr) bool {
	found := false
	ast.Inspect(cond, func(n ast.Node) bool {
		bin, ok := n.(*ast.BinaryExpr)
		if !ok || bin.Op != token.NEQ {
			return true
		}
		left, right := bin.X, bin.Y
		if isNilIdent(right) {
			found = found || isErrOperand(left)
		}
		if isNilIdent(left) {
			found = found || isErrOperand(right)
		}
		return true
	})
	return found
}

func isNilIdent(expr ast.Expr) bool {
	ident, ok := expr.(*ast.Ident)
	return ok && ident.Name == "nil"
}

func isErrOperand(expr ast.Expr) bool {
	switch x := expr.(type) {
	case *ast.Ident:
		return strings.Contains(strings.ToLower(x.Name), "err")
	case *ast.SelectorExpr:
		return strings.Contains(strings.ToLower(x.Sel.Name), "err")
	}
	return false
}

// findSkipOnError parses src and returns every skip call that turns an error
// into a skipped test outside a device probe.
func findSkipOnError(fset *token.FileSet, filename, src string) ([]skipOnError, error) {
	file, err := parser.ParseFile(fset, filename, src, 0)
	if err != nil {
		return nil, err
	}
	var found []skipOnError
	ast.Walk(&skipVisitor{fset: fset, found: &found}, file)
	return found, nil
}

// TestSkipOnErrorDetection covers the detector itself: a skip that turns an
// open error into a green run must be reported, and the two accepted shapes -
// a device probe and a skip that is not guarded by an error - must not be.
func TestSkipOnErrorDetection(t *testing.T) {
	const violating = `package p

import "testing"

func TestOpen(t *testing.T) {
	rt, err := New(model, 16)
	if err != nil {
		t.Skipf("HIP runtime unavailable: %v", err)
	}
	_ = rt
}
`
	const probe = `package p

import "testing"

func qwen35RequireHIP(t *testing.T) {
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	_ = dev.Close()
}
`
	const unguarded = `package p

import (
	"os"
	"testing"
)

func TestRealModel(t *testing.T) {
	if os.Getenv("YUUKA_TEST_MODEL") == "" {
		t.Skip("YUUKA_TEST_MODEL is not set")
	}
}
`
	for _, tc := range []struct {
		name string
		src  string
		want int
	}{
		{"skip on open error", violating, 1},
		{"device probe", probe, 0},
		{"skip without an error guard", unguarded, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			found, err := findSkipOnError(token.NewFileSet(), "snippet.go", tc.src)
			if err != nil {
				t.Fatalf("parse snippet: %v", err)
			}
			if len(found) != tc.want {
				t.Fatalf("detector found %d skip-on-error calls, want %d", len(found), tc.want)
			}
		})
	}
}

// TestNoSkipOnErrorInGPUTests asserts that a GPU test never turns a failure
// into a skipped test: a skip may only come from a device probe helper (a
// function whose name ends in RequireHIP) or from a guard that is not an error
// check, such as an opt-in environment gate or `-short`. Skipping on a model
// open, weight upload, allocation, plan build, or ABI failure would let a
// regression pass as a green run (AGENTS.md section 11.1).
//
// The gate covers engine/gpu. Extending it to another GPU test package
// requires naming that package's device probe helper with the RequireHIP
// suffix so the exception stays a single explicit rule.
func TestNoSkipOnErrorInGPUTests(t *testing.T) {
	repoRoot := filepath.Join("..", "..")
	roots := []string{
		filepath.Join(repoRoot, "engine", "gpu", "core"),
		filepath.Join(repoRoot, "engine", "gpu", "qwen35"),
		filepath.Join(repoRoot, "engine", "gpu", "qwen4exp"),
	}
	fset := token.NewFileSet()
	for _, root := range roots {
		err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() || !strings.HasSuffix(path, "_test.go") {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			found, err := findSkipOnError(fset, path, string(data))
			if err != nil {
				return err
			}
			for _, hit := range found {
				t.Errorf("%s:%d: %s skips on an error; only a device probe (a function whose name ends in RequireHIP) may skip, every other failure must fail the test",
					hit.pos.Filename, hit.pos.Line, hit.function)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", root, err)
		}
	}
}
