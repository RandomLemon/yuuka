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

// skipOnError is one t.Skip call that turns an error into a skipped test
// although the error did not come from opening a device.
type skipOnError struct {
	pos      token.Position
	function string
}

// skipVisitor walks one parsed test file and reports skip calls that guard an
// error which did not come from a device open. It walks block statements
// statement by statement so an `if err != nil` guard can be attributed to the
// assignment that produced the error in the same block.
type skipVisitor struct {
	fset     *token.FileSet
	function string
	// guarded is set inside the body of an `if err != nil` guard.
	guarded bool
	// deviceOpen is set when the error that guards the current block was
	// produced by a device-open call in the same block.
	deviceOpen bool
	found      *[]skipOnError
}

func (v *skipVisitor) Visit(n ast.Node) ast.Visitor {
	switch x := n.(type) {
	case *ast.FuncDecl:
		child := *v
		if x.Name != nil {
			child.function = x.Name.Name
		}
		return &child
	case *ast.BlockStmt:
		for i, stmt := range x.List {
			if ifs, ok := stmt.(*ast.IfStmt); ok && condIsErrNotNil(ifs.Cond) {
				child := *v
				child.guarded = true
				// The error may come from the guard's own init clause, as in
				// `if _, err := hip.Open(0); err != nil`, or from an earlier
				// statement in the same block.
				prior := x.List[:i]
				if ifs.Init != nil {
					prior = append([]ast.Stmt{ifs.Init}, prior...)
				}
				child.deviceOpen = errorFromDeviceOpen(prior, ifs.Cond)
				ast.Walk(&child, ifs)
				continue
			}
			ast.Walk(v, stmt)
		}
		return nil
	case *ast.CallExpr:
		if v.guarded && isSkipCall(x) && !v.deviceOpen &&
			!strings.HasSuffix(v.function, "RequireHIP") {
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

// errOperandName returns the name of the error operand a condition compares
// with nil, or an empty string when the operand is not a plain identifier.
func errOperandName(cond ast.Expr) string {
	name := ""
	ast.Inspect(cond, func(n ast.Node) bool {
		bin, ok := n.(*ast.BinaryExpr)
		if !ok || bin.Op != token.NEQ {
			return true
		}
		if isNilIdent(bin.Y) {
			if ident, ok := bin.X.(*ast.Ident); ok && isErrOperand(ident) {
				name = ident.Name
			}
		}
		if isNilIdent(bin.X) {
			if ident, ok := bin.Y.(*ast.Ident); ok && isErrOperand(ident) {
				name = ident.Name
			}
		}
		return true
	})
	return name
}

// errorFromDeviceOpen reports whether the error a guard checks was assigned by
// a device-open call earlier in the same block. Only that failure may skip a
// test: every other failure - model open, weight upload, allocation, plan
// build, backend construction - must fail the test.
func errorFromDeviceOpen(prior []ast.Stmt, cond ast.Expr) bool {
	name := errOperandName(cond)
	if name == "" {
		return false
	}
	for i := len(prior) - 1; i >= 0; i-- {
		assign, ok := prior[i].(*ast.AssignStmt)
		if !ok {
			continue
		}
		matched := false
		for _, lhs := range assign.Lhs {
			if ident, ok := lhs.(*ast.Ident); ok && ident.Name == name {
				matched = true
				break
			}
		}
		if !matched {
			continue
		}
		// A call that returns several values has one right-hand side; any
		// other multi-value assignment maps left to right by position.
		if len(assign.Rhs) == 1 {
			return isDeviceOpenCall(assign.Rhs[0])
		}
		for j, lhs := range assign.Lhs {
			ident, ok := lhs.(*ast.Ident)
			if ok && ident.Name == name && j < len(assign.Rhs) {
				return isDeviceOpenCall(assign.Rhs[j])
			}
		}
	}
	return false
}

// isDeviceOpenCall reports whether an expression opens a device, that is a
// call to Open with or without a package qualifier.
func isDeviceOpenCall(expr ast.Expr) bool {
	call, ok := expr.(*ast.CallExpr)
	if !ok {
		return false
	}
	switch fun := call.Fun.(type) {
	case *ast.Ident:
		return fun.Name == "Open"
	case *ast.SelectorExpr:
		return fun.Sel.Name == "Open"
	}
	return false
}

// findSkipOnError parses src and returns every skip call that turns an error
// that did not come from a device open into a skipped test.
func findSkipOnError(fset *token.FileSet, filename, src string) ([]skipOnError, error) {
	file, err := parser.ParseFile(fset, filename, src, 0)
	if err != nil {
		return nil, err
	}
	var found []skipOnError
	ast.Walk(&skipVisitor{fset: fset, found: &found}, file)
	return found, nil
}

// TestSkipOnErrorDetection covers the detector itself: only a device-open
// failure may skip, and a skip that is not guarded by an error is always fine.
func TestSkipOnErrorDetection(t *testing.T) {
	const openFailure = `package p

import "testing"

func TestModel(t *testing.T) {
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	_ = dev
}
`
	const buildFailure = `package p

import "testing"

func TestBackend(t *testing.T) {
	backend, err := NewQwen35GPUBackend(model, "key", 16, 8, 32, false)
	if err != nil {
		t.Skipf("HIP backend unavailable: %v", err)
	}
	_ = backend
}
`
	const probe = `package p

import "testing"

func qwen35RequireHIP(t *testing.T) {
	dev, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	_ = dev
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
		{"device open failure", openFailure, 0},
		{"backend construction failure", buildFailure, 1},
		{"named device probe", probe, 0},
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
// into a skipped test. A skip may only come from a device-open failure or from
// a guard that is not an error check, such as an opt-in environment gate or
// `-short`. Skipping on a model open, weight upload, allocation, plan build,
// backend construction, or ABI failure would let a regression pass as a green
// run (AGENTS.md section 11.1).
func TestNoSkipOnErrorInGPUTests(t *testing.T) {
	repoRoot := filepath.Join("..", "..")
	roots := []string{
		filepath.Join(repoRoot, "backend", "hip"),
		filepath.Join(repoRoot, "engine", "gpu", "core"),
		filepath.Join(repoRoot, "engine", "gpu", "qwen35"),
		filepath.Join(repoRoot, "engine", "gpu", "qwen4exp"),
		filepath.Join(repoRoot, "internal", "modelload"),
		filepath.Join(repoRoot, "serving", "hipbackend"),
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
				t.Errorf("%s:%d: %s skips on an error that did not come from opening a device; only a device-open failure may skip, every other failure must fail the test",
					hit.pos.Filename, hit.pos.Line, hit.function)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", root, err)
		}
	}
}
