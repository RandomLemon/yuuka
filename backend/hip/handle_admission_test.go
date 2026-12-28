//go:build hip && linux

package hip

import (
	"go/ast"
	"go/parser"
	"go/token"
	"sort"
	"testing"
)

// handleVars are the parameter names the submission paths use for a stream or
// event handle. Streams and events have no native reference count, so a native
// call may only dereference one after the matching gate admitted it; a
// concurrent Close would otherwise free the handle underneath the call.
var handleVars = map[string]bool{"stream": true, "side": true, "event": true}

// TestSubmissionPathsAdmitHandlesBeforeDereference keeps the handle gate
// honest: every function in the two handle-owning files that dereferences a
// stream or event handle must also admit that handle, except the destroy paths
// that run inside Close.
//
// The concurrency tests in lifetime_test.go exercise these paths, but they
// cannot prove the absence of a use-after-free, so this check is what stops a
// new submission path from skipping the gate.
func TestSubmissionPathsAdmitHandlesBeforeDereference(t *testing.T) {
	for _, name := range []string{"hip_device.go", "hip_plan.go"} {
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			dereferenced := map[string]bool{}
			admitted := map[string]bool{}
			ast.Inspect(fn.Body, func(node ast.Node) bool {
				sel, ok := node.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				ident, ok := sel.X.(*ast.Ident)
				if !ok || !handleVars[ident.Name] {
					return true
				}
				switch sel.Sel.Name {
				case "ptr":
					dereferenced[ident.Name] = true
				case "acquire":
					admitted[ident.Name] = true
				}
				return true
			})
			if len(dereferenced) == 0 || fn.Name.Name == "Close" {
				continue
			}
			var unguarded []string
			for handle := range dereferenced {
				if !admitted[handle] {
					unguarded = append(unguarded, handle)
				}
			}
			if len(unguarded) == 0 {
				continue
			}
			sort.Strings(unguarded)
			t.Errorf("%s: %s dereferences %v without admitting it; a concurrent Close can free the handle underneath the call",
				fset.Position(fn.Pos()), fn.Name.Name, unguarded)
		}
	}
}
