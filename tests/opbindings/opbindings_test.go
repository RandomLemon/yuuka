package opbindings

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// nativeOnly lists plan opcodes that intentionally have no Go binding. Every
// entry must carry a reason and must not be bound by backend/hip/hip.go; the
// reason is documented in docs/kernels.md.
var nativeOnly = map[string]string{
	"YUUKA_OP_DEQUANT_F16":    "native-only device decoder for operator tests and benchmark fixtures; the Go runtime has no consumer",
	"YUUKA_OP_KV_WRITE":       "dense KV write exercised by native tests; the Go runtime writes paged caches",
	"YUUKA_OP_KV_WRITE_BATCH": "dense batch KV write exercised by native tests; the Go runtime writes paged caches",
}

var opcodeRE = regexp.MustCompile(`(?m)^\s*(YUUKA_OP_[A-Z0-9_]+)\s*=`)

// TestEveryOpcodeHasGoBinding fails when the header declares an opcode that the
// Go bridge never constructs, unless the opcode is on the native-only list.
func TestEveryOpcodeHasGoBinding(t *testing.T) {
	root := filepath.Join("..", "..")
	headerPath := filepath.Join(root, "backend", "hip", "bridge", "yuuka_hip.h")
	header, err := os.ReadFile(headerPath)
	if err != nil {
		t.Fatal(err)
	}
	opcodes := opcodeRE.FindAllStringSubmatch(string(header), -1)
	if len(opcodes) < 75 {
		t.Fatalf("parsed %d opcodes from %s, want at least 75", len(opcodes), headerPath)
	}
	declared := make(map[string]bool, len(opcodes))
	for _, match := range opcodes {
		declared[match[1]] = true
	}

	// The bridge is split across several files by operator family, so scan the
	// whole package. opinfo.go is a name table that mentions every constant
	// without binding it, so it is excluded.
	bindingPaths, err := filepath.Glob(filepath.Join(root, "backend", "hip", "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	if len(bindingPaths) == 0 {
		t.Fatalf("no Go files under backend/hip")
	}
	bound := make(map[string]bool)
	for _, bindingPath := range bindingPaths {
		base := filepath.Base(bindingPath)
		if strings.HasSuffix(base, "_test.go") || base == "opinfo.go" {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), bindingPath, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		ast.Inspect(file, func(node ast.Node) bool {
			sel, ok := node.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			pkg, ok := sel.X.(*ast.Ident)
			if ok && pkg.Name == "C" && strings.HasPrefix(sel.Sel.Name, "YUUKA_OP_") {
				bound[sel.Sel.Name] = true
			}
			return true
		})
	}

	for op := range nativeOnly {
		if !declared[op] {
			t.Errorf("native-only entry %s is not declared by %s", op, headerPath)
		}
	}
	for _, match := range opcodes {
		op := match[1]
		reason, allowlisted := nativeOnly[op]
		if allowlisted {
			if strings.TrimSpace(reason) == "" {
				t.Errorf("%s is allow-listed without a reason", op)
			}
			if bound[op] {
				t.Errorf("%s is allow-listed as native-only but backend/hip binds it; drop the exception", op)
			}
			continue
		}
		if !bound[op] {
			t.Errorf("%s has no Go binding in backend/hip", op)
		}
	}
}
