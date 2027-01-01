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
	"YUUKA_OP_DEQUANT_F16": "native-only device decoder for operator tests and benchmark fixtures; the Go runtime has no consumer",
}

var opcodeRE = regexp.MustCompile(`(?m)^\s*(YUUKA_OP_[A-Z0-9_]+)\s*=`)

// TestEveryOpcodeHasGoBinding fails when the header declares an opcode that
// neither the Go bridge nor the architecture packages ever construct, unless
// the opcode is on the native-only list.
func TestEveryOpcodeHasGoBinding(t *testing.T) {
	root := filepath.Join("..", "..")
	headerPath := filepath.Join(root, "backend", "hip", "bridge", "yuuka_hip.h")
	header, err := os.ReadFile(headerPath)
	if err != nil {
		t.Fatal(err)
	}
	opcodes := opcodeRE.FindAllStringSubmatch(string(header), -1)
	if len(opcodes) < 55 {
		t.Fatalf("parsed %d opcodes from %s, want at least 55 active opcodes", len(opcodes), headerPath)
	}
	declared := make(map[string]bool, len(opcodes))
	for _, match := range opcodes {
		declared[match[1]] = true
	}
	opsDefData, err := os.ReadFile(filepath.Join(root, "backend", "hip", "bridge", "ops.def"))
	if err != nil {
		t.Fatal(err)
	}
	goOpToC := map[string]string{}
	for _, m := range regexp.MustCompile(`(?m)^YUUKA_OP_DESC\(\d+,\s*([A-Z0-9_]+),\s*([A-Za-z0-9_]+),`).
		FindAllStringSubmatch(string(opsDefData), -1) {
		goOpToC[m[2]] = m[1]
	}

	// The bridge is split across several files by operator family, so scan the
	// whole package. opinfo.go and generated opinfo_gen.go are metadata tables
	// that name every opcode constant (including nativeOnly decoders) without
	// adding them as plan operations, so they are excluded from the Add*
	// construction scan.
	bindingPaths, err := filepath.Glob(filepath.Join(root, "backend", "hip", "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	if len(bindingPaths) == 0 {
		t.Fatalf("no Go files under backend/hip")
	}

	// A migrated family plans its operations from the architecture packages
	// instead of backend/hip, so a construction there counts as a binding too.
	archPaths, err := filepath.Glob(filepath.Join(root, "engine", "gpu", "*", "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	if len(archPaths) == 0 {
		t.Fatalf("no Go files under engine/gpu")
	}
	bindingPaths = append(bindingPaths, archPaths...)

	// A migrated builder constructs its operation through the generated op spec
	// instead of the C enum, so a hand-written reference to a spec type counts
	// as a binding. The generated registry does not: it names every opcode.
	opcodeBySpec := map[string]string{}
	genFile, err := parser.ParseFile(token.NewFileSet(),
		filepath.Join(root, "backend", "hip", "op_spec_gen.go"), nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	ast.Inspect(genFile, func(node ast.Node) bool {
		kv, ok := node.(*ast.KeyValueExpr)
		if !ok {
			return true
		}
		lit, ok := kv.Value.(*ast.CompositeLit)
		if !ok {
			return true
		}
		typ, ok := lit.Type.(*ast.Ident)
		if !ok {
			return true
		}
		// The base registry keys on uint32(C.YUUKA_OP_X) and the route registry
		// on uint64(C.YUUKA_OP_X)<<32 | uint64(C.YUUKA_ROUTE_Y); either way the
		// key names the opcode.
		opName := ""
		ast.Inspect(kv.Key, func(inner ast.Node) bool {
			sel, ok := inner.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			pkg, ok := sel.X.(*ast.Ident)
			if !ok {
				return true
			}
			if pkg.Name == "C" && strings.HasPrefix(sel.Sel.Name, "YUUKA_OP_") &&
				!strings.HasPrefix(sel.Sel.Name, "YUUKA_OP_FLAG_") {
				opName = sel.Sel.Name
			} else if pkg.Name == "opinfo" {
				if cName, ok := goOpToC[sel.Sel.Name]; ok {
					opName = cName
				}
			}
			return true
		})
		if opName != "" {
			opcodeBySpec[typ.Name] = opName
		}
		return true
	})
	if len(opcodeBySpec) == 0 {
		t.Fatal("op_spec_gen.go has no opSpecRegistry entries")
	}

	bound := make(map[string]bool)
	for _, bindingPath := range bindingPaths {
		base := filepath.Base(bindingPath)
		if strings.HasSuffix(base, "_test.go") || base == "opinfo.go" || base == "opinfo_gen.go" {
			continue
		}
		head, err := os.ReadFile(bindingPath)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(head[:min(len(head), 200)]), "Code generated") {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), bindingPath, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		ast.Inspect(file, func(node ast.Node) bool {
			switch n := node.(type) {
			case *ast.SelectorExpr:
				pkg, ok := n.X.(*ast.Ident)
				if ok && pkg.Name == "C" && strings.HasPrefix(n.Sel.Name, "YUUKA_OP_") {
					bound[n.Sel.Name] = true
				}
			case *ast.Ident:
				if op, ok := opcodeBySpec[n.Name]; ok {
					bound[op] = true
				}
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
			t.Errorf("%s has no Go binding in backend/hip or engine/gpu", op)
		}
	}
}
