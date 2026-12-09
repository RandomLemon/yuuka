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

// deprecated lists opcodes that ABI 33 keeps for the compatibility window but
// no longer expects to be constructed by the Go bridge: each is replaced by its
// base opcode plus a route selector. A later ABI bump removes them.
var deprecated = map[string]string{
	"YUUKA_OP_MOE_GATE_UP_SELECTED":   "YUUKA_OP_MOE_GATE_UP route YUUKA_ROUTE_MOE_SELECTED",
	"YUUKA_OP_MOE_DOWN_SELECTED":      "YUUKA_OP_MOE_DOWN route YUUKA_ROUTE_MOE_SELECTED",
	"YUUKA_OP_MOE_GATE_UP_Q8":         "YUUKA_OP_MOE_GATE_UP route YUUKA_ROUTE_MOE_Q8",
	"YUUKA_OP_MOE_DOWN_Q8":            "YUUKA_OP_MOE_DOWN route YUUKA_ROUTE_MOE_Q8",
	"YUUKA_OP_MOE_GATE_UP_MMQ":        "YUUKA_OP_MOE_GATE_UP route YUUKA_ROUTE_MOE_MMQ",
	"YUUKA_OP_MOE_DOWN_MMQ":           "YUUKA_OP_MOE_DOWN route YUUKA_ROUTE_MOE_MMQ",
	"YUUKA_OP_MOE_GATE_UP_GROUPED_WS": "YUUKA_OP_MOE_GATE_UP route YUUKA_ROUTE_MOE_GROUPED_WS",
	"YUUKA_OP_MOE_DOWN_GROUPED_WS":    "YUUKA_OP_MOE_DOWN route YUUKA_ROUTE_MOE_GROUPED_WS",
	"YUUKA_OP_MOE_GATE_UP_F16":        "YUUKA_OP_MOE_GATE_UP route YUUKA_ROUTE_MOE_F16",
	"YUUKA_OP_MOE_DOWN_F16":           "YUUKA_OP_MOE_DOWN route YUUKA_ROUTE_MOE_F16",
	"YUUKA_OP_LM_HEAD_WS":             "YUUKA_OP_LM_HEAD route YUUKA_ROUTE_LM_HEAD_WIDE",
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
		if reason, ok := deprecated[op]; ok {
			if strings.TrimSpace(reason) == "" {
				t.Errorf("%s is deprecated-listed without a reason", op)
			}
			if bound[op] {
				t.Errorf("%s is deprecated but backend/hip still binds it; emit %s instead", op, reason)
			}
			continue
		}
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
