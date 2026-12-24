package opbindings

import (
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// opsDefRow is one parsed line of backend/hip/bridge/ops.def.
type opsDefRow struct {
	macro string
	args  []string
	line  int
}

var opsRoleTokens = map[string]string{
	"none":        "RoleUnused",
	"weight":      "RoleWeight",
	"activation":  "RoleActivation",
	"accumulator": "RoleAccumulator",
	"output":      "RoleOutput",
	"state":       "RoleState",
	"pool":        "RolePool",
	"table":       "RoleTable",
	"scratch":     "RoleScratch",
	"control":     "RoleControl",
}

func stripSpaces(s string) string {
	return strings.Map(func(r rune) rune {
		if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
			return -1
		}
		return r
	}, s)
}

func unquoteField(t *testing.T, s string) string {
	t.Helper()
	v, err := strconv.Unquote(s)
	if err != nil {
		t.Fatalf("expected quoted string, got %q: %v", s, err)
	}
	return v
}

func readOpsDef(t *testing.T, root string) ([]opsDefRow, map[int]int) {
	t.Helper()
	path := filepath.Join(root, "backend", "hip", "bridge", "ops.def")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	lineRE := regexp.MustCompile(`^([A-Z_]+)\((.*)\)$`)
	var rows []opsDefRow
	slots := make(map[int]int) // slot -> count
	for i, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "//") || strings.HasPrefix(line, "#") {
			continue
		}
		m := lineRE.FindStringSubmatch(line)
		if m == nil {
			t.Fatalf("ops.def:%d malformed line %q", i+1, line)
		}
		parts := strings.Split(m[2], ",")
		for j := range parts {
			parts[j] = strings.TrimSpace(parts[j])
		}
		rows = append(rows, opsDefRow{macro: m[1], args: parts, line: i + 1})
		switch m[1] {
		case "YUUKA_OP_HOLE":
			if len(parts) != 1 {
				t.Fatalf("ops.def:%d YUUKA_OP_HOLE expects 1 arg", i+1)
			}
			n, err := strconv.Atoi(parts[0])
			if err != nil {
				t.Fatalf("ops.def:%d bad hole number: %v", i+1, err)
			}
			slots[n]++
		case "YUUKA_OP_DESC":
			if len(parts) != 10 {
				t.Fatalf("ops.def:%d YUUKA_OP_DESC expects 10 args, got %d", i+1, len(parts))
			}
			n, err := strconv.Atoi(parts[0])
			if err != nil {
				t.Fatalf("ops.def:%d bad opcode number: %v", i+1, err)
			}
			slots[n]++
			for _, r := range parts[7:10] {
				if _, ok := opsRoleTokens[r]; !ok {
					t.Fatalf("ops.def:%d unknown role token %q", i+1, r)
				}
			}
		case "YUUKA_ROUTE_CONST":
			if len(parts) != 2 {
				t.Fatalf("ops.def:%d YUUKA_ROUTE_CONST expects 2 args", i+1)
			}
		case "YUUKA_ROUTE_OP":
			if len(parts) != 8 {
				t.Fatalf("ops.def:%d YUUKA_ROUTE_OP expects 8 args, got %d", i+1, len(parts))
			}
			for _, r := range parts[5:8] {
				if _, ok := opsRoleTokens[r]; !ok {
					t.Fatalf("ops.def:%d unknown route role token %q", i+1, r)
				}
			}
		default:
			t.Fatalf("ops.def:%d unknown macro %s", i+1, m[1])
		}
	}
	return rows, slots
}

func parseHeaderEnums(t *testing.T, root string) (ops map[string]int, routes map[string]int, abi int) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, "backend", "hip", "bridge", "yuuka_hip.h"))
	if err != nil {
		t.Fatal(err)
	}
	src := string(data)
	ops = map[string]int{}
	for _, m := range regexp.MustCompile(`(?m)^\s*(YUUKA_OP_[A-Z0-9_]+)\s*=\s*(\d+)`).FindAllStringSubmatch(src, -1) {
		n, _ := strconv.Atoi(m[2])
		ops[m[1]] = n
	}
	routes = map[string]int{}
	rm := regexp.MustCompile(`(?s)typedef enum yuuka_route \{(.*?)\}\s*yuuka_route;`).FindStringSubmatch(src)
	if rm == nil {
		t.Fatal("yuuka_route enum block not found")
	}
	for _, m := range regexp.MustCompile(`(YUUKA_ROUTE_[A-Z0-9_]+)\s*=\s*(\d+)`).FindAllStringSubmatch(rm[1], -1) {
		n, _ := strconv.Atoi(m[2])
		routes[m[1]] = n
	}
	abiM := regexp.MustCompile(`#define\s+YUUKA_HIP_ABI_VERSION\s+(\d+)`).FindStringSubmatch(src)
	if abiM == nil {
		t.Fatal("YUUKA_HIP_ABI_VERSION not found")
	}
	abi, _ = strconv.Atoi(abiM[1])
	return ops, routes, abi
}

func TestOpsDefMatchesHeaderAndGeneratedGo(t *testing.T) {
	root := filepath.Join("..", "..")
	rows, slots := readOpsDef(t, root)
	opEnums, routeEnums, abiVersion := parseHeaderEnums(t, root)

	// 1. Slot coverage 0..maxOpcode exactly once, holes disjoint from active enum values.
	maxCode := 0
	activeNums := map[int]string{}
	for name, num := range opEnums {
		activeNums[num] = name
		if num > maxCode {
			maxCode = num
		}
	}
	if len(slots) != maxCode+1 {
		t.Fatalf("ops.def covers %d distinct slots, header max code is %d", len(slots), maxCode)
	}
	for s, count := range slots {
		if count != 1 || s < 0 || s > maxCode {
			t.Fatalf("ops.def slot %d appears %d times or out of 0..%d range", s, count, maxCode)
		}
	}

	// Check YUUKA_OP_DESC and YUUKA_ROUTE_CONST bindings against header values.
	opDescByNum := map[int][]string{}
	goOpNameSeen := map[string]bool{}
	for _, r := range rows {
		switch r.macro {
		case "YUUKA_OP_HOLE":
			n, _ := strconv.Atoi(r.args[0])
			if _, active := activeNums[n]; active {
				t.Errorf("ops.def:%d slot %d is an active header opcode %s, cannot be a hole", r.line, n, activeNums[n])
			}
		case "YUUKA_OP_DESC":
			n, _ := strconv.Atoi(r.args[0])
			cEnum, goName := r.args[1], r.args[2]
			if headerNum, ok := opEnums[cEnum]; !ok || headerNum != n {
				t.Errorf("ops.def:%d YUUKA_OP_DESC num=%d C_ENUM=%s does not match header value %d (present=%v)",
					r.line, n, cEnum, headerNum, ok)
			}
			if n < 1 {
				t.Errorf("ops.def:%d active opcode must have num >= 1", r.line)
			}
			if goOpNameSeen[goName] {
				t.Errorf("duplicate Go opcode name %s", goName)
			}
			goOpNameSeen[goName] = true
			opDescByNum[n] = r.args
		case "YUUKA_ROUTE_CONST":
			if _, ok := routeEnums[r.args[0]]; !ok {
				t.Errorf("ops.def:%d route constant %s not declared in header enum", r.line, r.args[0])
			}
		}
	}
	// Second pass for route ops needing complete opDesc map.
	for _, r := range rows {
		if r.macro != "YUUKA_ROUTE_OP" {
			continue
		}
		codeNum, _ := strconv.Atoi(r.args[0])
		routeNum, _ := strconv.Atoi(r.args[1])
		cCode, cRoute := r.args[2], r.args[3]
		if opDescByNum[codeNum] == nil || opDescByNum[codeNum][1] != cCode {
			t.Errorf("ops.def:%d YUUKA_ROUTE_OP C_CODE_ENUM %s does not match code %d", r.line, cCode, codeNum)
		}
		if hval, ok := routeEnums[cRoute]; !ok || hval != routeNum {
			t.Errorf("ops.def:%d YUUKA_ROUTE_OP C_ROUTE_ENUM %s value %d != %d", r.line, cRoute, hval, routeNum)
		}
	}
	if len(opDescByNum) != len(activeNums) {
		t.Fatalf("ops.def active rows = %d, header active opcodes = %d", len(opDescByNum), len(activeNums))
	}

	// 2. Generated opinfo_gen.go constants and tables match ops.def and bind C constants.
	fset := token.NewFileSet()
	genPath := filepath.Join(root, "backend", "hip", "opinfo_gen.go")
	genAST, err := parser.ParseFile(fset, genPath, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	renderExpr := func(e ast.Expr) string {
		var sb strings.Builder
		if err := format.Node(&sb, fset, e); err != nil {
			t.Fatalf("format expr: %v", err)
		}
		return stripSpaces(sb.String())
	}
	constVals := map[string]string{}
	compositeVals := map[string]map[string]string{}
	for _, decl := range genAST.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok {
			continue
		}
		for _, spec := range gd.Specs {
			vs, ok := spec.(*ast.ValueSpec)
			if !ok {
				continue
			}
			for i, name := range vs.Names {
				if i >= len(vs.Values) {
					continue
				}
				val := vs.Values[i]
				if cl, ok := val.(*ast.CompositeLit); ok {
					entries := map[string]string{}
					for _, elt := range cl.Elts {
						kv, ok := elt.(*ast.KeyValueExpr)
						if !ok {
							continue
						}
						entries[renderExpr(kv.Key)] = renderExpr(kv.Value)
					}
					compositeVals[name.Name] = entries
				} else {
					constVals[name.Name] = renderExpr(val)
				}
			}
		}
	}
	for num, args := range opDescByNum {
		goName, cEnum := args[2], args[1]
		want := fmt.Sprintf("uint32(C.%s)", cEnum)
		if got := constVals[goName]; got != want {
			t.Errorf("opinfo_gen.go %s = %q, want C-bound %q", goName, got, want)
		}
		if entries := compositeVals["opBaseNameTable"]; entries[strconv.Itoa(num)] != args[3] {
			t.Errorf("opBaseNameTable[%d] = %q, want %q", num, entries[strconv.Itoa(num)], args[3])
		}
	}
	for _, r := range rows {
		if r.macro == "YUUKA_ROUTE_CONST" {
			want := fmt.Sprintf("uint32(C.%s)", r.args[0])
			if got := constVals[r.args[1]]; got != want {
				t.Errorf("opinfo_gen.go route %s = %q, want C-bound %q", r.args[1], got, want)
			}
		}
	}
	if got := constVals["opFlagTail"]; got != "uint32(C.YUUKA_OP_FLAG_TAIL)" {
		t.Errorf("opFlagTail = %q, want C.YUUKA_OP_FLAG_TAIL", got)
	}
	if got := constVals["MaxOpCode"]; got != "OpGemmSwigluQ8Tiled" {
		t.Errorf("MaxOpCode = %q, want OpGemmSwigluQ8Tiled", got)
	}

	// Name and role override maps must match ops.def exactly.
	wantRouteNames := map[string]string{}
	wantRouteRoles := map[string]string{}
	for _, r := range rows {
		if r.macro != "YUUKA_ROUTE_OP" {
			continue
		}
		key := fmt.Sprintf("uint64(C.%s)<<32|uint64(C.%s)", r.args[2], r.args[3])
		if r.args[4] != `""` {
			wantRouteNames[key] = r.args[4]
		}
		roles := []string{opsRoleTokens[r.args[5]], opsRoleTokens[r.args[6]], opsRoleTokens[r.args[7]]}
		wantRouteRoles[key] = "[3]OpRole{" + strings.Join(roles, ",") + "}"
	}
	gotRouteNames := map[string]string{}
	for k, v := range compositeVals["opRouteNameOverrides"] {
		gotRouteNames[k] = v
	}
	if len(gotRouteNames) != len(wantRouteNames) {
		t.Fatalf("opRouteNameOverrides has %d entries, want %d", len(gotRouteNames), len(wantRouteNames))
	}
	for k, v := range wantRouteNames {
		if gotRouteNames[k] != v {
			t.Errorf("opRouteNameOverrides[%s] = %q, want %q", k, gotRouteNames[k], v)
		}
	}
	gotRouteRoles := map[string]string{}
	for k, v := range compositeVals["opRouteRolesOverrides"] {
		gotRouteRoles[stripSpaces(k)] = stripSpaces(v)
	}
	for k, v := range wantRouteRoles {
		if gotRouteRoles[k] != v {
			t.Errorf("opRouteRolesOverrides[%s] = %q, want %q", k, gotRouteRoles[k], v)
		}
	}

	// Base roles table also matches ops.def role tokens (not just map overrides).
	for _, r := range rows {
		if r.macro != "YUUKA_OP_DESC" {
			continue
		}
		roles := []string{opsRoleTokens[r.args[7]], opsRoleTokens[r.args[8]], opsRoleTokens[r.args[9]]}
		wantVal := stripSpaces("[3]OpRole{" + strings.Join(roles, ",") + "}")
		if got := stripSpaces(compositeVals["opBaseRolesTable"][r.args[0]]); got != wantVal {
			t.Errorf("opBaseRolesTable[%s] = %q, want %q", r.args[0], got, wantVal)
		}
	}

	// 3. bridge.cpp kOpDesc uses ops.def and pins compile-time layout/index checks.
	bridgeSrc, err := os.ReadFile(filepath.Join(root, "backend", "hip", "bridge", "bridge.cpp"))
	if err != nil {
		t.Fatal(err)
	}
	bs := string(bridgeSrc)
	for _, needle := range []string{
		`#include "ops.def"`,
		"static_assert(sizeof(yuuka_op) == 352",
		"offsetof(yuuka_op, route) == 8",
		"static_assert(sizeof(yuuka_device_info) == 416",
		"op_desc_index_and_pointer_checks",
	} {
		if !strings.Contains(bs, needle) {
			t.Errorf("bridge.cpp missing required descriptor/layout check %q", needle)
		}
	}
	if strings.Contains(bs, "{validate_gemv_route,") {
		t.Error("bridge.cpp still has hand-written positional kOpDesc rows")
	}

	// 4. RequiredABI must bind C.YUUKA_HIP_ABI_VERSION rather than a literal.
	devAST, err := parser.ParseFile(token.NewFileSet(), filepath.Join(root, "backend", "hip", "hip_device.go"), nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	requiredFound := false
	ast.Inspect(devAST, func(n ast.Node) bool {
		vs, ok := n.(*ast.ValueSpec)
		if !ok {
			return true
		}
		for i, name := range vs.Names {
			if name.Name == "RequiredABI" && i < len(vs.Values) {
				requiredFound = true
				if !strings.Contains(renderExpr(vs.Values[i]), "C.YUUKA_HIP_ABI_VERSION") {
					t.Errorf("RequiredABI value %s does not bind C.YUUKA_HIP_ABI_VERSION", renderExpr(vs.Values[i]))
				}
			}
		}
		return true
	})
	if !requiredFound {
		t.Error("RequiredABI declaration not found in hip_device.go")
	}
	if abiVersion < 52 {
		t.Errorf("YUUKA_HIP_ABI_VERSION = %d, want >= 52 for Phase 1 ABI", abiVersion)
	}

	// 5. Generator freshness check via --check when python3 is available.
	if py, lookErr := exec.LookPath("python3"); lookErr == nil {
		cmd := exec.Command(py, filepath.Join(root, "scripts", "gen_opinfo.py"), "--check")
		if out, runErr := cmd.CombinedOutput(); runErr != nil {
			t.Errorf("gen_opinfo.py --check failed (run python3 scripts/gen_opinfo.py): %v\n%s", runErr, out)
		}
	}
}
