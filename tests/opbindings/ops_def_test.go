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

var opsFieldTypes = map[string]string{
	"u64":   "OpFieldTypeU64",
	"u32":   "OpFieldTypeU32",
	"f32":   "OpFieldTypeF32",
	"dtype": "OpFieldTypeDType",
	"bool":  "OpFieldTypeBool",
}

type opsFieldSchema struct {
	n []string
	u []string
	f []string
}

func parseOpsFieldSpec(t *testing.T, line int, slot, raw string, cap int) []string {
	t.Helper()
	spec := unquoteField(t, raw)
	if spec == "" {
		return nil
	}
	fields := strings.Split(spec, ";")
	if len(fields) > cap {
		t.Fatalf("ops.def:%d %s schema has %d fields, max %d", line, slot, len(fields), cap)
	}
	names := make([]string, 0, len(fields))
	for _, field := range fields {
		parts := strings.Split(field, ":")
		if len(parts) != 2 || parts[0] == "" || opsFieldTypes[parts[1]] == "" {
			t.Fatalf("ops.def:%d bad %s field descriptor %q", line, slot, field)
		}
		names = append(names, parts[0])
	}
	return names
}

var opsFlagNameRE = regexp.MustCompile(`^[A-Z][A-Z0-9_]*$`)

// parseOpsFlagSpec parses one quoted "|"-separated flag declaration. It checks
// the syntax and duplicates only; the name set is checked against
// yuuka_types.h by the test that has the repository root.
func parseOpsFlagSpec(t *testing.T, line int, raw string) []string {
	t.Helper()
	spec := unquoteField(t, raw)
	if spec == "" {
		return nil
	}
	names := strings.Split(spec, "|")
	seen := map[string]bool{}
	for _, name := range names {
		if !opsFlagNameRE.MatchString(name) {
			t.Fatalf("ops.def:%d bad flag name %q", line, name)
		}
		if seen[name] {
			t.Fatalf("ops.def:%d repeats flag %q", line, name)
		}
		seen[name] = true
	}
	return names
}

// parseHeaderFlagValues returns the YUUKA_OP_FLAG_* constants yuuka_types.h
// defines with their bit values. Several constants can alias the same bits
// (the prefill split field has a mask, two single-bit values, and their
// combination), so declarations are compared as bit masks.
func parseHeaderFlagValues(t *testing.T, root string) map[string]uint32 {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, "backend", "hip", "bridge", "yuuka_types.h"))
	if err != nil {
		t.Fatal(err)
	}
	values := map[string]uint32{}
	for _, m := range regexp.MustCompile(`#define\s+(YUUKA_OP_FLAG_[A-Z0-9_]+)\s+(0x[0-9a-fA-F]+|\d+)u?`).
		FindAllStringSubmatch(string(data), -1) {
		raw, err := strconv.ParseUint(m[2], 0, 32)
		if err != nil {
			t.Fatalf("flag constant %s has an unparsable value %q: %v", m[1], m[2], err)
		}
		values[m[1]] = uint32(raw)
	}
	if len(values) == 0 {
		t.Fatal("yuuka_types.h defines no YUUKA_OP_FLAG_* constants")
	}
	return values
}

var opsAttrNameRE = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)

// parseOpsAttrSpec parses one quoted attribute declaration: ";"-separated
// "name:ATTRS" entries whose attributes are "|"-separated min, max, sentinel,
// and required tokens. It checks the syntax only; the field names are checked
// against the field schema of the row by the test that has the repository root.
func parseOpsAttrSpec(t *testing.T, line int, raw string) []string {
	t.Helper()
	spec := unquoteField(t, raw)
	if spec == "" {
		t.Fatalf("ops.def:%d declares no attributes", line)
	}
	var names []string
	seen := map[string]bool{}
	for _, entry := range strings.Split(spec, ";") {
		name, attrs, ok := strings.Cut(entry, ":")
		if !ok || !opsAttrNameRE.MatchString(name) || attrs == "" {
			t.Fatalf("ops.def:%d bad attribute entry %q", line, entry)
		}
		if seen[name] {
			t.Fatalf("ops.def:%d repeats attributes for field %q", line, name)
		}
		seen[name] = true
		keys := map[string]bool{}
		for _, attr := range strings.Split(attrs, "|") {
			key := attr
			if k, value, ok := strings.Cut(attr, "="); ok {
				key = k
				if value == "" {
					t.Fatalf("ops.def:%d field %q attribute %q has no value", line, name, attr)
				}
			}
			switch key {
			case "min", "max", "sentinel", "required":
			default:
				t.Fatalf("ops.def:%d field %q has unknown attribute %q", line, name, attr)
			}
			if keys[key] {
				t.Fatalf("ops.def:%d field %q repeats attribute %q", line, name, key)
			}
			keys[key] = true
		}
		if keys["required"] && !keys["sentinel"] {
			t.Fatalf("ops.def:%d field %q is required but declares no sentinel", line, name)
		}
		names = append(names, name)
	}
	return names
}

var opsSlotTokens = map[string]bool{"ro": true, "rw": true, "-": true}

// parseOpsSlotSpec parses one quoted ";".-separated slot declaration: one
// token per slot in slot order, with no trailing unused slot.
func parseOpsSlotSpec(t *testing.T, line int, raw string) []string {
	t.Helper()
	spec := unquoteField(t, raw)
	if spec == "" {
		return nil
	}
	tokens := strings.Split(spec, ";")
	for _, token := range tokens {
		if !opsSlotTokens[token] {
			t.Fatalf("ops.def:%d bad slot token %q", line, token)
		}
	}
	if len(tokens) > 16 {
		t.Fatalf("ops.def:%d declares %d slots, max 16", line, len(tokens))
	}
	if tokens[len(tokens)-1] == "-" {
		t.Fatalf("ops.def:%d ends with an unused slot; drop trailing \"-\" tokens", line)
	}
	return tokens
}

func opsFieldSchemaFromArgs(t *testing.T, line int, args []string) opsFieldSchema {
	t.Helper()
	return opsFieldSchema{
		n: parseOpsFieldSpec(t, line, "n", args[0], 6),
		u: parseOpsFieldSpec(t, line, "u", args[1], 4),
		f: parseOpsFieldSpec(t, line, "f", args[2], 4),
	}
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
		case "YUUKA_OP_FIELDS":
			if len(parts) != 4 {
				t.Fatalf("ops.def:%d YUUKA_OP_FIELDS expects 4 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad field schema opcode: %v", i+1, err)
			}
			opsFieldSchemaFromArgs(t, i+1, parts[1:])
		case "YUUKA_ROUTE_FIELDS":
			if len(parts) != 7 {
				t.Fatalf("ops.def:%d YUUKA_ROUTE_FIELDS expects 7 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad route field schema opcode: %v", i+1, err)
			}
			if _, err := strconv.Atoi(parts[1]); err != nil {
				t.Fatalf("ops.def:%d bad route field schema route: %v", i+1, err)
			}
			opsFieldSchemaFromArgs(t, i+1, parts[4:])
		case "YUUKA_OP_FLAGS":
			if len(parts) != 2 {
				t.Fatalf("ops.def:%d YUUKA_OP_FLAGS expects 2 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad flag declaration opcode: %v", i+1, err)
			}
			parseOpsFlagSpec(t, i+1, parts[1])
		case "YUUKA_ROUTE_FLAGS":
			if len(parts) != 5 {
				t.Fatalf("ops.def:%d YUUKA_ROUTE_FLAGS expects 5 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad route flag declaration opcode: %v", i+1, err)
			}
			if _, err := strconv.Atoi(parts[1]); err != nil {
				t.Fatalf("ops.def:%d bad route flag declaration route: %v", i+1, err)
			}
			parseOpsFlagSpec(t, i+1, parts[4])
		case "YUUKA_OP_FIELD_ATTRS":
			if len(parts) != 2 {
				t.Fatalf("ops.def:%d YUUKA_OP_FIELD_ATTRS expects 2 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad attribute opcode: %v", i+1, err)
			}
			parseOpsAttrSpec(t, i+1, parts[1])
		case "YUUKA_ROUTE_FIELD_ATTRS":
			if len(parts) != 5 {
				t.Fatalf("ops.def:%d YUUKA_ROUTE_FIELD_ATTRS expects 5 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad attribute opcode: %v", i+1, err)
			}
			if _, err := strconv.Atoi(parts[1]); err != nil {
				t.Fatalf("ops.def:%d bad attribute route: %v", i+1, err)
			}
			parseOpsAttrSpec(t, i+1, parts[4])
		case "YUUKA_OP_SLOTS":
			if len(parts) != 2 {
				t.Fatalf("ops.def:%d YUUKA_OP_SLOTS expects 2 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad slot declaration opcode: %v", i+1, err)
			}
			parseOpsSlotSpec(t, i+1, parts[1])
		case "YUUKA_ROUTE_SLOTS":
			if len(parts) != 5 {
				t.Fatalf("ops.def:%d YUUKA_ROUTE_SLOTS expects 5 args, got %d", i+1, len(parts))
			}
			if _, err := strconv.Atoi(parts[0]); err != nil {
				t.Fatalf("ops.def:%d bad route slot declaration opcode: %v", i+1, err)
			}
			if _, err := strconv.Atoi(parts[1]); err != nil {
				t.Fatalf("ops.def:%d bad route slot declaration route: %v", i+1, err)
			}
			parseOpsSlotSpec(t, i+1, parts[4])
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

func pascalFieldName(name string) string {
	var b strings.Builder
	for _, part := range strings.Split(name, "_") {
		if part == "" {
			continue
		}
		b.WriteString(strings.ToUpper(part[:1]))
		b.WriteString(part[1:])
	}
	return b.String()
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

	// Field schemas cover every active opcode exactly once, no holes, and every
	// route override matches an existing route row and enum binding.
	baseSchemas := map[int]opsFieldSchema{}
	routeSchemas := map[string]opsFieldSchema{}
	routeOps := map[string]bool{}
	for _, r := range rows {
		if r.macro == "YUUKA_ROUTE_OP" {
			routeOps[r.args[0]+"/"+r.args[1]] = true
		}
	}
	for _, r := range rows {
		switch r.macro {
		case "YUUKA_OP_FIELDS":
			n, _ := strconv.Atoi(r.args[0])
			if opDescByNum[n] == nil {
				t.Errorf("ops.def:%d field schema for inactive opcode %d", r.line, n)
			}
			if _, dup := baseSchemas[n]; dup {
				t.Errorf("ops.def:%d duplicate field schema for opcode %d", r.line, n)
			}
			baseSchemas[n] = opsFieldSchemaFromArgs(t, r.line, r.args[1:])
		case "YUUKA_ROUTE_FIELDS":
			key := r.args[0] + "/" + r.args[1]
			if !routeOps[key] {
				t.Errorf("ops.def:%d route field schema %s has no YUUKA_ROUTE_OP row", r.line, key)
			}
			routeRow := opDescByNum[func() int { n, _ := strconv.Atoi(r.args[0]); return n }()]
			if routeRow == nil || routeRow[1] != r.args[2] {
				t.Errorf("ops.def:%d route field schema code enum %s mismatch", r.line, r.args[2])
			}
			routeNum, _ := strconv.Atoi(r.args[1])
			if hval, ok := routeEnums[r.args[3]]; !ok || hval != routeNum {
				t.Errorf("ops.def:%d route field schema route enum %s value %d != route %d",
					r.line, r.args[3], hval, routeNum)
			}
			if _, dup := routeSchemas[key]; dup {
				t.Errorf("ops.def:%d duplicate route field schema for %s", r.line, key)
			}
			routeSchemas[key] = opsFieldSchemaFromArgs(t, r.line, r.args[4:])
		}
	}
	if len(baseSchemas) != len(opDescByNum) {
		t.Fatalf("ops.def base field schemas = %d, active opcodes = %d", len(baseSchemas), len(opDescByNum))
	}

	// Every attribute row names fields the schema of its own row declares.
	declaredNames := func(schema opsFieldSchema) map[string]bool {
		out := map[string]bool{}
		for _, name := range append(append(append([]string{}, schema.n...), schema.u...), schema.f...) {
			out[name] = true
		}
		return out
	}
	for _, r := range rows {
		var schema opsFieldSchema
		var present bool
		var names []string
		switch r.macro {
		case "YUUKA_OP_FIELD_ATTRS":
			n, _ := strconv.Atoi(r.args[0])
			schema, present = baseSchemas[n]
			names = parseOpsAttrSpec(t, r.line, r.args[1])
		case "YUUKA_ROUTE_FIELD_ATTRS":
			schema, present = routeSchemas[r.args[0]+"/"+r.args[1]]
			names = parseOpsAttrSpec(t, r.line, r.args[4])
		default:
			continue
		}
		if !present {
			t.Errorf("ops.def:%d attribute row has no field schema", r.line)
			continue
		}
		declared := declaredNames(schema)
		for _, name := range names {
			if !declared[name] {
				t.Errorf("ops.def:%d attribute row names field %q, which its schema does not declare", r.line, name)
			}
		}
	}

	// Flag declarations cover every active opcode and every route row exactly
	// once, name only constants yuuka_types.h defines, and leave no constant
	// undeclared.
	baseFlags := map[int][]string{}
	routeFlags := map[string][]string{}
	for _, r := range rows {
		switch r.macro {
		case "YUUKA_OP_FLAGS":
			n, _ := strconv.Atoi(r.args[0])
			if opDescByNum[n] == nil {
				t.Errorf("ops.def:%d flag declaration for inactive opcode %d", r.line, n)
			}
			if _, dup := baseFlags[n]; dup {
				t.Errorf("ops.def:%d duplicate flag declaration for opcode %d", r.line, n)
			}
			baseFlags[n] = parseOpsFlagSpec(t, r.line, r.args[1])
		case "YUUKA_ROUTE_FLAGS":
			key := r.args[0] + "/" + r.args[1]
			if !routeOps[key] {
				t.Errorf("ops.def:%d route flag declaration %s has no YUUKA_ROUTE_OP row", r.line, key)
			}
			routeRow := opDescByNum[func() int { n, _ := strconv.Atoi(r.args[0]); return n }()]
			if routeRow == nil || routeRow[1] != r.args[2] {
				t.Errorf("ops.def:%d route flag declaration code enum %s mismatch", r.line, r.args[2])
			}
			routeNum, _ := strconv.Atoi(r.args[1])
			if hval, ok := routeEnums[r.args[3]]; !ok || hval != routeNum {
				t.Errorf("ops.def:%d route flag declaration route enum %s value %d != route %d",
					r.line, r.args[3], hval, routeNum)
			}
			if _, dup := routeFlags[key]; dup {
				t.Errorf("ops.def:%d duplicate route flag declaration for %s", r.line, key)
			}
			routeFlags[key] = parseOpsFlagSpec(t, r.line, r.args[4])
		}
	}
	if len(baseFlags) != len(opDescByNum) {
		t.Fatalf("ops.def base flag declarations = %d, active opcodes = %d", len(baseFlags), len(opDescByNum))
	}
	for key := range routeOps {
		if _, ok := routeFlags[key]; !ok {
			t.Errorf("route %s has no YUUKA_ROUTE_FLAGS row; a route must declare its own flags", key)
		}
	}
	baseSlots := map[int][]string{}
	routeSlots := map[string][]string{}
	for _, r := range rows {
		switch r.macro {
		case "YUUKA_OP_SLOTS":
			n, _ := strconv.Atoi(r.args[0])
			if opDescByNum[n] == nil {
				t.Errorf("ops.def:%d slot declaration for inactive opcode %d", r.line, n)
			}
			if _, dup := baseSlots[n]; dup {
				t.Errorf("ops.def:%d duplicate slot declaration for opcode %d", r.line, n)
			}
			baseSlots[n] = parseOpsSlotSpec(t, r.line, r.args[1])
		case "YUUKA_ROUTE_SLOTS":
			key := r.args[0] + "/" + r.args[1]
			if !routeOps[key] {
				t.Errorf("ops.def:%d route slot declaration %s has no YUUKA_ROUTE_OP row", r.line, key)
			}
			routeRow := opDescByNum[func() int { n, _ := strconv.Atoi(r.args[0]); return n }()]
			if routeRow == nil || routeRow[1] != r.args[2] {
				t.Errorf("ops.def:%d route slot declaration code enum %s mismatch", r.line, r.args[2])
			}
			routeNum, _ := strconv.Atoi(r.args[1])
			if hval, ok := routeEnums[r.args[3]]; !ok || hval != routeNum {
				t.Errorf("ops.def:%d route slot declaration route enum %s value %d != route %d",
					r.line, r.args[3], hval, routeNum)
			}
			if _, dup := routeSlots[key]; dup {
				t.Errorf("ops.def:%d duplicate route slot declaration for %s", r.line, key)
			}
			routeSlots[key] = parseOpsSlotSpec(t, r.line, r.args[4])
		}
	}
	if len(baseSlots) != len(opDescByNum) {
		t.Fatalf("ops.def base slot declarations = %d, active opcodes = %d", len(baseSlots), len(opDescByNum))
	}
	for key := range routeOps {
		if _, ok := routeSlots[key]; !ok {
			t.Errorf("route %s has no YUUKA_ROUTE_SLOTS row; a route must declare its own slots", key)
		}
	}

	knownFlags := parseHeaderFlagValues(t, root)
	maskOf := func(t *testing.T, line int, names []string) uint32 {
		t.Helper()
		var mask uint32
		for _, name := range names {
			value, ok := knownFlags["YUUKA_OP_FLAG_"+name]
			if !ok {
				t.Errorf("ops.def:%d declares flag %s, which yuuka_types.h does not define", line, name)
				continue
			}
			mask |= value
		}
		return mask
	}
	var declaredMasks []uint32
	for _, r := range rows {
		switch r.macro {
		case "YUUKA_OP_FLAGS":
			declaredMasks = append(declaredMasks, maskOf(t, r.line, baseFlags[func() int { n, _ := strconv.Atoi(r.args[0]); return n }()]))
		case "YUUKA_ROUTE_FLAGS":
			declaredMasks = append(declaredMasks, maskOf(t, r.line, routeFlags[r.args[0]+"/"+r.args[1]]))
		}
	}
	for name, value := range knownFlags {
		covered := false
		for _, mask := range declaredMasks {
			if value&^mask == 0 {
				covered = true
				break
			}
		}
		if !covered {
			t.Errorf("flag constant %s (%#x) is declared by no ops.def row", name, value)
		}
	}

	// The reverse direction: every route row declares its own fields, so a route
	// can never silently inherit the base schema and hide a drift between what
	// its dispatcher reads and what the schema says it carries.
	for key := range routeOps {
		if _, ok := routeSchemas[key]; !ok {
			t.Errorf("route %s has no YUUKA_ROUTE_FIELDS row; a route must declare its own fields", key)
		}
	}

	// 2. Generated opinfo package constants and tables match ops.def, and the
	// generated cgo bindings pin them to the C enum constants.
	fset := token.NewFileSet()
	genPath := filepath.Join(root, "backend", "hip", "opinfo", "opinfo_gen.go")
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
		goName := args[2]
		want := strconv.Itoa(num)
		if got := constVals[goName]; got != want {
			t.Errorf("opinfo_gen.go %s = %q, want %q", goName, got, want)
		}
		if entries := compositeVals["opBaseNameTable"]; entries[strconv.Itoa(num)] != args[3] {
			t.Errorf("opBaseNameTable[%d] = %q, want %q", num, entries[strconv.Itoa(num)], args[3])
		}
		schema := baseSchemas[num]
		for slot, fields := range map[string][]string{"N": schema.n, "U": schema.u, "F": schema.f} {
			for idx, name := range fields {
				constName := goName + pascalFieldName(name)
				if got := constVals[constName]; got != strconv.Itoa(idx) {
					t.Errorf("opinfo_gen.go %s = %q, want field %s[%d]", constName, got, slot, idx)
				}
			}
		}
	}
	for _, name := range []string{
		"opBaseParamSchemas", "opRouteParamSchemas", "opBaseFlagMasks", "opRouteFlagMasks",
		"opBaseSlotRO", "opBaseSlotRW", "opRouteSlotRO", "opRouteSlotRW",
	} {
		found := false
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
				for _, id := range vs.Names {
					if id.Name == name {
						found = true
					}
				}
			}
		}
		if !found {
			t.Errorf("opinfo_gen.go lacks generated schema table %s", name)
		}
	}
	for _, r := range rows {
		if r.macro == "YUUKA_ROUTE_CONST" {
			want := strconv.Itoa(routeEnums[r.args[0]])
			if got := constVals[r.args[1]]; got != want {
				t.Errorf("opinfo_gen.go route %s = %q, want %q", r.args[1], got, want)
			}
		}
	}
	if got := constVals["OpFlagTail"]; got != fmt.Sprintf("0x%x", knownFlags["YUUKA_OP_FLAG_TAIL"]) {
		t.Errorf("opFlagTail = %q, want the YUUKA_OP_FLAG_TAIL value", got)
	}
	if got := constVals["MaxOpCode"]; got != "OpGemmSwigluQ8Tiled" {
		t.Errorf("MaxOpCode = %q, want OpGemmSwigluQ8Tiled", got)
	}

	// The generated cgo file binds every C opcode and route enum and carries a
	// compile-time parity assertion against the numeric opinfo constants.
	cgoPath := filepath.Join(root, "backend", "hip", "opinfo_cgo_gen.go")
	cgoAST, err := parser.ParseFile(fset, cgoPath, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	cgoConsts := map[string]string{}
	cgoAsserts := map[string]bool{}
	for _, decl := range cgoAST.Decls {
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
				if name.Name == "_" {
					cgoAsserts[renderExpr(vs.Values[i])] = true
				} else {
					cgoConsts[name.Name] = renderExpr(vs.Values[i])
				}
			}
		}
	}
	goOpByC := map[string]string{}
	goRouteByC := map[string]string{}
	for _, r := range rows {
		switch r.macro {
		case "YUUKA_OP_DESC":
			goOpByC[r.args[1]] = r.args[2]
		case "YUUKA_ROUTE_CONST":
			goRouteByC[r.args[0]] = r.args[1]
		}
	}
	for num, args := range opDescByNum {
		_ = num
		cEnum, goName := args[1], args[2]
		want := fmt.Sprintf("uint32(C.%s)", cEnum)
		if got := cgoConsts["c"+cEnum]; got != want {
			t.Errorf("opinfo_cgo_gen.go c%s = %q, want %q", cEnum, got, want)
		}
		wantAssert := fmt.Sprintf("[1]struct{}{}[c%s-opinfo.%s]", cEnum, goName)
		if !cgoAsserts[wantAssert] {
			t.Errorf("opinfo_cgo_gen.go lacks compile-time parity assertion %q", wantAssert)
		}
	}
	wantFlagAssert := "[1]struct{}{}[cYUUKA_OP_FLAG_TAIL-opinfo.OpFlagTail]"
	if !cgoAsserts[wantFlagAssert] {
		t.Errorf("opinfo_cgo_gen.go lacks compile-time parity assertion %q", wantFlagAssert)
	}
	if got := cgoConsts["cYUUKA_OP_FLAG_TAIL"]; got != "uint32(C.YUUKA_OP_FLAG_TAIL)" {
		t.Errorf("opinfo_cgo_gen.go cYUUKA_OP_FLAG_TAIL = %q, want C-bound", got)
	}
	for _, r := range rows {
		if r.macro != "YUUKA_ROUTE_CONST" {
			continue
		}
		cEnum, goName := r.args[0], r.args[1]
		want := fmt.Sprintf("uint32(C.%s)", cEnum)
		if got := cgoConsts["c"+cEnum]; got != want {
			t.Errorf("opinfo_cgo_gen.go c%s = %q, want %q", cEnum, got, want)
		}
		wantAssert := fmt.Sprintf("[1]struct{}{}[c%s-opinfo.%s]", cEnum, goName)
		if !cgoAsserts[wantAssert] {
			t.Errorf("opinfo_cgo_gen.go lacks compile-time parity assertion %q", wantAssert)
		}
	}

	// Name and role override maps must match ops.def exactly.
	wantRouteNames := map[string]string{}
	wantRouteRoles := map[string]string{}
	for _, r := range rows {
		if r.macro != "YUUKA_ROUTE_OP" {
			continue
		}
		key := fmt.Sprintf("uint64(%s)<<32|uint64(%s)", goOpByC[r.args[2]], goRouteByC[r.args[3]])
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

	// 3. bridge_schema_asserts.cpp kOpDesc uses ops.def and pins compile-time
	// layout/index checks.
	bridgeSrc, err := os.ReadFile(filepath.Join(root, "backend", "hip", "bridge", "bridge_schema_asserts.cpp"))
	if err != nil {
		t.Fatal(err)
	}
	bs := string(bridgeSrc)
	for _, needle := range []string{
		`#include "ops.def"`,
		`#include "op_schema_gen.h"`,
		"op_field_schema_checks",
		"static_assert(sizeof(yuuka_op) == 352",
		"offsetof(yuuka_op, route) == 8",
		"static_assert(sizeof(yuuka_device_info) == 416",
		"op_desc_index_and_pointer_checks",
	} {
		if !strings.Contains(bs, needle) {
			t.Errorf("bridge_schema_asserts.cpp missing required descriptor/layout check %q", needle)
		}
	}
	if strings.Contains(bs, "{validate_gemv_route,") {
		t.Error("bridge_schema_asserts.cpp still has hand-written positional kOpDesc rows")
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
