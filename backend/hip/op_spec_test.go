//go:build hip && linux

package hip

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
)

// pascalField mirrors the generator's field naming so a test can compare a
// generated spec against the schema row it was generated from.
func pascalField(name string) string {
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

func goTypeForField(t *testing.T, field opinfo.OpField) string {
	t.Helper()
	switch field.Type {
	case opinfo.OpFieldTypeU64:
		return "uint64"
	case opinfo.OpFieldTypeU32:
		return "uint32"
	case opinfo.OpFieldTypeF32:
		return "float32"
	case opinfo.OpFieldTypeDType:
		return "tensor.DType"
	case opinfo.OpFieldTypeBool:
		return "bool"
	default:
		t.Fatalf("unknown schema field type %d", field.Type)
		return ""
	}
}

// specUnits returns every generated spec keyed by its (code, route) pair: the
// base rows from opSpecRegistry and the route rows from opRouteSpecRegistry.
func specUnits(t *testing.T) map[[2]uint32]OpSpec {
	t.Helper()
	units := map[[2]uint32]OpSpec{}
	for code, spec := range opSpecRegistry {
		units[[2]uint32{code, 0}] = spec
	}
	for key, spec := range opRouteSpecRegistry {
		units[[2]uint32{uint32(key >> 32), uint32(key)}] = spec
	}
	if len(units) == 0 {
		t.Fatal("no generated op specs")
	}
	return units
}

// TestGeneratedSpecsMatchSchemaRows keeps the generated specs and the schema
// they come from in step: every base and route row has a spec, every spec field
// is a declared schema field with the declared type, and the slot array has the
// declared slot count.
func TestGeneratedSpecsMatchSchemaRows(t *testing.T) {
	slotType := reflect.TypeOf(BufferSlot{})
	for pair, spec := range specUnits(t) {
		code, route := pair[0], pair[1]
		schema, ok := opinfo.OpParamSchemaFor(code, route)
		if !ok {
			t.Errorf("code %d route %d has a generated spec but no schema row", code, route)
			continue
		}
		rec := spec.opRecord()
		if rec.code != code || rec.route != route {
			t.Errorf("code %d route %d spec encodes code %d route %d", code, route, rec.code, rec.route)
		}
		want := map[string]string{}
		for _, field := range schema.N[:schema.NCount] {
			want[pascalField(field.Name)] = goTypeForField(t, field)
		}
		for _, field := range schema.U[:schema.UCount] {
			want[pascalField(field.Name)] = goTypeForField(t, field)
		}
		for _, field := range schema.F[:schema.FCount] {
			want[pascalField(field.Name)] = goTypeForField(t, field)
		}
		specType := reflect.TypeOf(spec)
		got := map[string]string{}
		for i := 0; i < specType.NumField(); i++ {
			field := specType.Field(i)
			switch field.Name {
			case "Slots":
				if field.Type.Kind() != reflect.Array || field.Type.Elem() != slotType {
					t.Errorf("code %d route %d Slots field is %s, want an array of BufferSlot",
						code, route, field.Type)
					continue
				}
				if field.Type.Len() != opinfo.OpSlotCount(code, route) {
					t.Errorf("code %d route %d Slots has %d entries, schema declares %d",
						code, route, field.Type.Len(), opinfo.OpSlotCount(code, route))
				}
			case "Flags":
				if field.Type.Kind() != reflect.Uint32 {
					t.Errorf("code %d route %d Flags field is %s, want uint32", code, route, field.Type)
				}
			default:
				got[field.Name] = field.Type.String()
			}
		}
		for name, typ := range want {
			if got[name] != typ {
				t.Errorf("code %d route %d spec field %s is %q, schema declares %q",
					code, route, name, got[name], typ)
			}
		}
		for name := range got {
			if _, ok := want[name]; !ok {
				t.Errorf("code %d route %d spec field %s is not a declared schema field",
					code, route, name)
			}
		}
	}
}

// TestGeneratedSpecEncodersFollowSchemaOrder checks the name-to-position
// mapping of every generated encoder: each schema field must land in its own
// n[], u[], or f[] slot, whatever order the struct declares its fields in.
func TestGeneratedSpecEncodersFollowSchemaOrder(t *testing.T) {
	for pair, spec := range specUnits(t) {
		code, route := pair[0], pair[1]
		schema, ok := opinfo.OpParamSchemaFor(code, route)
		if !ok {
			continue
		}
		specType := reflect.TypeOf(spec)
		value := reflect.New(specType).Elem()
		value.Set(reflect.ValueOf(spec))
		assigned := map[string]uint64{}
		for i := 0; i < specType.NumField(); i++ {
			field := specType.Field(i)
			if field.Name == "Slots" || field.Name == "Flags" {
				continue
			}
			sentinel := uint64(1000 + i)
			switch field.Type.Kind() {
			case reflect.Uint64:
				value.Field(i).SetUint(sentinel)
			case reflect.Uint32:
				value.Field(i).SetUint(sentinel)
			case reflect.Float32:
				value.Field(i).SetFloat(float64(sentinel))
			case reflect.Bool:
				value.Field(i).SetBool(true)
				sentinel = 1
			default:
				t.Fatalf("code %d route %d spec field %s has unexpected type %s",
					code, route, field.Name, field.Type)
			}
			assigned[field.Name] = sentinel
		}
		rec := value.Interface().(OpSpec).opRecord()
		check := func(slot string, fields []opinfo.OpField, got []uint64) {
			for index, field := range fields {
				want, ok := assigned[pascalField(field.Name)]
				if !ok {
					t.Errorf("code %d route %d schema field %s has no spec field",
						code, route, field.Name)
					continue
				}
				if got[index] != want {
					t.Errorf("code %d route %d %s[%d] (%s) = %d, want %d",
						code, route, slot, index, field.Name, got[index], want)
				}
			}
		}
		var n [6]uint64
		var u [4]uint64
		var f [4]uint64
		for i := range rec.n {
			n[i] = rec.n[i]
		}
		for i := range rec.u {
			u[i] = uint64(rec.u[i])
		}
		for i := range rec.f {
			f[i] = uint64(rec.f[i])
		}
		check("n", schema.N[:schema.NCount], n[:])
		check("u", schema.U[:schema.UCount], u[:])
		check("f", schema.F[:schema.FCount], f[:])
	}
}

// TestAddOpRejectsUndeclaredFlags pins the schema as the authority for flags on
// the typed path: a spec that sets a bit its row does not declare never reaches
// the native validator.
func TestAddOpRejectsUndeclaredFlags(t *testing.T) {
	p := &Plan{}
	err := p.AddOp(CopySpec{Flags: MoEF16FlagWide})
	if err == nil || !errors.Is(err, ErrInvalidArgument) ||
		!strings.Contains(err.Error(), "undeclared flag bits") {
		t.Fatalf("AddOp with an undeclared flag = %v, want ErrInvalidArgument naming the bits", err)
	}
}

// TestAddOpRejectsUndeclaredSlot pins the same rule for slots. L2NORM declares
// slots 0 and 2 and leaves slot 1 unused, so binding slot 1 must fail before
// the op reaches the native side.
func TestAddOpRejectsUndeclaredSlot(t *testing.T) {
	p := &Plan{}
	err := p.AddOp(L2NormSpec{Slots: [3]BufferSlot{{}, {Buf: &Buffer{}}, {}}})
	if err == nil || !errors.Is(err, ErrInvalidArgument) ||
		!strings.Contains(err.Error(), "binds slot 1") {
		t.Fatalf("AddOp with a buffer in an undeclared slot = %v, want ErrInvalidArgument naming slot 1", err)
	}
}

// TestAddOpEncodesSpecIntoPlan checks that the generic adder writes the schema
// positions, the slot bindings, and the offsets into the plan shadow, and that
// a missing buffer still fails explicitly.
func TestAddOpEncodesSpecIntoPlan(t *testing.T) {
	dev, err := Open(0)
	if err != nil {
		t.Skipf("no HIP device: %v", err)
	}
	defer dev.Close()
	dst, err := dev.Alloc(256)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()
	src, err := dev.Alloc(256)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	p, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	if err := p.AddOp(CopySpec{
		Elements: 16,
		Slots:    [2]BufferSlot{{Buf: dst, Off: 8}, {Buf: src, Off: 4}},
	}); err != nil {
		t.Fatalf("AddOp: %v", err)
	}
	ops := p.Ops()
	if len(ops) != 1 {
		t.Fatalf("plan has %d ops, want 1", len(ops))
	}
	op := ops[0]
	if op.Code != opinfo.OpCopy || op.Route != 0 || op.Flags != 0 {
		t.Errorf("shadow op = code %d route %d flags %#x, want copy/0/0", op.Code, op.Route, op.Flags)
	}
	if op.N[0] != 16 {
		t.Errorf("shadow n[0] = %d, want 16", op.N[0])
	}
	if op.Slots[0] != dst.ID() || op.Slots[1] != src.ID() {
		t.Errorf("shadow slots = %v, want [dst src]", op.Slots[:2])
	}
	if op.Offsets[0] != 8 || op.Offsets[1] != 4 {
		t.Errorf("shadow offsets = %v, want [8 4]", op.Offsets[:2])
	}

	// An unbound required slot must still fail, now through the native
	// validator instead of the Go buffer check.
	if err := p.AddOp(CopySpec{
		Elements: 16,
		Slots:    [2]BufferSlot{{Buf: dst, Off: 8}},
	}); err == nil {
		t.Fatal("AddOp with an unbound source slot succeeded")
	}
	if got := len(p.Ops()); got != 1 {
		t.Fatalf("a rejected op changed the plan: %d ops, want 1", got)
	}
}
