//go:build hip && linux

//go:generate python3 ../../scripts/gen_opinfo.py

package hip

// Op*, Route*, MaxOpCode, opFlagTail, field-index constants, and the base/route
// parameter schema tables are generated from backend/hip/bridge/ops.def into
// opinfo_gen.go bound to C constants. Keep backend/hip/bridge/ops.def as the
// single source when editing names, roles, or field schemas.

// OpRole names what a plan operation holds in one of its buffer slots. The role
// is a property of the ABI opcode and route, so it is recorded once per
// (code, route) in the generated role tables instead of at every Add* call site.
type OpRole string

const (
	// RoleUnused marks a slot the operation does not read or write.
	RoleUnused OpRole = ""
	// RoleWeight is a packed matrix or a per-channel scale the kernel reads.
	RoleWeight OpRole = "weight"
	// RoleActivation is an FP32 input the kernel reads without writing it.
	RoleActivation OpRole = "activation"
	// RoleAccumulator is an FP32 input the kernel reads and writes in place.
	RoleAccumulator OpRole = "accumulator"
	// RoleOutput is the destination the kernel writes.
	RoleOutput OpRole = "output"
	// RoleState is persistent per-request state such as the gated delta-net
	// matrix or the conv1d history.
	RoleState OpRole = "state"
	// RolePool is paged KV pool storage.
	RolePool OpRole = "pool"
	// RoleTable is an index list: a block table or a token id buffer.
	RoleTable OpRole = "table"
	// RoleScratch is a staging buffer whose contents are not an output.
	RoleScratch OpRole = "scratch"
	// RoleControl is routing data such as per-expert ids, counts, or slot lists.
	RoleControl OpRole = "control"
)

// OpInfo is the Go-side shadow of one planned device operation. The plan keeps
// it next to the opaque C plan so diagnostic tooling can name an operation and
// the buffers it touches without a C ABI change. It carries the fields the
// attribution needs, not a copy of the whole yuuka_op. It is the diagnostic
// view Plan.Ops materializes from the compact opRecord the plan stores, so
// Index, Bufs, and Roles are derived per call instead of stored per operation.
type OpInfo struct {
	// Index is the submission index of the operation in the plan.
	Index int
	// Code is the yuuka_op_code of the operation.
	Code uint32
	// Flags is the yuuka_op flags word, including YUUKA_OP_FLAG_TAIL.
	Flags uint32
	// Route is the yuuka_route selector of the operation.
	Route uint32
	// N is the dimension block the ABI passes to the kernel.
	N [6]int64
	// U is the selector block: dtype, GEMM path, capacity, or block size
	// depending on the operation.
	U [4]uint32
	// Bufs identifies buf[0..2] with Buffer.ID so a caller can map a slot back
	// to the tensor it reads. Zero means the slot is unused. The values are
	// diagnostics-only identities and must not be dereferenced.
	Bufs [3]uintptr
	// Slots is the full buf[0..15] block, including the fused slots past the
	// first three. It exists so a differential check can compare every buffer
	// slot an operation carries.
	Slots [16]uintptr
	// Offsets is the byte offset of every buffer slot, matching Slots.
	Offsets [16]uint64
	// Roles names the semantics of buf[0..2].
	Roles [3]OpRole
}

// Name returns the ABI name of the operation, including the variant name of a
// non-default route.
func (o OpInfo) Name() string { return OpRouteName(o.Code, o.Route) }

// Tail reports whether the operation belongs to the output tail, which an
// Execute call can skip.
func (o OpInfo) Tail() bool { return o.Flags&opFlagTail != 0 }

// opShadow is the stored shadow of one planned operation. It keeps only what
// cannot be derived: the opcode, the flags word, the route, the n[] and u[]
// blocks, and the bound prefix of the buffer slots. The diagnostic view
// derives the rest, so a plan stores neither the submission index, nor the
// duplicated first three slot identities, nor the per-(code, route) roles. It
// is the plan-side counterpart of the opRecord an op spec encodes.
type opShadow struct {
	code  uint32
	flags uint32
	route uint32
	n     [6]int64
	u     [4]uint32
	// slotStart and slotLen locate this operation's bound slot prefix in the
	// plan-wide buffer identity and offset arrays. The prefix ends at the
	// highest bound slot, so trailing unbound slots cost nothing.
	slotStart int
	slotLen   int
}

// info materializes the diagnostic view of r as the operation at plan index
// index. bufs and offs are the plan-wide slot arrays r indexes. An unbound slot
// inside the prefix reports the zero identity and zero offset the shadow has
// always reported for it.
func (r *opShadow) info(index int, bufs []uintptr, offsets []uint64) OpInfo {
	info := OpInfo{
		Index: index,
		Code:  r.code,
		Flags: r.flags,
		Route: r.route,
		N:     r.n,
		U:     r.u,
		Roles: opRoles(r.code, r.route),
	}
	end := r.slotStart + r.slotLen
	for i, id := range bufs[r.slotStart:end] {
		if id == 0 {
			continue
		}
		info.Slots[i] = id
		info.Offsets[i] = offsets[r.slotStart+i]
		if i < len(info.Bufs) {
			info.Bufs[i] = id
		}
	}
	return info
}

// OpName returns the short ABI name of an op code without a route. The names
// match the columns of the attribution tables in docs/benchmarks/qwen3.5_4b.md.
func OpName(code uint32) string { return OpRouteName(code, 0) }

// OpRouteName returns the short ABI name of an op code under a route. A
// non-default route keeps the variant name the opcode had before ABI 34 folded
// it into the base opcode when one is recorded in ops.def, so attribution
// tables stay stable; otherwise it uses the base name. Retired holes and
// unknown codes return "unknown".
func OpRouteName(code, route uint32) string {
	if route != 0 {
		if name, ok := opRouteNameOverrides[uint64(code)<<32|uint64(route)]; ok && name != "" {
			return name
		}
	}
	return baseOpName(code)
}

// baseOpName returns the short ABI name of an op code without a route, or
// "unknown" for retired holes and out-of-range codes.
func baseOpName(code uint32) string {
	if code > MaxOpCode {
		return "unknown"
	}
	if name := opBaseNameTable[code]; name != "" {
		return name
	}
	return "unknown"
}

// OpSlotAccess returns the declared buffer-slot access masks for an op code
// under a route: ro has bit i set when slot i is read only, rw when the pair
// writes slot i. A route without its own row inherits the base row, and an
// unknown or retired code touches no slot.
func OpSlotAccess(code, route uint32) (ro, rw uint32) {
	if code > MaxOpCode || opBaseNameTable[code] == "" {
		return 0, 0
	}
	if route != 0 {
		key := uint64(code)<<32 | uint64(route)
		if mask, ok := opRouteSlotRO[key]; ok {
			return mask, opRouteSlotRW[key]
		}
	}
	return opBaseSlotRO[code], opBaseSlotRW[code]
}

// OpSlotCount returns the number of buffer slots ops.def declares for an op
// code under a route, including slots the pair does not touch. A route without
// its own row inherits the base row, and an unknown or retired code declares
// none.
func OpSlotCount(code, route uint32) int {
	if code > MaxOpCode || opBaseNameTable[code] == "" {
		return 0
	}
	if route != 0 {
		if count, ok := opRouteSlotCounts[uint64(code)<<32|uint64(route)]; ok {
			return int(count)
		}
	}
	return int(opBaseSlotCounts[code])
}

// OpFlagMask returns the flag bits ops.def declares for an op code under a
// route. A route without its own row inherits the base row, and an unknown or
// retired code accepts no flags. yuuka_plan_add rejects every bit outside this
// mask, so a builder can assert its flags before it submits.
func OpFlagMask(code, route uint32) uint32 {
	if code > MaxOpCode || opBaseNameTable[code] == "" {
		return 0
	}
	if route != 0 {
		if mask, ok := opRouteFlagMasks[uint64(code)<<32|uint64(route)]; ok {
			return mask
		}
	}
	return opBaseFlagMasks[code]
}

// opRoles returns the buffer roles of an op code under a route. It consults
// per-route overrides generated from ops.def and falls back to base roles.
// Retired holes and out-of-range codes return zero roles.
func opRoles(code, route uint32) [3]OpRole {
	if code > MaxOpCode || opBaseNameTable[code] == "" {
		return [3]OpRole{}
	}
	if route != 0 {
		if roles, ok := opRouteRolesOverrides[uint64(code)<<32|uint64(route)]; ok {
			return roles
		}
	}
	return opBaseRolesTable[code]
}

// OpFieldType names the scalar type of one op parameter slot as declared by
// the per-op schema in ops.def.
type OpFieldType uint8

const (
	// OpFieldTypeU64 is a uint64 n[] slot.
	OpFieldTypeU64 OpFieldType = iota
	// OpFieldTypeU32 is a uint32 u[] selector slot.
	OpFieldTypeU32
	// OpFieldTypeF32 is a float32 f[] slot.
	OpFieldTypeF32
	// OpFieldTypeDType is a yuuka_dtype selector stored in a u[] slot.
	OpFieldTypeDType
	// OpFieldTypeBool is a 0/1 selector stored in a u[] or n[] slot.
	OpFieldTypeBool
)

// OpField describes one named n[], u[], or f[] slot of an op schema.
type OpField struct {
	Name string
	Type OpFieldType
}

// OpParamSchema is the generated parameter schema of one (code, route) pair.
// The count fields are the number of leading slots with descriptors; unused
// slots stay zero.
type OpParamSchema struct {
	N      [6]OpField
	NCount int
	U      [4]OpField
	UCount int
	F      [4]OpField
	FCount int
}

// OpFieldSlot selects the n[], u[], or f[] parameter block.
type OpFieldSlot uint8

const (
	// OpFieldSlotN selects the n[] dimension block.
	OpFieldSlotN OpFieldSlot = iota
	// OpFieldSlotU selects the u[] selector block.
	OpFieldSlotU
	// OpFieldSlotF selects the f[] float block.
	OpFieldSlotF
)

// OpParamSchemaFor returns the parameter schema of code under route. A
// route-specific override wins when one is declared in ops.def; otherwise the
// base schema of the opcode is returned. Retired holes and out-of-range codes
// report false.
func OpParamSchemaFor(code, route uint32) (OpParamSchema, bool) {
	if code == 0 || code > MaxOpCode || opBaseNameTable[code] == "" {
		return OpParamSchema{}, false
	}
	if route != 0 {
		if schema, ok := opRouteParamSchemas[uint64(code)<<32|uint64(route)]; ok {
			return schema, true
		}
	}
	return opBaseParamSchemas[code], true
}

// OpFieldIndex returns the slot index of the named field in the schema of
// code under route. Unused fields, unknown names, and invalid slots report
// false.
func OpFieldIndex(code, route uint32, slot OpFieldSlot, name string) (int, bool) {
	schema, ok := OpParamSchemaFor(code, route)
	if !ok {
		return 0, false
	}
	var fields []OpField
	switch slot {
	case OpFieldSlotN:
		fields = schema.N[:schema.NCount]
	case OpFieldSlotU:
		fields = schema.U[:schema.UCount]
	case OpFieldSlotF:
		fields = schema.F[:schema.FCount]
	default:
		return 0, false
	}
	for i, field := range fields {
		if field.Name == name {
			return i, true
		}
	}
	return 0, false
}
