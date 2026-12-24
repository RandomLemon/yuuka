//go:build hip && linux

//go:generate python3 ../../scripts/gen_opinfo.py

package hip

// Op*, Route*, MaxOpCode, and opFlagTail are generated from
// backend/hip/bridge/ops.def into opinfo_gen.go bound to C constants. Keep
// backend/hip/bridge/ops.def as the single source when editing names or roles.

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
// attribution needs, not a copy of the whole yuuka_op.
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
