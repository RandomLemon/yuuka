//go:build hip && linux

package hip

import "github.com/yuuka-ai/yuuka/backend/hip/opinfo"

// OpInfo, OpRole, and the generated op parameter schema metadata live in the
// pure-Go opinfo package. The plan shadow below stays in backend/hip because it
// indexes Plan-internal slot arrays.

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
	f     [4]float32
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
func (r *opShadow) info(index int, bufs []uintptr, offsets []uint64) opinfo.OpInfo {
	info := opinfo.OpInfo{
		Index: index,
		Code:  r.code,
		Flags: r.flags,
		Route: r.route,
		N:     r.n,
		U:     r.u,
		F:     r.f,
		Roles: opinfo.OpRoles(r.code, r.route),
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
