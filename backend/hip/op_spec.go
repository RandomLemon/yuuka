//go:build hip && linux

package hip

/*
#cgo CFLAGS: -I${SRCDIR}/bridge
#include <stdlib.h>
#include "yuuka_hip.h"
*/
import "C"

import (
	"errors"
	"fmt"
)

// OpSpec is the sealed interface every generated op spec implements. A spec
// carries the schema fields of one (opcode, route) row, the buffer slots it
// binds, and the flag bits it sets; Plan.AddOp is the single adder that turns
// it into a planned operation. The interface is sealed because the positional
// record a spec encodes is generated from ops.def.
type OpSpec interface {
	opRecord() opRecord
}

// opRecord is the positional form of one op spec: the op code and route it
// names, its flag bits, the n[]/u[]/f[] values in schema order, and the
// buffer slot bindings. Generated encoders fill only the positions their
// ops.def row declares.
type opRecord struct {
	code  uint32
	route uint32
	flags uint32
	n     [6]uint64
	u     [4]uint32
	f     [4]float32
	slots [16]BufferSlot
}

// AddOp appends the operation described by spec. It rejects a spec that sets a
// flag bit its (opcode, route) row does not declare or binds a buffer to a slot
// the row does not declare, so a typed caller cannot plan an operation the
// schema does not describe; the native validator still checks pointers, spans,
// alignment, and shapes. A slot left unset stays unbound.
func (p *Plan) AddOp(spec OpSpec) error {
	if p == nil {
		return errors.New("hip: plan is closed")
	}
	if spec == nil {
		return errors.New("hip: nil op spec")
	}
	rec := spec.opRecord()
	if rec.code > MaxOpCode || opBaseNameTable[rec.code] == "" {
		return fmt.Errorf("%w: hip: op spec names unknown op code %d", ErrInvalidArgument, rec.code)
	}
	name := OpRouteName(rec.code, rec.route)
	if extra := rec.flags &^ OpFlagMask(rec.code, rec.route); extra != 0 {
		return fmt.Errorf("%w: hip: op %s sets undeclared flag bits %#x",
			ErrInvalidArgument, name, extra)
	}
	ro, rw := OpSlotAccess(rec.code, rec.route)
	declared := ro | rw

	op := C.yuuka_op{
		code:  C.uint32_t(rec.code),
		route: C.uint32_t(rec.route),
		flags: C.uint32_t(rec.flags),
	}
	for i, value := range rec.n {
		op.n[i] = C.uint64_t(value)
	}
	for i, value := range rec.u {
		op.u[i] = C.uint32_t(value)
	}
	for i, value := range rec.f {
		op.f[i] = C.float(value)
	}
	var bound []*Buffer
	for i, slot := range rec.slots {
		if slot.Buf == nil {
			continue
		}
		if declared>>uint(i)&1 == 0 {
			return fmt.Errorf("%w: hip: op %s binds slot %d, which its schema does not declare",
				ErrInvalidArgument, name, i)
		}
		op.buf[i] = slot.Buf.ptr
		op.off[i] = C.uint64_t(slot.Off)
		bound = append(bound, slot.Buf)
	}
	if err := p.check(bound...); err != nil {
		return err
	}
	return p.add(op)
}
