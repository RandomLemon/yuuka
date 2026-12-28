#!/usr/bin/env python3
"""Report op parameter slots the schema and the dispatchers disagree about.

Every opcode in backend/hip/bridge/ops.def names one validator and one
dispatcher. The C++ validators are the authority for pointer, offset, span,
alignment, and writability, so a parameter slot a dispatcher passes to a kernel
and no validator ever reads is a hole: the kernel consumes a value nothing
checked. This script pairs the two functions through ops.def and reports, per
opcode, every n[], u[], and f[] slot that gap covers.

It also checks the schema in both directions:

* every field the generated schema declares for an opcode or one of its routes
  must be read by the validator that serves it, so a declared field no validator
  constrains cannot sit in the contract unnoticed;
* every field a dispatcher reads must be declared by the row that serves it, so
  a field the kernel consumes cannot sit outside the schema. A route row that
  names a route the validator does not serve is reported as well.

Paths are scoped to one op code through scripts/bridge_paths.py, so a shared
dispatcher that switches on `op.code` no longer contributes the fields of the
other opcodes it serves.

Scope and limitations:

* Only n[], u[], and f[] are compared. Buffer slots, offsets, flags, and route
  are validated through shared span helpers, so a slot-set diff on those would
  be noise.
* The call graph is resolved by name inside backend/hip/bridge/*.cpp plus
  bridge_internal.h, quant_traits.h, and yuuka_types.h. Only functions that
  take the op record are indexed, so a helper that reads op slots through a
  struct return (qsa_dimensions) is followed like any other callee. Same-named
  overloads are unioned, which can only over-approximate what a validator reads.
* A read through an alias of the op record is not detected; the bridge does not
  use one today.
* It reports reads, not whether the value a validator reads is actually
  constrained. A validator that reads a slot and ignores its value still passes.
* Route-specific validators are resolved from the `case YUUKA_ROUTE_*: return
  fn(...)` arms of the opcode's route validator and route dispatcher. A function
  with no route arm at all serves every declared route of its opcode, because it
  handles them inline; a function that has arms but not the row's route is
  reported as unserved.

Exit status is 1 when any opcode has a gap, any declared field is unread, or any
dispatcher reads an undeclared field.
"""

from __future__ import annotations

import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge_paths  # noqa: E402

BRIDGE = bridge_paths.BRIDGE
READ_RE = re.compile(r"\bop(?:->|\.)([nuf])\s*\[\s*(\d+)\s*\]")
OP_DESC_RE = re.compile(
    r'YUUKA_OP_DESC\((\d+),\s*[^,]+,\s*[^,]+,\s*"[^"]*",\s*([A-Za-z0-9_]+),\s*([A-Za-z0-9_]+),'
)
ROUTE_OP_RE = re.compile(
    r'YUUKA_ROUTE_OP\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*([A-Za-z0-9_]+),'
)
OP_FIELDS_RE = re.compile(r'YUUKA_OP_FIELDS\((\d+),\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)"\)')
ROUTE_FIELDS_RE = re.compile(
    r'YUUKA_ROUTE_FIELDS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*'
    r'"([^"]*)",\s*"([^"]*)",\s*"([^"]*)"\)'
)


def field_reads(body: str) -> dict[str, set[int]]:
    out: dict[str, set[int]] = collections.defaultdict(set)
    for slot, index in READ_RE.findall(body):
        out[slot].add(int(index))
    return out


def merge_reads(a: dict[str, set[int]], b: dict[str, set[int]]) -> dict[str, set[int]]:
    out: dict[str, set[int]] = collections.defaultdict(set)
    for source in (a, b):
        for slot, indices in source.items():
            out[slot] |= indices
    return out


def reads(bodies: dict[str, list[str]], name: str, code_enum: str | None):
    """Return the {slot: set(indices)} a function reads, following its calls."""
    fact = bridge_paths.resolve(bodies, name, field_reads, merge_reads, code_enum)
    return fact if fact is not None else collections.defaultdict(set)


def opcodes() -> list[tuple[int, str, str]]:
    pairs = []
    for line in open(os.path.join(BRIDGE, "ops.def")):
        match = OP_DESC_RE.match(line)
        if match:
            pairs.append((int(match.group(1)), match.group(2), match.group(3)))
    return pairs


def declared_slots(spec: str) -> set[int]:
    return {index for index, _ in enumerate(spec.split(";")) if spec.strip()}


def schemas() -> tuple[dict[int, dict[str, set[int]]], dict[tuple[int, int], dict[str, set[int]]],
                     dict[tuple[int, int], str]]:
    base: dict[int, dict[str, set[int]]] = {}
    routes: dict[tuple[int, int], dict[str, set[int]]] = {}
    route_enums: dict[tuple[int, int], str] = {}
    for line in open(os.path.join(BRIDGE, "ops.def")):
        match = OP_FIELDS_RE.match(line)
        if match:
            base[int(match.group(1))] = {
                "n": declared_slots(match.group(2)),
                "u": declared_slots(match.group(3)),
                "f": declared_slots(match.group(4)),
            }
            continue
        match = ROUTE_FIELDS_RE.match(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            routes[key] = {
                "n": declared_slots(match.group(3)),
                "u": declared_slots(match.group(4)),
                "f": declared_slots(match.group(5)),
            }
            continue
        match = ROUTE_OP_RE.match(line)
        if match:
            route_enums[(int(match.group(1)), int(match.group(2)))] = match.group(3)
    return base, routes, route_enums


def main() -> int:
    sources = [path for path in bridge_paths.bridge_sources() if path.endswith(".cpp")]
    sources += [
        os.path.join(BRIDGE, name)
        for name in ("bridge_internal.h", "quant_traits.h", "yuuka_types.h")
    ]
    bodies = bridge_paths.function_bodies(sources, require_op_param=True)
    enums = bridge_paths.opcode_enums()
    route_value = bridge_paths.route_values()
    pairs = opcodes()
    unresolved = [p for p in pairs if p[1] not in bodies or p[2] not in bodies]
    gaps = []
    for code, validate_fn, dispatch_fn in pairs:
        if validate_fn not in bodies or dispatch_fn not in bodies:
            continue
        validated = reads(bodies, validate_fn, enums.get(code))
        dispatched = reads(bodies, dispatch_fn, enums.get(code))
        for slot in ("n", "u", "f"):
            missing = sorted(dispatched[slot] - validated[slot])
            if missing:
                gaps.append((code, validate_fn, dispatch_fn, slot, missing,
                             sorted(validated[slot]), sorted(dispatched[slot])))

    print(f"opcodes in ops.def: {len(pairs)}  resolved: {len(pairs) - len(unresolved)}")
    for code, validate_fn, dispatch_fn in unresolved:
        print(f"UNRESOLVED code {code}: validate={validate_fn} dispatch={dispatch_fn}")
    print(f"opcodes whose dispatcher reads a slot its validator does not: {len(gaps)}")
    for code, validate_fn, dispatch_fn, slot, missing, validated, dispatched in gaps:
        print(
            f"  code {code:>2} {dispatch_fn}: {slot}{missing} read by dispatch, "
            f"validator {validate_fn} reads {slot}{validated} (dispatch reads {slot}{dispatched})"
        )
    base_schema, route_schema, route_enums = schemas()
    unread = []
    unserved = []
    unserved_dispatch = []
    undeclared = []
    for code, validate_fn, dispatch_fn in pairs:
        if validate_fn not in bodies or dispatch_fn not in bodies:
            continue
        code_enum = enums.get(code)
        validate_routes = bridge_paths.route_cases(bodies, validate_fn)
        dispatch_routes = bridge_paths.route_cases(bodies, dispatch_fn)
        declared = base_schema.get(code)
        if declared is None:
            unread.append((code, "base", validate_fn, "schema", ["no base field row"]))
        else:
            for slot in ("n", "u", "f"):
                missing = sorted(declared[slot] - reads(bodies, validate_fn, code_enum)[slot])
                if missing:
                    unread.append((code, "base", validate_fn, slot, missing))
        # The validator side of a route row: a declared route field must be read
        # by the validator arm that serves the route.
        for (row_code, route), schema in sorted(route_schema.items()):
            if row_code != code:
                continue
            enum = route_enums.get((row_code, route))
            callees = validate_routes.get(enum) if enum else None
            if not callees:
                if validate_routes:
                    unserved.append((code, route, enum or "?"))
                    continue
                # A validator without a route switch serves every declared route
                # of its opcode; it handles them inline.
                callees = [validate_fn]
            read: dict[str, set[int]] = collections.defaultdict(set)
            for callee in callees:
                for slot, indices in reads(bodies, callee, code_enum).items():
                    read[slot] |= indices
            for slot in ("n", "u", "f"):
                missing = sorted(schema[slot] - read[slot])
                if missing:
                    unread.append((code, f"route {route}", ", ".join(callees), slot, missing))

        # The dispatcher side: a route row resolves through the route arm whose
        # enum value matches, and route 0 through the arm for value 0.
        rows = [(0, None, declared)] + [
            (route, route_enums.get((code, route)), schema)
            for (row_code, route), schema in sorted(route_schema.items())
            if row_code == code
        ]
        for route, enum, schema in rows:
            if schema is None:
                continue
            if route:
                callees = dispatch_routes.get(enum)
                if not callees:
                    if dispatch_routes:
                        unserved_dispatch.append((code, route, enum or "?"))
                        continue
                    callees = [dispatch_fn]
            else:
                callees = [
                    name
                    for arm_enum, names in dispatch_routes.items()
                    if route_value.get(arm_enum) == 0
                    for name in names
                ] or [dispatch_fn]
            dispatched = collections.defaultdict(set)
            for callee in callees:
                for slot, indices in reads(bodies, callee, code_enum).items():
                    dispatched[slot] |= indices
            for slot in ("n", "u", "f"):
                missing = sorted(dispatched[slot] - schema[slot])
                if missing:
                    undeclared.append((code, route, slot, missing, sorted(schema[slot])))

    print(f"declared fields no validator reads: {len(unread)}")
    for code, where, fn, slot, missing in unread:
        print(f"  code {code:>2} {where}: {slot}{missing} declared, validator {fn} does not read it")
    print(f"rows whose dispatcher reads a field the row does not declare: {len(undeclared)}")
    for code, route, slot, missing, declared_slots in undeclared:
        print(
            f"  code {code:>2} route {route}: dispatcher reads {slot}{missing}, "
            f"row declares {slot}{declared_slots}"
        )
    print(f"route rows naming a route the validator does not serve: {len(unserved)}")
    for code, route, enum in unserved:
        print(f"  code {code:>2} route {route} ({enum}) has no validator arm")
    print(f"route rows naming a route the dispatcher does not serve: {len(unserved_dispatch)}")
    for code, route, enum in unserved_dispatch:
        print(f"  code {code:>2} route {route} ({enum}) has no dispatcher arm")

    if unresolved or gaps or unread or undeclared or unserved or unserved_dispatch:
        return 1
    print("every dispatcher-read parameter slot is read by its validator")
    print("every declared field is read by the validator that serves it")
    print("every field a dispatcher reads is declared by its row")
    return 0


if __name__ == "__main__":
    sys.exit(main())
