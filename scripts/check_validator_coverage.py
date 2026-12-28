#!/usr/bin/env python3
"""Report op parameter slots the schema declares that no validator reads.

Every opcode in backend/hip/bridge/ops.def names one validator and one
dispatcher. The C++ validators are the authority for pointer, offset, span,
alignment, and writability, so a parameter slot a dispatcher passes to a kernel
and no validator ever reads is a hole: the kernel consumes a value nothing
checked. This script pairs the two functions through ops.def and reports, per
opcode, every n[], u[], and f[] slot that gap covers.

It also checks the other direction of the schema: every field the generated
schema declares for an opcode or one of its routes must be read by the
validator that serves it, so a declared field no validator constrains cannot
sit in the contract unnoticed. A route row that names a route the validator
does not serve is reported as well.

Scope and limitations:

* Only n[], u[], and f[] are compared. Buffer slots, offsets, flags, and route
  are validated through shared span helpers, so a slot-set diff on those would
  be noise.
* The call graph is resolved by name inside backend/hip/bridge/*.cpp plus
  bridge_internal.h, quant_traits.h, and yuuka_types.h. Only functions that
  take the op record are indexed, so a helper that reads op slots through a
  struct return (qsa_dimensions) is followed like any other callee. Same-named
  overloads are unioned, which can only over-approximate what a validator
  reads.
* A read through an alias of the op record is not detected; the bridge does not
  use one today.
* It reports reads, not whether the value a validator reads is actually
  constrained. A validator that reads a slot and ignores its value still passes.
* Route-specific validators are resolved from the `case YUUKA_ROUTE_*: return
  fn(...)` arms of the opcode's route validator and route dispatcher.

Exit status is 1 when any opcode has a gap or any declared field is unread.
"""

from __future__ import annotations

import collections
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIDGE = os.path.join(ROOT, "backend", "hip", "bridge")
SOURCES = sorted(f for f in os.listdir(BRIDGE) if f.endswith(".cpp"))
SOURCES += ["bridge_internal.h", "quant_traits.h", "yuuka_types.h"]

# Any function that takes the op record, whatever it returns: a helper such as
# qsa_dimensions returns a struct and still reads op slots.
FN_RE = re.compile(
    r"^(?:static\s+|inline\s+|constexpr\s+)*[A-Za-z_][A-Za-z0-9_:<>,\s\*&]*?"
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
    re.M,
)
READ_RE = re.compile(r"\bop(?:->|\.)([nuf])\s*\[\s*(\d+)\s*\]")
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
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
ROUTE_CASE_RE = re.compile(
    r"case\s+(YUUKA_ROUTE_[A-Z0-9_]+)\s*:\s*return\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)


def function_bodies() -> dict[str, list[str]]:
    bodies: dict[str, list[str]] = collections.defaultdict(list)
    for name in SOURCES:
        path = os.path.join(BRIDGE, name)
        if not os.path.exists(path):
            continue
        text = open(path, errors="replace").read()
        for match in FN_RE.finditer(text):
            if "yuuka_op" not in match.group(2):
                continue
            fn, start = match.group(1), match.end() - 1
            depth, index = 0, start
            while index < len(text):
                if text[index] == "{":
                    depth += 1
                elif text[index] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                index += 1
            bodies[fn].append(text[start : index + 1])
    return bodies


def reads(bodies: dict[str, list[str]], name: str, seen: set[str] | None = None):
    """Return the {slot: set(indices)} a function reads, following its calls."""
    seen = seen if seen is not None else set()
    if name in seen or name not in bodies:
        return collections.defaultdict(set)
    seen.add(name)
    out: dict[str, set[int]] = collections.defaultdict(set)
    for body in bodies[name]:
        for slot, index in READ_RE.findall(body):
            out[slot].add(int(index))
        for callee in set(CALL_RE.findall(body)):
            if callee in bodies:
                for slot, indices in reads(bodies, callee, seen).items():
                    out[slot] |= indices
    return out


def opcodes() -> list[tuple[int, str, str]]:
    pairs = []
    for line in open(os.path.join(BRIDGE, "ops.def")):
        match = OP_DESC_RE.match(line)
        if match:
            pairs.append((int(match.group(1)), match.group(2), match.group(3)))
    return pairs


def declared_slots(spec: str) -> set[int]:
    return {index for index, _ in enumerate(spec.split(";")) if spec.strip()}


def route_cases(bodies: dict[str, list[str]], name: str) -> dict[str, str]:
    """Return the {route enum: callee} arms of a route switch function."""
    out: dict[str, str] = {}
    for body in bodies.get(name, []):
        for route, callee in ROUTE_CASE_RE.findall(body):
            out[route] = callee
    return out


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
    bodies = function_bodies()
    pairs = opcodes()
    unresolved = [p for p in pairs if p[1] not in bodies or p[2] not in bodies]
    gaps = []
    for code, validate_fn, dispatch_fn in pairs:
        if validate_fn not in bodies or dispatch_fn not in bodies:
            continue
        validated = reads(bodies, validate_fn)
        dispatched = reads(bodies, dispatch_fn)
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
    for code, validate_fn, dispatch_fn in pairs:
        if validate_fn not in bodies:
            continue
        validate_routes = route_cases(bodies, validate_fn)
        declared = base_schema.get(code)
        if declared is None:
            unread.append((code, "base", validate_fn, "schema", ["no base field row"]))
            continue
        for slot in ("n", "u", "f"):
            missing = sorted(declared[slot] - reads(bodies, validate_fn)[slot])
            if missing:
                unread.append((code, "base", validate_fn, slot, missing))
        for (row_code, route), schema in sorted(route_schema.items()):
            if row_code != code:
                continue
            enum = route_enums.get((row_code, route))
            callee = validate_routes.get(enum) if enum else None
            if callee is None:
                unserved.append((code, route, enum or "?"))
                continue
            for slot in ("n", "u", "f"):
                missing = sorted(schema[slot] - reads(bodies, callee)[slot])
                if missing:
                    unread.append((code, f"route {route}", callee, slot, missing))

    print(f"declared fields no validator reads: {len(unread)}")
    for code, where, fn, slot, missing in unread:
        print(f"  code {code:>2} {where}: {slot}{missing} declared, validator {fn} does not read it")
    print(f"route rows naming a route the validator does not serve: {len(unserved)}")
    for code, route, enum in unserved:
        print(f"  code {code:>2} route {route} ({enum}) has no validator arm")

    if unresolved or gaps or unread or unserved:
        return 1
    print("every dispatcher-read parameter slot is read by its validator")
    print("every declared field is read by the validator that serves it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
