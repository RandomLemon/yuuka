#!/usr/bin/env python3
"""Check that every builder writes only what its schema row declares.

The dispatcher-side gates answer "does the kernel read something the schema
does not declare". This script answers the mirror question for the Go builders
in backend/hip/hip_plan*.go: an operation a builder plans must not write an
n[], u[], or f[] position, bind a buffer slot, or set a flag bit that the
(opcode, route) row it targets does not declare. A generated op spec cannot
violate this, so the gate shrinks as families migrate and guards the rest.

How a builder is read:

* The opcodes a function names through `C.YUUKA_OP_*` (excluding flag
  constants) are the rows it targets. A helper that names no opcode contributes
  its writes to the callers that do name one.
* A route is taken from `route: C.uint32_t(RouteX)` in an op literal or from
  `op.route = C.uint32_t(RouteX)`. A route built from a variant or any other
  expression is unknown, so the function is checked against every row of its
  opcodes.
* A write is an `op.n[i]`, `op.u[i]`, `op.f[i]`, or `op.buf[i]` on the left of
  an assignment. A flag write is every `C.YUUKA_OP_FLAG_*` the function names.

Scope and limitations:

* The slice-binding helpers (`setOpFields`, `addWithBuffers`,
  `addBufferSlots`) are resolved from their call site: a variadic buffer list
  binds slots 0..n-1 and a slice literal contributes that many field positions.
  No builder calls them since the HC, MoE, and QSA migrations retired the
  helpers; the resolution stays so a reintroduced helper is still analyzed.
  A slice whose length is not a literal, and a write through a slot index that
  is neither a literal nor a generated field-index constant, cannot be resolved;
  those functions are reported for manual review instead of checked.
* A function that names several opcodes is checked against the union of their
  rows, which can hide a write that only one of them allows.
* Only backend/hip/hip_plan*.go is scanned; a builder that lives elsewhere is
  not covered.

Exit status is 1 when a builder writes something its row does not declare.
"""

from __future__ import annotations

import collections
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIDGE = os.path.join(ROOT, "backend", "hip", "bridge")
GO_DIR = os.path.join(ROOT, "backend", "hip")

OP_DESC_RE = re.compile(r"YUUKA_OP_DESC\((\d+),\s*([A-Za-z0-9_]+),")
OP_FIELDS_RE = re.compile(r'YUUKA_OP_FIELDS\((\d+),\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)"\)')
ROUTE_FIELDS_RE = re.compile(
    r'YUUKA_ROUTE_FIELDS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*'
    r'"([^"]*)",\s*"([^"]*)",\s*"([^"]*)"\)'
)
OP_SLOTS_RE = re.compile(r'YUUKA_OP_SLOTS\((\d+),\s*"([^"]*)"\)')
ROUTE_SLOTS_RE = re.compile(
    r'YUUKA_ROUTE_SLOTS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*"([^"]*)"\)'
)
OP_FLAGS_RE = re.compile(r'YUUKA_OP_FLAGS\((\d+),\s*"([^"]*)"\)')
ROUTE_FLAGS_RE = re.compile(
    r'YUUKA_ROUTE_FLAGS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*"([^"]*)"\)'
)
FLAG_DEF_RE = re.compile(r"#define\s+(YUUKA_OP_FLAG_[A-Z0-9_]+)\s+(0x[0-9a-fA-F]+|\d+)u?")
ROUTE_DEF_RE = re.compile(r"^\s*(YUUKA_ROUTE_[A-Z0-9_]+)\s*=\s*(\d+)", re.M)
GO_ROUTE_CONST_RE = re.compile(
    r"^\t(Route[A-Za-z0-9]+)\s+uint32\s*=\s*uint32\(C\.(YUUKA_ROUTE_[A-Z0-9_]+)\)", re.M
)

GO_FN_RE = re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z0-9_]+)\s*\(", re.M)
GO_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
ASSIGN_RE = re.compile(r"(?<![=!<>])=(?!=)")
FIELD_RE = re.compile(r"\bop\.([nuf])\[\s*([A-Za-z0-9_]+)\s*\]")
SLOT_RE = re.compile(r"\bop\.buf\[\s*([A-Za-z0-9_]+)\s*\]")
GO_FIELD_CONST_RE = re.compile(r"^\t([A-Za-z][A-Za-z0-9_]*)\s*=\s*(\d+)$", re.M)
FLAG_RE = re.compile(r"C\.(YUUKA_OP_FLAG_[A-Z0-9_]+)")
CODE_RE = re.compile(r"C\.(YUUKA_OP_[A-Z0-9_]+)")
ROUTE_LITERAL_RE = re.compile(r"route:\s*C\.uint32_t\(\s*([A-Za-z0-9_.]+)\s*\)")
ROUTE_ASSIGN_RE = re.compile(r"op\.route\s*=\s*C\.uint32_t\(\s*([A-Za-z0-9_.]+)\s*\)")
SLICE_HELPERS = {"setOpFields", "addWithBuffers", "addBufferSlots"}
# Plan plumbing: these write an op through slices, pointers, or loops and never
# decide what an operation means, so a builder's facts do not extend into them.
FRAMEWORK = {
    "add",
    "addBufferSlots",
    "addOp",
    "addWithBuffers",
    "boolU32",
    "boolU64",
    "boundBufferSliceLocked",
    "boundBuffersOpenLocked",
    "check",
    "checkOpFieldSliceLens",
    "setOpFields",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    out = []
    for line in text.split("\n"):
        quote = None
        kept = []
        index = 0
        while index < len(line):
            char = line[index]
            if quote:
                if char == "\\":
                    kept.append(line[index : index + 2])
                    index += 2
                    continue
                if char == quote:
                    quote = None
                kept.append(char)
            elif char in "\"'`":
                quote = char
                kept.append(char)
            elif char == "/" and index + 1 < len(line) and line[index + 1] == "/":
                break
            else:
                kept.append(char)
            index += 1
        out.append("".join(kept))
    return "\n".join(out)


def read_flags() -> dict[str, int]:
    flags: dict[str, int] = {}
    for line in open(os.path.join(BRIDGE, "yuuka_types.h")):
        match = FLAG_DEF_RE.search(line)
        if match:
            flags[match.group(1)] = int(match.group(2), 0)
    return flags


def read_route_values() -> dict[str, int]:
    text = open(os.path.join(BRIDGE, "yuuka_hip.h")).read()
    return {m.group(1): int(m.group(2)) for m in ROUTE_DEF_RE.finditer(text)}


def declared_indices(spec: str) -> set[int]:
    return {index for index, _ in enumerate(spec.split(";")) if spec.strip()}


def slot_mask(tokens: list[str]) -> int:
    mask = 0
    for index, token in enumerate(tokens):
        if token in ("ro", "rw"):
            mask |= 1 << index
    return mask


def read_schema(flags: dict[str, int]):
    enum_to_code: dict[str, int] = {}
    base: dict[int, dict] = {}
    routes: dict[tuple[int, int], dict] = {}
    for line in open(os.path.join(BRIDGE, "ops.def")):
        match = OP_DESC_RE.match(line)
        if match:
            enum_to_code[match.group(2)] = int(match.group(1))
            continue
        match = OP_FIELDS_RE.match(line)
        if match:
            code = int(match.group(1))
            row = base.setdefault(code, {"fields": {}, "slots": 0, "flags": 0})
            row["fields"] = {
                "n": declared_indices(match.group(2)),
                "u": declared_indices(match.group(3)),
                "f": declared_indices(match.group(4)),
            }
            continue
        match = ROUTE_FIELDS_RE.match(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            row = routes.setdefault(key, {"fields": {}, "slots": 0, "flags": 0})
            row["fields"] = {
                "n": declared_indices(match.group(3)),
                "u": declared_indices(match.group(4)),
                "f": declared_indices(match.group(5)),
            }
            continue
        match = OP_SLOTS_RE.match(line)
        if match:
            code = int(match.group(1))
            row = base.setdefault(code, {"fields": {}, "slots": 0, "flags": 0})
            row["slots"] = slot_mask(match.group(2).split(";") if match.group(2) else [])
            continue
        match = ROUTE_SLOTS_RE.match(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            row = routes.setdefault(key, {"fields": {}, "slots": 0, "flags": 0})
            row["slots"] = slot_mask(match.group(3).split(";") if match.group(3) else [])
            continue
        match = OP_FLAGS_RE.match(line)
        if match:
            code = int(match.group(1))
            row = base.setdefault(code, {"fields": {}, "slots": 0, "flags": 0})
            bits = 0
            for name in filter(None, match.group(2).split("|")):
                bits |= flags.get("YUUKA_OP_FLAG_" + name, 0)
            row["flags"] = bits
            continue
        match = ROUTE_FLAGS_RE.match(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            row = routes.setdefault(key, {"fields": {}, "slots": 0, "flags": 0})
            bits = 0
            for name in filter(None, match.group(3).split("|")):
                bits |= flags.get("YUUKA_OP_FLAG_" + name, 0)
            row["flags"] = bits
    return enum_to_code, base, routes


def go_route_constants() -> dict[str, int]:
    """Return {Go route constant: numeric route value}."""
    values = read_route_values()
    text = open(os.path.join(GO_DIR, "opinfo_gen.go")).read()
    out: dict[str, int] = {}
    for name, enum in GO_ROUTE_CONST_RE.findall(text):
        if enum in values:
            out[name] = values[enum]
    return out


def go_field_constants() -> dict[str, int]:
    """Return the generated field-index constants, e.g. OpGemmNIn = 0."""
    text = open(os.path.join(GO_DIR, "opinfo_gen.go")).read()
    return {name: int(value) for name, value in GO_FIELD_CONST_RE.findall(text)}


def go_function_bodies() -> dict[str, list[str]]:
    bodies: dict[str, list[str]] = collections.defaultdict(list)
    for name in sorted(os.listdir(GO_DIR)):
        if not name.startswith("hip_plan") or not name.endswith(".go") or name.endswith("_test.go"):
            continue
        text = strip_comments(open(os.path.join(GO_DIR, name), errors="replace").read())
        starts = [(m.start(), m.group(1)) for m in GO_FN_RE.finditer(text)]
        for index, (start, fn) in enumerate(starts):
            end = starts[index + 1][0] if index + 1 < len(starts) else len(text)
            bodies[fn].append(text[start:end])
    return bodies


CALL_HEAD_RE = re.compile(r"\b(addWithBuffers|addBufferSlots|setOpFields)\s*\(")
SLICE_LITERAL_RE = re.compile(r"^\[\](?:uint64|uint32|float32)\{")


def split_top_level(text: str) -> list[str]:
    """Split a Go argument or element list on its top-level commas."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    quote = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            current.append(char)
            if char == "\\":
                current.append(text[index + 1 : index + 2])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "\"'`":
            quote = char
            current.append(char)
        elif char in "([{":
            depth += 1
            current.append(char)
        elif char in ")]}":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def call_arguments(body: str, open_paren: int):
    """Return the top-level arguments of the call whose '(' is at open_paren."""
    depth = 1
    current: list[str] = []
    parts: list[str] = []
    quote = None
    index = open_paren + 1
    while index < len(body):
        char = body[index]
        if quote:
            current.append(char)
            if char == "\\":
                current.append(body[index + 1 : index + 2])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "\"'`":
            quote = char
            current.append(char)
        elif char in "([{":
            depth += 1
            current.append(char)
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                tail = "".join(current).strip()
                if tail:
                    parts.append(tail)
                return parts
            current.append(char)
        elif char == "," and depth == 1:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    return None


def slice_length(arg: str):
    """Return the element count of a slice literal argument, or None."""
    arg = arg.strip()
    if arg == "nil":
        return 0
    if not SLICE_LITERAL_RE.match(arg):
        return None
    inner = arg[arg.index("{") + 1 : arg.rindex("}")]
    return len(split_top_level(inner)) if inner.strip() else 0


def plumbing_facts(body: str):
    """Return (fields, slots, notes) contributed by the slice-binding helpers."""
    fields: dict[str, set[int]] = collections.defaultdict(set)
    slots: set[int] = set()
    notes: list[str] = []
    for match in CALL_HEAD_RE.finditer(body):
        name = match.group(1)
        args = call_arguments(body, match.end() - 1)
        if args is None:
            notes.append(f"{name} call could not be parsed")
            continue
        if name == "addWithBuffers":
            buffers = args[2:]
        elif name == "addBufferSlots":
            buffers = args[4:]
            for slot, arg in zip(("n", "u", "f"), args[1:4]):
                count = slice_length(arg)
                if count is None:
                    notes.append(f"{name} {slot}[] length is not a literal")
                    continue
                fields[slot] |= set(range(count))
        else:  # setOpFields
            buffers = args[5:]
            for slot, arg in zip(("n", "u", "f"), args[1:4]):
                count = slice_length(arg)
                if count is None:
                    notes.append(f"{name} {slot}[] length is not a literal")
                    continue
                fields[slot] |= set(range(count))
        slots |= set(range(len(buffers)))
    return fields, slots, notes


def resolve_index(token: str, consts: dict[str, int]):
    """Return the slot index a token names, or None when it is not a constant."""
    if token.isdigit():
        return int(token)
    return consts.get(token)


def local_facts(body: str, enum_to_code: dict[str, int], route_consts: dict[str, int],
                field_consts: dict[str, int]):
    codes: set[int] = set()
    for name in CODE_RE.findall(body):
        if name.startswith("YUUKA_OP_FLAG_"):
            continue
        if name in enum_to_code:
            codes.add(enum_to_code[name])
    routes: set[int] = set()
    unknown_route = False
    for expr in ROUTE_LITERAL_RE.findall(body) + ROUTE_ASSIGN_RE.findall(body):
        if expr in route_consts:
            routes.add(route_consts[expr])
        else:
            unknown_route = True
    fields: dict[str, set[int]] = collections.defaultdict(set)
    slots: set[int] = set()
    notes: list[str] = []
    for line in body.split("\n"):
        match = ASSIGN_RE.search(line)
        if not match:
            continue
        lhs = line[: match.start()]
        for slot, token in FIELD_RE.findall(lhs):
            index = resolve_index(token, field_consts)
            if index is None:
                notes.append(f"writes {slot}[] through a variable index")
                continue
            fields[slot].add(index)
        for token in SLOT_RE.findall(lhs):
            index = resolve_index(token, field_consts)
            if index is None:
                notes.append("binds a slot through a variable index")
                continue
            slots.add(index)
    flags = set(FLAG_RE.findall(body))
    plumbing_fields, plumbing_slots, plumbing_notes = plumbing_facts(body)
    for slot, indices in plumbing_fields.items():
        fields[slot] |= indices
    slots |= plumbing_slots
    notes += plumbing_notes
    calls = {name for name in GO_CALL_RE.findall(body) if name not in ("C",)}
    return codes, routes, unknown_route, fields, slots, flags, notes, calls


def main() -> int:
    flags = read_flags()
    enum_to_code, base, routes = read_schema(flags)
    route_consts = go_route_constants()
    bodies = go_function_bodies()

    field_consts = go_field_constants()
    facts = {}
    for fn, body_list in bodies.items():
        merged = {
            "codes": set(), "routes": set(), "unknown_route": False,
            "fields": collections.defaultdict(set), "slots": set(), "flags": set(),
            "notes": [], "calls": set(),
        }
        for body in body_list:
            codes, route_numbers, unknown, fields, slots, flag_names, notes, calls = local_facts(
                body, enum_to_code, route_consts, field_consts
            )
            merged["codes"] |= codes
            merged["routes"] |= route_numbers
            merged["unknown_route"] |= unknown
            for slot, indices in fields.items():
                merged["fields"][slot] |= indices
            merged["slots"] |= slots
            merged["flags"] |= flag_names
            merged["notes"] += notes
            merged["calls"] |= calls
        facts[fn] = merged

    def unit(fn: str, seen: set[str]):
        """Return (codes, routes, unknown_route, fields, slots, flags, notes) for a unit."""
        if fn in seen or fn not in facts:
            return None
        seen.add(fn)
        own = facts[fn]
        fields = collections.defaultdict(set, {k: set(v) for k, v in own["fields"].items()})
        slots = set(own["slots"])
        flag_names = set(own["flags"])
        notes = list(own["notes"])
        codes = set(own["codes"])
        routes = set(own["routes"])
        unknown = own["unknown_route"]
        for callee in own["calls"]:
            if callee not in facts or callee == fn or callee in FRAMEWORK:
                continue
            if facts[callee]["codes"]:
                continue  # the callee names its own opcodes and is checked on its own
            sub = unit(callee, seen)
            if sub is None:
                continue
            _codes, _routes, _unknown, sub_fields, sub_slots, sub_flags, sub_notes = sub
            for slot, indices in sub_fields.items():
                fields[slot] |= indices
            slots |= sub_slots
            flag_names |= sub_flags
            notes += sub_notes
        return codes, routes, unknown, fields, slots, flag_names, notes

    violations: list[str] = []
    reviews: list[str] = []
    checked = 0
    for fn in sorted(facts):
        if not facts[fn]["codes"]:
            continue
        result = unit(fn, set())
        if result is None:
            continue
        codes, route_numbers, unknown_route, fields, slots, flag_names, notes = result
        checked += 1
        rows = []
        for code in sorted(codes):
            if unknown_route or not route_numbers:
                rows.append(base.get(code, {"fields": {}, "slots": 0, "flags": 0}))
                rows += [row for (row_code, _route), row in routes.items() if row_code == code]
            else:
                for route in sorted(route_numbers):
                    if (code, route) not in routes:
                        violations.append(
                            f"  {fn}: names route {route} for op {code}, which ops.def does not declare"
                        )
                        continue
                    rows.append(routes[(code, route)])
        if not rows:
            reviews.append(f"  {fn}: names opcode(s) {sorted(codes)} with no schema row")
            continue
        for slot, indices in sorted(fields.items()):
            allowed = set()
            for row in rows:
                allowed |= row["fields"].get(slot, set())
            extra = sorted(indices - allowed)
            if extra:
                violations.append(
                    f"  {fn}: writes {slot}{extra}, no row it targets declares them"
                )
        allowed_slots = 0
        for row in rows:
            allowed_slots |= row["slots"]
        extra_slots = sorted(index for index in slots if not allowed_slots >> index & 1)
        if extra_slots:
            violations.append(
                f"  {fn}: binds slot(s) {extra_slots}, no row it targets declares them"
            )
        allowed_flags = 0
        for row in rows:
            allowed_flags |= row["flags"]
        for name in sorted(flag_names):
            bits = flags.get(name, 0)
            if bits and bits & ~allowed_flags:
                violations.append(
                    f"  {fn}: sets {name}, no row it targets declares it"
                )
        if notes:
            reviews.append(f"  {fn}: " + "; ".join(sorted(set(notes))))

    print(f"builder units that name an opcode: {checked}")
    print(f"builders writing something no target row declares: {len(violations)}")
    for line in violations:
        print(line)
    print(f"builders that need a manual review: {len(reviews)}")
    for line in reviews:
        print(line)

    if violations:
        return 1
    print("every builder writes only fields, slots, and flags its rows declare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
