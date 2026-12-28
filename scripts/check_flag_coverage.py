#!/usr/bin/env python3
"""Check the ops.def flag declarations against the bridge and the kernels.

ops.def declares, per opcode and per (opcode, route) pair, the YUUKA_OP_FLAG_*
bits that pair accepts, and yuuka_plan_add rejects every other bit. This script
keeps that declaration honest in both directions:

* every active opcode and every route row has exactly one declaration, and
  every declared name exists in yuuka_types.h;
* every flag constant in yuuka_types.h is declared by at least one row, so a
  constant cannot sit in the header undeclared;
* a validator's hand-written allowed mask (`op.flags & ~(A | B)`) never allows
  a bit the declaration omits, so the two gates cannot disagree;
* every declared bit is mentioned in the row's validator or dispatcher path
  (or by the plan/executor layer), so a declared bit nothing reads cannot
  become a silent no-op.

Scope and limitations:

* The call graph is resolved by name across backend/hip/bridge/*.cpp,
  backend/hip/bridge/*.h, and kernels/hip/**, with comments stripped. Same-named
  functions are unioned, which can only over-approximate what a path mentions.
* A shared validator that switches on `op.code` contributes every branch to
  every opcode it serves, so a declaration derived from it is a superset of what
  one opcode needs. Tightening those rows needs a per-code branch analysis.
* Route-specific validators and dispatchers are resolved from the
  `case YUUKA_ROUTE_*: return fn(...)` arms of the opcode's route functions;
  route 0 resolves through the arm whose enum value is 0.
* It reports mentions, not whether the value a path reads is constrained.

Exit status is 1 when any rule fails.
"""

from __future__ import annotations

import collections
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIDGE = os.path.join(ROOT, "backend", "hip", "bridge")
KERNELS = os.path.join(ROOT, "kernels", "hip")

FLAG_DEF_RE = re.compile(r"#define\s+(YUUKA_OP_FLAG_[A-Z0-9_]+)\s+(0x[0-9a-fA-F]+|\d+)u?")
ROUTE_DEF_RE = re.compile(r"^\s*(YUUKA_ROUTE_[A-Z0-9_]+)\s*=\s*(\d+)", re.M)
FN_RE = re.compile(
    r"^(?:static\s+|inline\s+|constexpr\s+|template\s*<[^>]*>\s*)*"
    r"[A-Za-z_][A-Za-z0-9_:<>,\s\*&]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{)]*)\)\s*(?:const\s*)?\{",
    re.M,
)
MASK_RE = re.compile(r"flags\s*&\s*~\s*(\([^)]*\)|YUUKA_OP_FLAG_[A-Z0-9_]+)")
FLAG_RE = re.compile(r"YUUKA_OP_FLAG_[A-Z0-9_]+")
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
ROUTE_CASE_RE = re.compile(
    r"case\s+(YUUKA_ROUTE_[A-Z0-9_]+)\s*:\s*return\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
OP_DESC_RE = re.compile(
    r'YUUKA_OP_DESC\((\d+),\s*[^,]+,\s*[^,]+,\s*"([^"]*)",\s*([A-Za-z0-9_]+),\s*([A-Za-z0-9_]+),'
)
ROUTE_OP_RE = re.compile(
    r'YUUKA_ROUTE_OP\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*([A-Za-z0-9_]+),\s*"([^"]*)"'
)
OP_FLAGS_RE = re.compile(r'YUUKA_OP_FLAGS\((\d+),\s*"([^"]*)"\)')
ROUTE_FLAGS_RE = re.compile(
    r'YUUKA_ROUTE_FLAGS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*"([^"]*)"\)'
)

BRIDGE_LEVEL = {
    "yuuka_plan_add",
    "yuuka_plan_add_parallel",
    "validate_hc_packed_input_producer",
    "route_is_graph_capturable",
    "op_is_graph_capturable",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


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


def source_paths() -> list[str]:
    paths = [
        os.path.join(BRIDGE, name)
        for name in sorted(os.listdir(BRIDGE))
        if name.endswith((".cpp", ".h"))
    ]
    for base, _dirs, files in os.walk(KERNELS):
        for name in sorted(files):
            if name.endswith((".hip", ".cuh", ".h", ".cpp")):
                paths.append(os.path.join(base, name))
    return paths


def function_bodies() -> dict[str, list[str]]:
    bodies: dict[str, list[str]] = collections.defaultdict(list)
    for path in source_paths():
        text = strip_comments(open(path, errors="replace").read())
        for match in FN_RE.finditer(text):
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


class Paths:
    """Resolves the allowed-mask bits and mentioned bits of a function path."""

    def __init__(self, bodies: dict[str, list[str]], flags: dict[str, int]):
        self.bodies = bodies
        self.flags = flags
        self.local: dict[str, tuple[int, int, bool]] = {}

    def local_sets(self, name: str) -> tuple[int, int, bool]:
        if name in self.local:
            return self.local[name]
        allowed = mentioned = 0
        has_mask = False
        for body in self.bodies[name]:
            spans = []
            for match in MASK_RE.finditer(body):
                spans.append(match.span())
                has_mask = True
                for flag in FLAG_RE.findall(match.group(1)):
                    allowed |= self.flags.get(flag, 0)
            for match in FLAG_RE.finditer(body):
                if any(a <= match.start() < b for a, b in spans):
                    continue
                mentioned |= self.flags.get(match.group(0), 0)
        self.local[name] = (allowed, mentioned, has_mask)
        return self.local[name]

    def resolve(self, name: str, seen: set[str] | None = None) -> tuple[int, int, bool]:
        seen = seen if seen is not None else set()
        if name in seen or name not in self.bodies:
            return 0, 0, False
        seen.add(name)
        allowed, mentioned, has_mask = self.local_sets(name)
        for body in self.bodies[name]:
            for callee in set(CALL_RE.findall(body)):
                if callee in self.bodies and callee != name:
                    a, m, hm = self.resolve(callee, seen)
                    allowed |= a
                    mentioned |= m
                    has_mask |= hm
        return allowed, mentioned, has_mask

    def route_cases(self, name: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = collections.defaultdict(list)
        for body in self.bodies.get(name, []):
            for route, callee in ROUTE_CASE_RE.findall(body):
                out[route].append(callee)
        return out


def names_for(bits: int, flags: dict[str, int]) -> str:
    chosen: list[str] = []
    rest = bits
    for name, value in sorted(flags.items(), key=lambda kv: (-bin(kv[1]).count("1"), kv[0])):
        if value and bin(value).count("1") > 1 and (value & rest) == value:
            chosen.append(name)
            rest &= ~value
    for name, value in sorted(flags.items()):
        if value and bin(value).count("1") == 1 and (value & rest) == value:
            chosen.append(name)
            rest &= ~value
    if rest:
        chosen.append(f"UNKNOWN_{rest:#x}")
    return "|".join(n.replace("YUUKA_OP_FLAG_", "") for n in sorted(chosen)) or "-"


def parse_declarations(flags: dict[str, int]):
    ops: list[tuple[int, str, str, str]] = []
    routes: list[tuple[int, int, str]] = []
    base_flags: dict[int, int] = {}
    route_flags: dict[tuple[int, int], int] = {}
    problems: list[str] = []
    for lineno, line in enumerate(open(os.path.join(BRIDGE, "ops.def")), 1):
        match = OP_DESC_RE.match(line)
        if match:
            ops.append((int(match.group(1)), match.group(2), match.group(3), match.group(4)))
            continue
        match = ROUTE_OP_RE.match(line)
        if match:
            routes.append((int(match.group(1)), int(match.group(2)), match.group(3)))
            continue
        match = OP_FLAGS_RE.match(line)
        if match:
            code = int(match.group(1))
            bits = 0
            for name in filter(None, match.group(2).split("|")):
                full = "YUUKA_OP_FLAG_" + name
                if full not in flags:
                    problems.append(f"ops.def:{lineno}: op {code} declares unknown flag {name}")
                    continue
                bits |= flags[full]
            if code in base_flags:
                problems.append(f"ops.def:{lineno}: duplicate flag declaration for op {code}")
            base_flags[code] = bits
            continue
        match = ROUTE_FLAGS_RE.match(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            bits = 0
            for name in filter(None, match.group(3).split("|")):
                full = "YUUKA_OP_FLAG_" + name
                if full not in flags:
                    problems.append(f"ops.def:{lineno}: route {key} declares unknown flag {name}")
                    continue
                bits |= flags[full]
            if key in route_flags:
                problems.append(f"ops.def:{lineno}: duplicate flag declaration for {key}")
            route_flags[key] = bits
    return ops, routes, base_flags, route_flags, problems


def main() -> int:
    flags = read_flags()
    route_value = read_route_values()
    paths = Paths(function_bodies(), flags)
    ops, routes, base_flags, route_flags, problems = parse_declarations(flags)

    active = {code for code, _base, _validate, _dispatch in ops}
    route_keys = {(code, route) for code, route, _enum in routes}
    for code in sorted(active - set(base_flags)):
        problems.append(f"op {code} has no YUUKA_OP_FLAGS row")
    for code in sorted(set(base_flags) - active):
        problems.append(f"YUUKA_OP_FLAGS row for inactive op {code}")
    for key in sorted(route_keys - set(route_flags)):
        problems.append(f"route {key} has no YUUKA_ROUTE_FLAGS row")
    for key in sorted(set(route_flags) - route_keys):
        problems.append(f"YUUKA_ROUTE_FLAGS row {key} has no YUUKA_ROUTE_OP row")

    bridge_bits = 0
    for name in paths.bodies:
        if name in BRIDGE_LEVEL or name.startswith(("run_plan", "execute")):
            _, mentioned, _ = paths.resolve(name)
            bridge_bits |= mentioned

    declared_any = 0
    for bits in list(base_flags.values()) + list(route_flags.values()):
        declared_any |= bits
    orphans = [
        name for name, value in flags.items() if value and not (value & declared_any)
    ]

    mask_gaps: list[str] = []
    unmentioned: list[str] = []
    no_mask: list[str] = []
    rows = 0
    for code, base_name, validate_fn, dispatch_fn in ops:
        v_arms = paths.route_cases(validate_fn)
        d_arms = paths.route_cases(dispatch_fn)
        code_routes = [(0, None)] + [(route, enum) for c, route, enum in routes if c == code]
        _, base_dispatch, _ = paths.resolve(dispatch_fn)
        for route, enum in code_routes:
            rows += 1
            if route:
                validators = v_arms.get(enum, [validate_fn])
                dispatchers = d_arms.get(enum, [dispatch_fn])
                declared = route_flags.get((code, route), 0)
            else:
                validators = [n for e, names in v_arms.items() if route_value.get(e) == 0 for n in names] or [validate_fn]
                dispatchers = [n for e, names in d_arms.items() if route_value.get(e) == 0 for n in names] or [dispatch_fn]
                declared = base_flags.get(code, 0)
            allowed = mentioned = 0
            has_mask = False
            for validator in validators:
                a, m, hm = paths.resolve(validator)
                allowed |= a
                mentioned |= m
                has_mask |= hm
            for dispatcher in dispatchers:
                _, m, _ = paths.resolve(dispatcher)
                mentioned |= m
            mentioned |= base_dispatch | bridge_bits
            label = f"code {code:>2} route {route} {base_name}"
            if not has_mask:
                no_mask.append(f"  {label}: validator accepts every bit; only the declaration gates it")
            gap = allowed & ~declared
            if gap:
                mask_gaps.append(f"  {label}: validator allows {names_for(gap, flags)}, declaration omits it")
            dead = declared & ~mentioned
            if dead:
                unmentioned.append(f"  {label}: declares {names_for(dead, flags)}, nothing on the path mentions it")

    print(f"declaration rows: {len(base_flags)} base, {len(route_flags)} route; (code, route) pairs checked: {rows}")
    print(f"structural problems: {len(problems)}")
    for problem in problems:
        print(f"  {problem}")
    print(f"flag constants no row declares: {len(orphans)}")
    for name in orphans:
        print(f"  {name}")
    print(f"rows whose validator mask allows an undeclared bit: {len(mask_gaps)}")
    mask_gaps.sort()
    for line in mask_gaps:
        print(line)
    print(f"rows declaring a bit nothing on the path mentions: {len(unmentioned)}")
    unmentioned.sort()
    for line in unmentioned:
        print(line)
    print(f"rows whose validator has no allowed mask (informational): {len(no_mask)}")

    if problems or orphans or mask_gaps or unmentioned:
        return 1
    print("every op and route declares its flags, and every declared bit is used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
