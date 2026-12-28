#!/usr/bin/env python3
"""Check the ops.def buffer-slot declarations against the dispatcher paths.

ops.def declares, per opcode and per (opcode, route) pair, which buffer slots
exist and whether the pair reads or writes them. This script keeps that
declaration honest against the C++ that actually launches the operation:

* every active opcode and every route row has exactly one declaration, the
  tokens are `ro`, `rw`, or `-`, there are no trailing `-` tokens, and a row
  fits yuuka_op storage;
* the declared slot set equals the slots the row's dispatcher path touches
  through `op_ptr<T>(op, i)` or `op.buf[i]`;
* a slot declared `ro` is never taken as a mutable pointer, and a slot declared
  `rw` is taken as one at least once.

Scope and limitations:

* Only the dispatcher path is compared. Validators check spans through helpers
  and loops, so a slot a validator touches is not evidence about the pair's
  slot set; a shared validator that switches on `op.code` validates slots that
  other opcodes own.
* The call graph is resolved by name across backend/hip/bridge/*.cpp,
  backend/hip/bridge/*.h, and kernels/hip/**, with comments stripped. Same-named
  functions are unioned, which can only over-approximate what a path touches.
* `op.buf[i]` counts as a mutable touch: a dispatcher that passes the handle on
  may write through it, so the declaration stays conservative.
* A row whose dispatcher path indexes a slot with a non-literal expression
  cannot be checked statically; the script reports it and skips the comparison.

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

ROUTE_DEF_RE = re.compile(r"^\s*(YUUKA_ROUTE_[A-Z0-9_]+)\s*=\s*(\d+)", re.M)
FN_RE = re.compile(
    r"^(?:static\s+|inline\s+|constexpr\s+|template\s*<[^>]*>\s*)*"
    r"[A-Za-z_][A-Za-z0-9_:<>,\s\*&]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{)]*)\)\s*(?:const\s*)?\{",
    re.M,
)
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
ROUTE_CASE_RE = re.compile(
    r"case\s+(YUUKA_ROUTE_[A-Z0-9_]+)\s*:\s*return\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
PTR_RE = re.compile(r"op_ptr<\s*(const\s+)?[A-Za-z0-9_]+\s*>\s*\(\s*op\s*,\s*(\d+)\s*\)")
PTR_NONLIT_RE = re.compile(
    r"op_ptr<\s*(?:const\s+)?[A-Za-z0-9_]+\s*>\s*\(\s*op\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*[,)]"
)
BUF_RE = re.compile(r"\bop(?:->|\.)buf\s*\[\s*(\d+)\s*\]")
BUF_NONLIT_RE = re.compile(r"\bop(?:->|\.)buf\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]")
OP_DESC_RE = re.compile(
    r'YUUKA_OP_DESC\((\d+),\s*[^,]+,\s*[^,]+,\s*"([^"]*)",\s*([A-Za-z0-9_]+),\s*([A-Za-z0-9_]+),'
)
ROUTE_OP_RE = re.compile(
    r'YUUKA_ROUTE_OP\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*([A-Za-z0-9_]+),\s*"([^"]*)"'
)
OP_SLOTS_RE = re.compile(r'YUUKA_OP_SLOTS\((\d+),\s*"([^"]*)"\)')
ROUTE_SLOTS_RE = re.compile(
    r'YUUKA_ROUTE_SLOTS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*"([^"]*)"\)'
)

SLOT_CAP = 16  # YUUKA_OP_BUF_SLOTS


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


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
    """Resolves the read-only and mutable slot touches of a function path."""

    def __init__(self, bodies: dict[str, list[str]]):
        self.bodies = bodies
        self.local: dict[str, tuple[set[int], set[int], bool]] = {}

    def local_sets(self, name: str) -> tuple[set[int], set[int], bool]:
        if name in self.local:
            return self.local[name]
        const: set[int] = set()
        mut: set[int] = set()
        nonliteral = False
        for body in self.bodies[name]:
            for match in PTR_RE.finditer(body):
                if match.group(1):
                    const.add(int(match.group(2)))
                else:
                    mut.add(int(match.group(2)))
            for match in BUF_RE.finditer(body):
                mut.add(int(match.group(1)))
            if PTR_NONLIT_RE.search(body) or BUF_NONLIT_RE.search(body):
                nonliteral = True
        self.local[name] = (const, mut, nonliteral)
        return self.local[name]

    def resolve(self, name: str, seen: set[str] | None = None) -> tuple[set[int], set[int], bool]:
        seen = seen if seen is not None else set()
        if name in seen or name not in self.bodies:
            return set(), set(), False
        seen.add(name)
        const, mut, nonliteral = self.local_sets(name)
        const, mut = set(const), set(mut)
        for body in self.bodies[name]:
            for callee in set(CALL_RE.findall(body)):
                if callee in self.bodies and callee != name:
                    c, m, nl = self.resolve(callee, seen)
                    const |= c
                    mut |= m
                    nonliteral |= nl
        return const, mut, nonliteral

    def route_cases(self, name: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = collections.defaultdict(list)
        for body in self.bodies.get(name, []):
            for route, callee in ROUTE_CASE_RE.findall(body):
                out[route].append(callee)
        return out


def parse_declarations():
    ops: list[tuple[int, str, str, str]] = []
    routes: list[tuple[int, int, str]] = []
    base_slots: dict[int, list[str]] = {}
    route_slots: dict[tuple[int, int], list[str]] = {}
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
        match = OP_SLOTS_RE.match(line)
        if match:
            code = int(match.group(1))
            tokens = match.group(2).split(";") if match.group(2) else []
            problems.extend(check_tokens(tokens, f"ops.def:{lineno}: op {code}"))
            if code in base_slots:
                problems.append(f"ops.def:{lineno}: duplicate slot declaration for op {code}")
            base_slots[code] = tokens
            continue
        match = ROUTE_SLOTS_RE.match(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            tokens = match.group(3).split(";") if match.group(3) else []
            problems.extend(check_tokens(tokens, f"ops.def:{lineno}: route {key}"))
            if key in route_slots:
                problems.append(f"ops.def:{lineno}: duplicate slot declaration for {key}")
            route_slots[key] = tokens
    return ops, routes, base_slots, route_slots, problems


def check_tokens(tokens: list[str], label: str) -> list[str]:
    problems = []
    for token in tokens:
        if token not in ("ro", "rw", "-"):
            problems.append(f"{label} has bad slot token {token!r}")
    if len(tokens) > SLOT_CAP:
        problems.append(f"{label} declares {len(tokens)} slots, maximum is {SLOT_CAP}")
    if tokens and tokens[-1] == "-":
        problems.append(f"{label} ends with an unused slot; drop trailing '-' tokens")
    return problems


def masks(tokens: list[str]) -> tuple[int, int]:
    ro = rw = 0
    for index, token in enumerate(tokens):
        if token == "ro":
            ro |= 1 << index
        elif token == "rw":
            rw |= 1 << index
    return ro, rw


def describe(bits: int) -> str:
    return ", ".join(str(i) for i in range(SLOT_CAP) if bits >> i & 1) or "-"


def main() -> int:
    route_value = read_route_values()
    paths = Paths(function_bodies())
    ops, routes, base_slots, route_slots, problems = parse_declarations()

    active = {code for code, _base, _validate, _dispatch in ops}
    route_keys = {(code, route) for code, route, _enum in routes}
    for code in sorted(active - set(base_slots)):
        problems.append(f"op {code} has no YUUKA_OP_SLOTS row")
    for code in sorted(set(base_slots) - active):
        problems.append(f"YUUKA_OP_SLOTS row for inactive op {code}")
    for key in sorted(route_keys - set(route_slots)):
        problems.append(f"route {key} has no YUUKA_ROUTE_SLOTS row")
    for key in sorted(set(route_slots) - route_keys):
        problems.append(f"YUUKA_ROUTE_SLOTS row {key} has no YUUKA_ROUTE_OP row")

    set_gaps: list[str] = []
    access_gaps: list[str] = []
    skipped: list[str] = []
    rows = 0
    for code, base_name, validate_fn, dispatch_fn in ops:
        d_arms = paths.route_cases(dispatch_fn)
        for route, enum in [(0, None)] + [(r, e) for c, r, e in routes if c == code]:
            rows += 1
            if route:
                dispatchers = d_arms.get(enum, [dispatch_fn])
                tokens = route_slots.get((code, route), [])
            else:
                dispatchers = [
                    n for e, names in d_arms.items() if route_value.get(e) == 0 for n in names
                ] or [dispatch_fn]
                tokens = base_slots.get(code, [])
            const: set[int] = set()
            mut: set[int] = set()
            nonliteral = False
            for dispatcher in dispatchers:
                c, m, nl = paths.resolve(dispatcher)
                const |= c
                mut |= m
                nonliteral |= nl
            label = f"code {code:>2} route {route} {base_name}"
            if nonliteral:
                skipped.append(f"  {label}: dispatcher path indexes a slot with a non-literal expression")
                continue
            ro, rw = masks(tokens)
            touched = 0
            for slot in const | mut:
                touched |= 1 << slot
            declared = ro | rw
            if declared != touched:
                missing = touched & ~declared
                extra = declared & ~touched
                parts = []
                if missing:
                    parts.append(f"dispatcher touches undeclared slot(s) {describe(missing)}")
                if extra:
                    parts.append(f"declares untouched slot(s) {describe(extra)}")
                set_gaps.append(f"  {label}: " + "; ".join(parts))
            written = 0
            for slot in mut:
                written |= 1 << slot
            bad_ro = ro & written
            if bad_ro:
                access_gaps.append(
                    f"  {label}: declares read-only slot(s) {describe(bad_ro)} the path takes mutable"
                )
            bad_rw = rw & ~written
            if bad_rw:
                access_gaps.append(
                    f"  {label}: declares written slot(s) {describe(bad_rw)} the path never takes mutable"
                )

    print(f"declaration rows: {len(base_slots)} base, {len(route_slots)} route; (code, route) pairs checked: {rows}")
    print(f"structural problems: {len(problems)}")
    for problem in problems:
        print(f"  {problem}")
    print(f"rows whose declared slot set differs from the dispatcher path: {len(set_gaps)}")
    for line in sorted(set_gaps):
        print(line)
    print(f"rows whose declared access mode contradicts the dispatcher path: {len(access_gaps)}")
    for line in sorted(access_gaps):
        print(line)
    print(f"rows skipped for a non-literal slot index: {len(skipped)}")
    for line in sorted(skipped):
        print(line)

    if problems or set_gaps or access_gaps:
        return 1
    print("every op and route declares the slots its dispatcher touches, with the right access mode")
    return 0


if __name__ == "__main__":
    sys.exit(main())
