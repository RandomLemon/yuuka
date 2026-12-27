#!/usr/bin/env python3
"""Report op parameter slots a dispatcher reads that its validator never reads.

Every opcode in backend/hip/bridge/ops.def names one validator and one
dispatcher. The C++ validators are the authority for pointer, offset, span,
alignment, and writability, so a parameter slot a dispatcher passes to a kernel
and no validator ever reads is a hole: the kernel consumes a value nothing
checked. This script pairs the two functions through ops.def and reports, per
opcode, every n[], u[], and f[] slot that gap covers.

Scope and limitations:

* Only n[], u[], and f[] are compared. Buffer slots, offsets, flags, and route
  are validated through shared span helpers, so a slot-set diff on those would
  be noise.
* The call graph is resolved by name inside backend/hip/bridge/*.cpp plus
  bridge_internal.h, quant_traits.h, and yuuka_types.h. Same-named overloads are
  unioned, which can only over-approximate what a validator reads.
* A read through an alias of the op record is not detected; the bridge does not
  use one today.
* It reports reads, not whether the value a validator reads is actually
  constrained. A validator that reads a slot and ignores its value still passes.

Exit status is 1 when any opcode has a gap.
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

FN_RE = re.compile(
    r"^(?:static\s+)?(?:yuuka_status|void|int|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
    re.M,
)
READ_RE = re.compile(r"\bop(?:->|\.)([nuf])\s*\[\s*(\d+)\s*\]")
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
OP_DESC_RE = re.compile(
    r'YUUKA_OP_DESC\((\d+),\s*[^,]+,\s*[^,]+,\s*"[^"]*",\s*([A-Za-z0-9_]+),\s*([A-Za-z0-9_]+),'
)


def function_bodies() -> dict[str, list[str]]:
    bodies: dict[str, list[str]] = collections.defaultdict(list)
    for name in SOURCES:
        path = os.path.join(BRIDGE, name)
        if not os.path.exists(path):
            continue
        text = open(path, errors="replace").read()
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
    if unresolved or gaps:
        return 1
    print("every dispatcher-read parameter slot is read by its validator")
    return 0


if __name__ == "__main__":
    sys.exit(main())
