#!/usr/bin/env python3
"""Check the ops.def per-field encoding attributes against the validator guards.

ops.def may declare min, max, sentinel, and required attributes for the fields
of a row, and yuuka_plan_add applies them after the validator ran. This script
keeps that declaration honest against the C++ that validates the operation: a
field whose validator already rejects a value must carry an attribute that
rejects the same value, so a validator that stops checking it can no longer
accept what it used to reject.

The derived bounds are read from the validator chain that serves each row:

* a top-level `if` whose block starts with a `fail()` call, reached through
  unconditional call sites from the row's own route arm, contributes its
  standalone disjuncts;
* a standalone `field == 0` disjunct derives min=1, and a standalone
  `field > INT32_MAX` disjunct derives max=2147483647;
* a bound conjoined with another condition, or one inside a branch, constrains
  one shape rather than the field, so it is not derived.

A derived bound counts as declared when the row's attributes reject the value
the validator rejects, which lets a sentinel plus required stand in for min=1.

Scope and limitations:

* Only n[] and u[] fields are derived. An f[] bound needs a numeric range no
  integer comparison in the validators expresses, so it stays hand-written.
* The call graph is resolved by name across backend/hip/bridge/*.cpp through
  scripts/bridge_paths.py, with comments stripped and paths scoped to one op
  code. Only functions that take the op record are followed, and only call
  sites at the top level of a body, so a helper reached from one branch is not
  treated as a contract for the whole row.
* The script reports a declared attribute that no derived guard justifies as
  informational output. Hand-written attributes that tighten the contract on
  purpose are legitimate, so that list does not fail the gate.

Exit status is 1 when a derived bound is not declared.
"""

from __future__ import annotations

import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge_paths  # noqa: E402

BRIDGE = bridge_paths.BRIDGE
OPS_DEF = os.path.join(BRIDGE, "ops.def")

INT32_MAX = 2**31 - 1
MAX_CHAIN_DEPTH = 4

OP_DESC_RE = re.compile(r'YUUKA_OP_DESC\((\d+),\s*[^,]+,\s*[^,]+,\s*"[^"]*",\s*([A-Za-z0-9_]+),')
ROUTE_OP_RE = re.compile(r"YUUKA_ROUTE_OP\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*([A-Za-z0-9_]+),")
OP_FIELDS_RE = re.compile(r'YUUKA_OP_FIELDS\((\d+),\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)"\)')
ROUTE_FIELDS_RE = re.compile(
    r'YUUKA_ROUTE_FIELDS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*'
    r'"([^"]*)",\s*"([^"]*)",\s*"([^"]*)"\)'
)
OP_ATTRS_RE = re.compile(r'YUUKA_OP_FIELD_ATTRS\((\d+),\s*"([^"]*)"\)')
ROUTE_ATTRS_RE = re.compile(
    r'YUUKA_ROUTE_FIELD_ATTRS\((\d+),\s*(\d+),\s*[A-Za-z0-9_]+,\s*[A-Za-z0-9_]+,\s*"([^"]*)"\)'
)

BIND_RE = re.compile(
    r"(?:const\s+)?(?:uint64_t|uint32_t|int64_t|int)\s+(\w+)\s*=\s*"
    r"op(?:->|\.)([nuf])\s*\[\s*(\d+)\s*\]\s*;"
)
IF_RE = re.compile(r"if\s*\(([^;{}]*?)\)\s*\{", re.S)
CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
TERM_RE = re.compile(r"^(?:(\w+)\s*==\s*0|(\w+)\s*>\s*INT32_MAX)$")
FAIL_RE = re.compile(r"\s*(?:return\s+)?fail\s*\(")

BLOCKS = ("n", "u", "f")


def parse_ops_def() -> tuple[dict, dict, dict, dict]:
    """Return (validate fn per code, route enums, field rows, attribute rows)."""
    validate_fn: dict[int, str] = {}
    route_enums: dict[tuple[int, int], str] = {}
    fields: dict[tuple[int, int], dict[str, list[str]]] = {}
    attrs: dict[tuple[int, int], dict[str, dict[str, object]]] = {}

    def spec_names(*specs: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {block: [] for block in BLOCKS}
        for block, spec in zip(BLOCKS, specs):
            out[block] = [item.split(":")[0] for item in spec.split(";") if item]
        return out

    for line in open(OPS_DEF):
        line = line.strip()
        match = OP_DESC_RE.match(line)
        if match:
            validate_fn[int(match.group(1))] = match.group(2)
            continue
        match = ROUTE_OP_RE.match(line)
        if match:
            route_enums[(int(match.group(1)), int(match.group(2)))] = match.group(3)
            continue
        match = OP_FIELDS_RE.match(line)
        if match:
            fields[(int(match.group(1)), 0)] = spec_names(
                match.group(2), match.group(3), match.group(4)
            )
            continue
        match = ROUTE_FIELDS_RE.match(line)
        if match:
            fields[(int(match.group(1)), int(match.group(2)))] = spec_names(
                match.group(3), match.group(4), match.group(5)
            )
            continue
        match = OP_ATTRS_RE.match(line)
        if match:
            key = (int(match.group(1)), 0)
            attrs.setdefault(key, {}).update(parse_attr_spec(match.group(2), fields.get(key)))
            continue
        match = ROUTE_ATTRS_RE.match(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            attrs.setdefault(key, {}).update(parse_attr_spec(match.group(3), fields.get(key)))
            continue
    return validate_fn, route_enums, fields, attrs


def parse_attr_spec(spec: str, row: dict[str, list[str]] | None) -> dict[str, dict[str, object]]:
    """Parse one attribute spec into {field: {key: value}}."""
    out: dict[str, dict[str, object]] = {}
    for entry in spec.split(";"):
        if not entry:
            continue
        name, _, raw = entry.partition(":")
        parsed: dict[str, object] = {}
        for token in raw.split("|"):
            if token == "required":
                parsed["required"] = True
                continue
            key, _, value = token.partition("=")
            parsed[key] = float(value) if _is_float_field(name, row) else int(value)
        out[name] = parsed
    return out


def _is_float_field(name: str, row: dict[str, list[str]] | None) -> bool:
    return row is not None and name in row["f"]


def standalone_terms(condition: str) -> list[tuple[str, str]]:
    """Return [(local name, derived kind)] for the bare field bounds in a guard.

    One guard can carry both bounds of a field, so a name may appear twice.
    """
    terms: list[str] = []
    depth = 0
    current = ""
    index = 0
    while index < len(condition):
        char = condition[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if depth == 0 and condition.startswith("||", index):
            terms.append(current)
            current = ""
            index += 2
            continue
        current += char
        index += 1
    terms.append(current)

    out: list[tuple[str, str]] = []
    for term in terms:
        stripped = " ".join(term.split()).strip()
        while stripped.startswith("(") and stripped.endswith(")"):
            stripped = stripped[1:-1].strip()
        match = TERM_RE.match(stripped)
        if match:
            name = match.group(1) or match.group(2)
            out.append((name, "min" if match.group(1) else "max"))
    return out


def direct_callees(body: str) -> set[str]:
    """Return the callees called from the top level of a function body."""
    out: set[str] = set()
    for match in CALL_RE.finditer(body):
        depth = body.count("{", 0, match.start()) - body.count("}", 0, match.start())
        if depth == 1:
            out.add(match.group(1))
    return out


def validator_chain(
    bodies: dict[str, list[str]],
    validate_fn: dict[int, str],
    route_enums: dict[tuple[int, int], str],
    code: int,
    route: int,
) -> list[tuple[str, str]]:
    """Return [(function, body)] serving one row, following unconditional calls."""
    base = validate_fn.get(code)
    if base is None or base not in bodies:
        return []
    code_enum = bridge_paths.opcode_enums().get(code)
    arms = bridge_paths.route_cases(bodies, base)
    if arms:
        enum = route_enums.get((code, route), "YUUKA_ROUTE_DEFAULT" if route == 0 else None)
        if enum is None or enum not in arms:
            return []
        roots = list(arms[enum])
    else:
        roots = [base]

    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    frontier = roots
    depth = MAX_CHAIN_DEPTH
    while frontier and depth > 0:
        nxt: list[str] = []
        for fn in frontier:
            if fn in seen or fn not in bodies:
                continue
            seen.add(fn)
            body = bridge_paths.effective_body(bodies[fn][0], code_enum)
            out.append((fn, body))
            nxt.extend(callee for callee in direct_callees(body) if callee not in seen)
        frontier = nxt
        depth -= 1
    return out


def derived_bounds(
    bodies: dict[str, list[str]],
    validate_fn: dict[int, str],
    route_enums: dict[tuple[int, int], str],
    fields: dict[tuple[int, int], dict[str, list[str]]],
) -> dict[tuple[int, int, str], dict[str, str]]:
    """Return {(code, route, field): {kind: evidence}} for every derived bound."""
    derived: dict[tuple[int, int, str], dict[str, str]] = collections.defaultdict(dict)
    for (code, route), schema in sorted(fields.items()):
        for fn, body in validator_chain(bodies, validate_fn, route_enums, code, route):
            bindings = {name: (block, int(index)) for name, block, index in BIND_RE.findall(body)}
            if not bindings:
                continue
            for match in IF_RE.finditer(body):
                depth = body.count("{", 0, match.start()) - body.count("}", 0, match.start())
                if depth != 1:
                    continue
                if not FAIL_RE.match(body[match.end() :]):
                    continue
                condition = " ".join(match.group(1).split())
                for name, kind in standalone_terms(condition):
                    bound = bindings.get(name)
                    if bound is None:
                        continue
                    block, index = bound
                    if block == "f" or index >= len(schema[block]):
                        continue
                    field = schema[block][index]
                    derived[(code, route, field)].setdefault(
                        kind, f"{fn}: {condition[:120]}"
                    )
    return derived


def rejects(attrs: dict[str, object] | None, value: int) -> bool:
    """Report whether the declared attributes reject a value."""
    if not attrs:
        return False
    sentinel = attrs.get("sentinel")
    if sentinel is not None and value == sentinel:
        return bool(attrs.get("required"))
    if "min" in attrs and value < attrs["min"]:
        return True
    if "max" in attrs and value > attrs["max"]:
        return True
    return False


def main() -> int:
    validate_fn, route_enums, fields, attrs = parse_ops_def()
    sources = [path for path in bridge_paths.bridge_sources() if path.endswith(".cpp")]
    bodies = bridge_paths.function_bodies(sources, require_op_param=True)
    derived = derived_bounds(bodies, validate_fn, route_enums, fields)

    violating = {"min": 0, "max": INT32_MAX + 1}
    gaps: list[str] = []
    for (code, route, field), kinds in sorted(derived.items()):
        declared = attrs.get((code, route), {}).get(field)
        for kind, evidence in sorted(kinds.items()):
            if not rejects(declared, violating[kind]):
                gaps.append(
                    f"  code {code} route {route} field {field}: the validator rejects "
                    f"{violating[kind]} ({evidence}) but the row declares no attribute "
                    f"that rejects it"
                )

    unjustified: list[str] = []
    for (code, route), row in sorted(attrs.items()):
        for field, declared in sorted(row.items()):
            kinds = derived.get((code, route, field), {})
            for key in sorted(declared):
                if key in ("min", "max") and key in kinds:
                    continue
                unjustified.append(
                    f"  code {code} route {route} field {field}: {key} is hand-written"
                )

    print(f"rows scanned: {len(fields)}  attribute rows: {len(attrs)}  "
          f"derived bounds: {sum(len(k) for k in derived.values())}")
    print(f"derived bounds the schema does not declare: {len(gaps)}")
    for line in gaps:
        print(line)
    print(f"declared attributes no derived guard justifies (informational): "
          f"{len(unjustified)}")
    for line in unjustified:
        print(line)
    return 1 if gaps else 0


if __name__ == "__main__":
    raise SystemExit(main())
