#!/usr/bin/env python3
"""Generate op metadata from backend/hip/bridge/ops.def.

ops.def is the single source for opcode numbers, C enum bindings, Go Op*/Route*
constant bindings, base short names, base buffer roles, per-route name/role
overrides, and per-op parameter field schemas. C++ consumes the descriptor
tables through bridge_schema_asserts.cpp, while this script emits the pure-Go operator
metadata package (backend/hip/opinfo/opinfo_gen.go), the generated typed op
specs (backend/hip/op_spec_gen.go), the C enum bindings with compile-time
parity assertions (backend/hip/opinfo_cgo_gen.go), and the native schema
descriptor header (backend/hip/bridge/op_schema_gen.h).

Usage:
    python3 scripts/gen_opinfo.py          # write generated files
    python3 scripts/gen_opinfo.py --check  # fail if generated files are stale
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEF_PATH = ROOT / "backend" / "hip" / "bridge" / "ops.def"
OPINFO_OUT_PATH = ROOT / "backend" / "hip" / "opinfo" / "opinfo_gen.go"
SPEC_OUT_PATH = ROOT / "backend" / "hip" / "op_spec_gen.go"
CGO_OUT_PATH = ROOT / "backend" / "hip" / "opinfo_cgo_gen.go"
CXX_OUT_PATH = ROOT / "backend" / "hip" / "bridge" / "op_schema_gen.h"

ROLE_GO = {
    "none": "RoleUnused",
    "weight": "RoleWeight",
    "activation": "RoleActivation",
    "accumulator": "RoleAccumulator",
    "output": "RoleOutput",
    "state": "RoleState",
    "pool": "RolePool",
    "table": "RoleTable",
    "scratch": "RoleScratch",
    "control": "RoleControl",
}

FIELD_GO = {
    "u64": "OpFieldTypeU64",
    "u32": "OpFieldTypeU32",
    "f32": "OpFieldTypeF32",
    "dtype": "OpFieldTypeDType",
    "bool": "OpFieldTypeBool",
}

FIELD_CAP = {"n": 6, "u": 4, "f": 4}

SLOT_TOKENS = {"ro", "rw", "-"}
SLOT_CAP = 16  # YUUKA_OP_BUF_SLOTS

ATTR_NUMERIC = ("min", "max", "sentinel")
ATTR_FLAGS = ("required",)
ATTR_BLOCKS = ("n", "u", "f")
ATTR_BLOCK_INDEX = {"n": 0, "u": 1, "f": 2}
ATTR_FLAG_BITS = {"min": 1, "max": 2, "sentinel": 4, "required": 8}
UINT64_MAX = (1 << 64) - 1
UINT32_MAX = (1 << 32) - 1


def parse_slot_spec(path: Path, lineno: int, spec: str, label: str) -> list[str]:
    if spec == "":
        return []
    tokens = spec.split(";")
    for token in tokens:
        if token not in SLOT_TOKENS:
            raise SystemExit(f"{path}:{lineno}: {label} bad slot token {token!r}")
    if len(tokens) > SLOT_CAP:
        raise SystemExit(f"{path}:{lineno}: {label} declares {len(tokens)} slots, maximum is {SLOT_CAP}")
    if tokens[-1] == "-":
        raise SystemExit(f"{path}:{lineno}: {label} ends with an unused slot; drop trailing '-' tokens")
    return tokens


def slot_masks(tokens: list[str]) -> tuple[int, int]:
    ro = rw = 0
    for index, token in enumerate(tokens):
        if token == "ro":
            ro |= 1 << index
        elif token == "rw":
            rw |= 1 << index
    return ro, rw


FLAG_PREFIX = "YUUKA_OP_FLAG_"
FLAG_DEF_RE = re.compile(r"#define\s+(YUUKA_OP_FLAG_[A-Z0-9_]+)\s+(0x[0-9a-fA-F]+|\d+)u?")


def known_flags() -> dict[str, int]:
    """Return the YUUKA_OP_FLAG_* constants yuuka_types.h defines."""
    text = (DEF_PATH.parent / "yuuka_types.h").read_text(encoding="utf-8")
    return {m.group(1): int(m.group(2), 0) for m in FLAG_DEF_RE.finditer(text)}


ROUTE_DEF_RE = re.compile(r"^\s*(YUUKA_ROUTE_[A-Z0-9_]+)\s*=\s*(\d+)", re.M)


def route_values() -> dict[str, int]:
    """Return the YUUKA_ROUTE_* enum values yuuka_hip.h declares."""
    text = (DEF_PATH.parent / "yuuka_hip.h").read_text(encoding="utf-8")
    return {m.group(1): int(m.group(2)) for m in ROUTE_DEF_RE.finditer(text)}


def parse_flag_spec(path: Path, lineno: int, spec: str, label: str, known: dict[str, int]) -> list[str]:
    if spec == "":
        return []
    names: list[str] = []
    for item in spec.split("|"):
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", item):
            raise SystemExit(f"{path}:{lineno}: {label} bad flag descriptor {item!r}")
        if FLAG_PREFIX + item not in known:
            raise SystemExit(f"{path}:{lineno}: {label} declares unknown flag {item!r}")
        if item in names:
            raise SystemExit(f"{path}:{lineno}: {label} repeats flag {item!r}")
        names.append(item)
    return names


def split_args(body: str) -> list[str]:
    # Fields are simple tokens or quoted strings with no embedded commas.
    return [part.strip() for part in body.split(",")]


def unquote(path: Path, lineno: int, value: str, label: str) -> str:
    if not (value.startswith('"') and value.endswith('"')):
        raise SystemExit(f"{path}:{lineno}: {label} must be a quoted string")
    return value[1:-1]


def parse_spec(path: Path, lineno: int, spec: str, slot: str, code: int) -> list[tuple[str, str]]:
    if spec == "":
        return []
    fields: list[tuple[str, str]] = []
    for item in spec.split(";"):
        name, sep, typ = item.partition(":")
        if sep != ":" or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or typ not in FIELD_GO:
            raise SystemExit(
                f"{path}:{lineno}: op {code} bad {slot} field descriptor {item!r}"
            )
        fields.append((name, typ))
    if len(fields) > FIELD_CAP[slot]:
        raise SystemExit(
            f"{path}:{lineno}: op {code} {slot} schema has {len(fields)} fields, "
            f"maximum is {FIELD_CAP[slot]}"
        )
    return fields


def parse_attr_spec(path: Path, lineno: int, spec: str, label: str) -> list[tuple[str, dict[str, str]]]:
    """Parse one ATTR_SPEC into [(field name, {attribute: value})] entries."""
    if spec == "":
        raise SystemExit(f"{path}:{lineno}: {label} declares no attributes")
    entries: list[tuple[str, dict[str, str]]] = []
    for item in spec.split(";"):
        name, sep, attrs = item.partition(":")
        if sep != ":" or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise SystemExit(f"{path}:{lineno}: {label} bad attribute entry {item!r}")
        if not attrs:
            raise SystemExit(f"{path}:{lineno}: {label} field {name} declares no attributes")
        parsed: dict[str, str] = {}
        for token in attrs.split("|"):
            if token in ATTR_FLAGS:
                key = token
                if key in parsed:
                    raise SystemExit(f"{path}:{lineno}: {label} field {name} repeats {key}")
                parsed[key] = "1"
                continue
            key, sep2, value = token.partition("=")
            if sep2 != "=" or key not in ATTR_NUMERIC:
                raise SystemExit(
                    f"{path}:{lineno}: {label} field {name} has unknown attribute {token!r}"
                )
            if key in parsed:
                raise SystemExit(f"{path}:{lineno}: {label} field {name} repeats {key}")
            if not value:
                raise SystemExit(f"{path}:{lineno}: {label} field {name} attribute {key} has no value")
            parsed[key] = value
        entries.append((name, parsed))
    return entries


def resolve_field_attrs(
    path: Path,
    op_fields: dict[int, tuple[list[tuple[str, str]], ...]],
    route_fields: dict[tuple[int, int], tuple[str, str, tuple[list[tuple[str, str]], ...]]],
    op_attrs: dict[int, list[tuple[str, dict[str, str]]]],
    route_attrs: dict[tuple[int, int], list[tuple[str, dict[str, str]]]],
) -> list[tuple[int, int, str, int, str, dict[str, object]]]:
    """Resolve every attribute row against the field schema it names.

    Returns [(code, route, block, index, name, attrs)] in row order, with the
    numeric attributes parsed into the domain of their block.
    """
    resolved: list[tuple[int, int, str, int, str, dict[str, object]]] = []
    rows: list[tuple[int, int, str, tuple[list[tuple[str, str]], ...], list[tuple[str, dict[str, str]]]]] = []
    for num, entries in sorted(op_attrs.items()):
        if num not in op_fields:
            raise SystemExit(f"{path}: attribute row for op {num} has no field schema")
        rows.append((num, 0, f"op {num}", op_fields[num], entries))
    for (code, route), entries in sorted(route_attrs.items()):
        if (code, route) not in route_fields:
            raise SystemExit(f"{path}: attribute row for route {code}/{route} has no field schema")
        rows.append((code, route, f"route {code}/{route}", route_fields[(code, route)][2], entries))
    for code, route, label, fields, entries in rows:
        seen: set[str] = set()
        for name, attrs in entries:
            if name in seen:
                raise SystemExit(f"{path}: {label} declares attributes for {name} twice")
            seen.add(name)
            located: tuple[str, int] | None = None
            for block in ATTR_BLOCKS:
                for index, (field_name, _typ) in enumerate(fields[ATTR_BLOCK_INDEX[block]]):
                    if field_name == name:
                        located = (block, index)
                        break
                if located is not None:
                    break
            if located is None:
                declared = ", ".join(
                    field_name
                    for block in ATTR_BLOCKS
                    for field_name, _typ in fields[ATTR_BLOCK_INDEX[block]]
                )
                raise SystemExit(
                    f"{path}: {label} declares attributes for {name}, which its schema does not "
                    f"declare (declared: {declared})"
                )
            block, index = located
            if "required" in attrs and "sentinel" not in attrs:
                raise SystemExit(
                    f"{path}: {label} field {name} is required but declares no sentinel value"
                )
            parsed: dict[str, object] = {}
            for key in ATTR_NUMERIC:
                if key not in attrs:
                    continue
                raw = attrs[key]
                if block == "f":
                    try:
                        parsed[key] = float(raw)
                    except ValueError as exc:
                        raise SystemExit(
                            f"{path}: {label} field {name} attribute {key}={raw!r} is not a float"
                        ) from exc
                    if not math.isfinite(parsed[key]):
                        raise SystemExit(
                            f"{path}: {label} field {name} attribute {key}={raw!r} must be finite"
                        )
                else:
                    if not re.fullmatch(r"[0-9]+", raw):
                        raise SystemExit(
                            f"{path}: {label} field {name} attribute {key}={raw!r} is not an unsigned integer"
                        )
                    value = int(raw)
                    limit = UINT64_MAX if block == "n" else UINT32_MAX
                    if value > limit:
                        raise SystemExit(
                            f"{path}: {label} field {name} attribute {key}={raw} does not fit {block}[]"
                        )
                    parsed[key] = value
            if "min" in parsed and "max" in parsed and parsed["min"] > parsed["max"]:
                raise SystemExit(f"{path}: {label} field {name} declares min above max")
            if "required" in attrs:
                parsed["required"] = True
            resolved.append((code, route, block, index, name, parsed))
    return resolved


def parse_def(path: Path):
    holes: dict[int, None] = {}
    op_rows: list[list[str]] = []
    routes_const: list[tuple[str, str]] = []
    routes_op: list[list[str]] = []
    op_fields: dict[int, tuple[list[tuple[str, str]], ...]] = {}
    route_fields: dict[tuple[int, int], tuple[str, str, tuple[list[tuple[str, str]], ...]]] = {}
    known = known_flags()
    op_flags: dict[int, list[str]] = {}
    route_flags: dict[tuple[int, int], tuple[str, str, list[str]]] = {}
    op_slots: dict[int, list[str]] = {}
    route_slots: dict[tuple[int, int], tuple[str, str, list[str]]] = {}
    op_attrs: dict[int, list[tuple[str, dict[str, str]]]] = {}
    route_attrs: dict[tuple[int, int], list[tuple[str, dict[str, str]]]] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        m = re.match(r"^([A-Z_]+)\((.*)\)$", line)
        if not m:
            raise SystemExit(f"{path}:{lineno}: malformed line {line!r}")
        macro, body = m.group(1), m.group(2)
        args = split_args(body)
        try:
            if macro == "YUUKA_OP_HOLE":
                if len(args) != 1:
                    raise ValueError("expected 1 field")
                num = int(args[0])
                holes[num] = None
            elif macro == "YUUKA_OP_DESC":
                if len(args) != 10:
                    raise ValueError(f"expected 10 fields, got {len(args)}")
                num = int(args[0])
                base_name = args[3]
                if not (base_name.startswith('"') and base_name.endswith('"')):
                    raise ValueError("base name must be a quoted string")
                base_name = base_name[1:-1]
                for role in args[7:10]:
                    if role not in ROLE_GO:
                        raise ValueError(f"unknown role token {role!r}")
                op_rows.append([str(num), args[1], args[2], base_name, args[4], args[5], args[6], *args[7:10]])
            elif macro == "YUUKA_ROUTE_CONST":
                if len(args) != 2:
                    raise ValueError("expected 2 fields")
                if not re.fullmatch(r"YUUKA_ROUTE_[A-Z0-9_]+", args[0]) or not re.fullmatch(r"Route[A-Za-z0-9]+", args[1]):
                    raise ValueError(f"bad route constant names {args}")
                routes_const.append((args[0], args[1]))
            elif macro == "YUUKA_ROUTE_OP":
                if len(args) != 8:
                    raise ValueError(f"expected 8 fields, got {len(args)}")
                code_num, route_num = int(args[0]), int(args[1])
                short_name = args[4]
                if not (short_name.startswith('"') and short_name.endswith('"')):
                    raise ValueError("short name must be a quoted string")
                for role in args[5:7]:
                    if role not in ROLE_GO:
                        raise ValueError(f"unknown role token {role!r}")
                routes_op.append([str(code_num), str(route_num), args[2], args[3], short_name[1:-1], *args[5:]])
            elif macro == "YUUKA_OP_FIELD_ATTRS":
                if len(args) != 2:
                    raise ValueError(f"expected 2 fields, got {len(args)}")
                num = int(args[0])
                spec = unquote(path, lineno, args[1], f"op {num} attribute spec")
                if num in op_attrs:
                    raise ValueError(f"duplicate attribute row for op {num}")
                op_attrs[num] = parse_attr_spec(path, lineno, spec, f"op {num}")
            elif macro == "YUUKA_ROUTE_FIELD_ATTRS":
                if len(args) != 5:
                    raise ValueError(f"expected 5 fields, got {len(args)}")
                code_num, route_num = int(args[0]), int(args[1])
                key = (code_num, route_num)
                spec = unquote(path, lineno, args[4], f"route {code_num}/{route_num} attribute spec")
                if key in route_attrs:
                    raise ValueError(f"duplicate attribute row for {key}")
                route_attrs[key] = parse_attr_spec(
                    path, lineno, spec, f"route {code_num}/{route_num}"
                )
            elif macro == "YUUKA_OP_FIELDS":
                if len(args) != 4:
                    raise ValueError(f"expected 4 fields, got {len(args)}")
                num = int(args[0])
                specs = [unquote(path, lineno, args[i], f"op {num} field spec") for i in (1, 2, 3)]
                if num in op_fields:
                    raise ValueError(f"duplicate field schema for op {num}")
                op_fields[num] = tuple(
                    parse_spec(path, lineno, specs[i], slot, num) for i, slot in enumerate(("n", "u", "f"))
                )
            elif macro == "YUUKA_OP_FLAGS":
                if len(args) != 2:
                    raise ValueError(f"expected 2 fields, got {len(args)}")
                num = int(args[0])
                spec = unquote(path, lineno, args[1], f"op {num} flag spec")
                if num in op_flags:
                    raise ValueError(f"duplicate flag declaration for op {num}")
                op_flags[num] = parse_flag_spec(path, lineno, spec, f"op {num}", known)
            elif macro == "YUUKA_ROUTE_FLAGS":
                if len(args) != 5:
                    raise ValueError(f"expected 5 fields, got {len(args)}")
                code_num, route_num = int(args[0]), int(args[1])
                c_code, c_route = args[2], args[3]
                spec = unquote(path, lineno, args[4], f"route {code_num}/{route_num} flag spec")
                key = (code_num, route_num)
                if key in route_flags:
                    raise ValueError(f"duplicate flag declaration for {key}")
                route_flags[key] = (
                    c_code,
                    c_route,
                    parse_flag_spec(path, lineno, spec, f"route {code_num}/{route_num}", known),
                )
            elif macro == "YUUKA_OP_SLOTS":
                if len(args) != 2:
                    raise ValueError(f"expected 2 fields, got {len(args)}")
                num = int(args[0])
                spec = unquote(path, lineno, args[1], f"op {num} slot spec")
                if num in op_slots:
                    raise ValueError(f"duplicate slot declaration for op {num}")
                op_slots[num] = parse_slot_spec(path, lineno, spec, f"op {num}")
            elif macro == "YUUKA_ROUTE_SLOTS":
                if len(args) != 5:
                    raise ValueError(f"expected 5 fields, got {len(args)}")
                code_num, route_num = int(args[0]), int(args[1])
                c_code, c_route = args[2], args[3]
                spec = unquote(path, lineno, args[4], f"route {code_num}/{route_num} slot spec")
                key = (code_num, route_num)
                if key in route_slots:
                    raise ValueError(f"duplicate slot declaration for {key}")
                route_slots[key] = (
                    c_code,
                    c_route,
                    parse_slot_spec(path, lineno, spec, f"route {code_num}/{route_num}"),
                )
            elif macro == "YUUKA_ROUTE_FIELDS":
                if len(args) != 7:
                    raise ValueError(f"expected 7 fields, got {len(args)}")
                code_num, route_num = int(args[0]), int(args[1])
                c_code, c_route = args[2], args[3]
                specs = [unquote(path, lineno, args[i], f"route {code_num}/{route_num} field spec") for i in (4, 5, 6)]
                key = (code_num, route_num)
                if key in route_fields:
                    raise ValueError(f"duplicate route field schema for {key}")
                route_fields[key] = (
                    c_code,
                    c_route,
                    tuple(parse_spec(path, lineno, specs[i], slot, code_num) for i, slot in enumerate(("n", "u", "f"))),
                )
            else:
                raise ValueError(f"unknown macro {macro}")
        except ValueError as exc:
            raise SystemExit(f"{path}:{lineno}: {exc}") from exc

    all_slots = sorted(list(holes.keys()) + [int(r[0]) for r in op_rows])
    if all_slots != list(range(len(all_slots))):
        raise SystemExit("ops.def slots must cover contiguous indices 0..max without duplicates or gaps")

    active = {int(r[0]) for r in op_rows}
    if set(op_fields) != active:
        missing = sorted(active - set(op_fields))
        extra = sorted(set(op_fields) - active)
        raise SystemExit(f"ops.def field schemas must exist for every active opcode: missing={missing} extra={extra}")
    if set(op_flags) != active:
        missing = sorted(active - set(op_flags))
        extra = sorted(set(op_flags) - active)
        raise SystemExit(f"ops.def flag declarations must exist for every active opcode: missing={missing} extra={extra}")
    route_ops = {(int(r[0]), int(r[1])): r for r in routes_op}
    for key, (c_code, c_route, _) in route_fields.items():
        if key not in route_ops:
            raise SystemExit(f"ops.def route field schema {key} has no YUUKA_ROUTE_OP row")
        row = route_ops[key]
        if row[2] != c_code or row[3] != c_route:
            raise SystemExit(f"ops.def route field schema {key} enum mismatch: {c_code}/{c_route} vs {row[2]}/{row[3]}")
    if set(route_flags) != set(route_ops):
        missing = sorted(set(route_ops) - set(route_flags))
        extra = sorted(set(route_flags) - set(route_ops))
        raise SystemExit(f"ops.def route flag declarations must match the route rows: missing={missing} extra={extra}")
    for key, (c_code, c_route, _) in route_flags.items():
        row = route_ops[key]
        if row[2] != c_code or row[3] != c_route:
            raise SystemExit(f"ops.def route flag declaration {key} enum mismatch: {c_code}/{c_route} vs {row[2]}/{row[3]}")
    if set(op_slots) != active:
        missing = sorted(active - set(op_slots))
        extra = sorted(set(op_slots) - active)
        raise SystemExit(f"ops.def slot declarations must exist for every active opcode: missing={missing} extra={extra}")
    if set(route_slots) != set(route_ops):
        missing = sorted(set(route_ops) - set(route_slots))
        extra = sorted(set(route_slots) - set(route_ops))
        raise SystemExit(f"ops.def route slot declarations must match the route rows: missing={missing} extra={extra}")
    for key, (c_code, c_route, _) in route_slots.items():
        row = route_ops[key]
        if row[2] != c_code or row[3] != c_route:
            raise SystemExit(f"ops.def route slot declaration {key} enum mismatch: {c_code}/{c_route} vs {row[2]}/{row[3]}")

    field_attrs = resolve_field_attrs(path, op_fields, route_fields, op_attrs, route_attrs)

    return (
        op_rows,
        routes_const,
        routes_op,
        op_fields,
        route_fields,
        op_flags,
        route_flags,
        op_slots,
        route_slots,
        field_attrs,
    )


def role_literal(r0: str, r1: str, r2: str) -> str:
    return f"[3]OpRole{{{ROLE_GO[r0]}, {ROLE_GO[r1]}, {ROLE_GO[r2]}}}"


def pascal_field(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in name.split("_"))


def field_const_name(go_name: str, name: str) -> str:
    return go_name + pascal_field(name)


def go_schema_literal(fields: tuple[list[tuple[str, str]], ...]) -> str:
    parts: list[str] = []
    for count_key, values_key, slot_fields in (
        ("NCount", "N", fields[0]),
        ("UCount", "U", fields[1]),
        ("FCount", "F", fields[2]),
    ):
        if slot_fields:
            entries = ", ".join(
                f'{{Name: "{name}", Type: {FIELD_GO[typ]}}}' for name, typ in slot_fields
            )
            cap = 6 if values_key == "N" else 4
            parts.append(f"{count_key}: {len(slot_fields)}")
            parts.append(f"{values_key}: [{cap}]OpField{{{entries}}}")
    return "{" + ", ".join(parts) + "}"


def cxx_schema_literal(fields: tuple[list[tuple[str, str]], ...]) -> tuple[int, int, int, str, str, str]:
    specs = [";".join(f"{name}:{typ}" for name, typ in slot_fields) for slot_fields in fields]
    return len(fields[0]), len(fields[1]), len(fields[2]), specs[0], specs[1], specs[2]


SPEC_GO_TYPE = {
    "u64": "uint64",
    "u32": "uint32",
    "f32": "float32",
    "dtype": "tensor.DType",
    "bool": "bool",
}
SPEC_RESERVED = {"Slots", "Flags"}


ACRONYMS = {
    "bf16", "blas", "f16", "hc", "iq", "kv", "mmq", "ple", "q4", "q8", "qsa", "wmma", "ws",
}


def spec_type_name(go_name: str) -> str:
    if not go_name.startswith("Op"):
        raise SystemExit(f"ops.def Go op name {go_name!r} must start with \"Op\"")
    return go_name[2:] + "Spec"


def route_spec_type_name(go_name: str, base_short: str, route_short: str) -> str:
    """Return the spec name of a route row, e.g. RMSNormBatchSpec."""
    suffix = route_short
    if route_short.startswith(base_short + "_"):
        suffix = route_short[len(base_short) + 1 :]
    parts = [part for part in suffix.split("_") if part]
    if not parts:
        raise SystemExit(f"route {route_short!r} has no suffix after the base name {base_short!r}")
    pascal = "".join(part.upper() if part in ACRONYMS else part[:1].upper() + part[1:] for part in parts)
    return go_name[2:] + pascal + "Spec"


def go_spec_block(num: int, go_name: str, base_name: str,
                  fields: tuple[list[tuple[str, str]], ...], slot_count: int,
                  route: int = 0, route_go: str = "", route_name: str = "",
                  type_name: str | None = None) -> list[str]:
    """Render one generated op spec and its opRecord encoder."""
    type_name = type_name or spec_type_name(go_name)
    if route:
        label = f"{base_name} route {route} ({route_name})"
        origin = "the ops.def route schema row"
    else:
        label = f"{base_name} (code {num})"
        origin = "the ops.def schema row"
    lines = [
        f"// {type_name} is the generated op spec for {label}.",
        f"// Field names and slot order come from {origin}.",
        f"type {type_name} struct {{",
    ]
    seen: set[str] = set()
    for slot_fields in fields:
        for name, typ in slot_fields:
            field = pascal_field(name)
            if field in seen or field in SPEC_RESERVED:
                raise SystemExit(
                    f"op {num} field {name!r} maps to reserved or duplicate spec field {field!r}"
                )
            seen.add(field)
            lines.append(f"\t{field} {SPEC_GO_TYPE[typ]}")
    if slot_count:
        lines.append(f"\tSlots [{slot_count}]BufferSlot")
    lines.append("\tFlags uint32")
    lines.append("}")
    lines.append("")
    lines.append(f"func (s {type_name}) opRecord() opRecord {{")
    if route:
        lines.append(
            f"\trec := opRecord{{code: opinfo.{go_name}, route: opinfo.{route_go}, flags: s.Flags}}"
        )
    else:
        lines.append(f"\trec := opRecord{{code: opinfo.{go_name}, flags: s.Flags}}")
    for slot_name, slot_fields in zip(("n", "u", "f"), fields):
        for index, (name, typ) in enumerate(slot_fields):
            field = pascal_field(name)
            if slot_name == "n":
                expr = f"s.{field}"
            elif slot_name == "f":
                expr = f"s.{field}"
            elif typ == "u32":
                expr = f"s.{field}"
            elif typ == "dtype":
                expr = f"uint32(s.{field})"
            else:
                expr = f"boolU32(s.{field})"
            lines.append(f"\trec.{slot_name}[{index}] = {expr}")
    if slot_count:
        lines.append("\tcopy(rec.slots[:], s.Slots[:])")
    lines.append("\treturn rec")
    lines.append("}")
    lines.append("")
    return lines


def go_flag_mask(names: list[str], flags: dict[str, int]) -> str:
    if not names:
        return "0"
    total = 0
    for name in names:
        key = FLAG_PREFIX + name
        if key not in flags:
            raise SystemExit(f"ops.def declares unknown flag {name!r}")
        total |= flags[key]
    return f"0x{total:x}"


def go_route_name_maps(routes_const: list[tuple[str, str]], op_rows: list[list[str]]):
    route_go = {c: g for c, g in routes_const}
    op_go = {int(r[0]): r[2] for r in op_rows}
    return op_go, route_go


def go_route_key(code: int, c_route: str, op_go: dict[int, str],
                  route_go: dict[str, str]) -> str:
    if c_route not in route_go:
        raise SystemExit(f"route enum {c_route} has no YUUKA_ROUTE_CONST row")
    return f"uint64({op_go[code]})<<32 | uint64({route_go[c_route]})"


def gofmt_go(text: str) -> str:
    try:
        proc = subprocess.run(["gofmt"], input=text.encode(), capture_output=True, check=True)
        return proc.stdout.decode()
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace")
        raise SystemExit(f"gofmt failed on generated Go:\n{stderr}") from exc
    except FileNotFoundError as exc:
        raise SystemExit("gofmt not found on PATH") from exc


def render_opinfo_go() -> str:
    (
        op_rows,
        routes_const,
        routes_op,
        op_fields,
        route_fields,
        op_flags,
        route_flags,
        op_slots,
        route_slots,
        _field_attrs,
    ) = parse_def(DEF_PATH)
    max_num = max(int(r[0]) for r in op_rows)
    max_go = next(r[2] for r in op_rows if int(r[0]) == max_num)
    op_go, route_go = go_route_name_maps(routes_const, op_rows)
    known = known_flags()
    route_vals = route_values()
    for r in routes_op:
        c_route = r[3]
        if c_route not in route_vals:
            raise SystemExit(f"route op row names unknown route enum {c_route}")
        if route_vals[c_route] != int(r[1]):
            raise SystemExit(
                f"route op {r[0]}/{r[1]} does not match {c_route}={route_vals[c_route]}"
            )
    for c_enum, _go_name in routes_const:
        if c_enum not in route_vals:
            raise SystemExit(f"route constant {c_enum} is missing from yuuka_hip.h")
    tail_flag = known.get(FLAG_PREFIX + "TAIL")
    if tail_flag is None:
        raise SystemExit("yuuka_types.h does not define YUUKA_OP_FLAG_TAIL")

    out: list[str] = [
        "// Code generated by scripts/gen_opinfo.py from backend/hip/bridge/ops.def. DO NOT EDIT.",
        "",
        "//go:build hip && linux",
        "",
        "package opinfo",
        "",
        "// Op codes from the yuuka_op_code enum, emitted from ops.def.",
        "const (",
    ]
    for r in op_rows:
        _, num, go_name = r[0], int(r[0]), r[2]
        out.append(f"\t{go_name} uint32 = {num}")
    out.append("\t// MaxOpCode is the highest op code declared by ops.def.")
    out.append(f"\tMaxOpCode uint32 = {max_go}")
    out.append(")")
    out += [
        "",
        "// OpFlagTail is the YUUKA_OP_FLAG_TAIL bit.",
        f"const OpFlagTail uint32 = 0x{tail_flag:x}",
        "",
        "// Route selectors from yuuka_route, emitted from the ABI header values.",
        "const (",
    ]
    for c_enum, go_name in routes_const:
        out.append(f"\t{go_name} uint32 = {route_vals[c_enum]}")
    out += [
        ")",
        "",
        "// Op field indices generated from the base parameter schema. Route-specific",
        "// overrides are available through OpParamSchemaFor.",
        "const (",
    ]
    const_seen: dict[str, int] = {}
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        num = int(r[0])
        go_name = r[2]
        for slot_fields in op_fields[num]:
            for idx, (name, typ) in enumerate(slot_fields):
                cname = field_const_name(go_name, name)
                if cname in const_seen:
                    raise SystemExit(
                        f"duplicate generated field constant {cname} "
                        f"(op {const_seen[cname]} and op {num}); rename one field"
                    )
                const_seen[cname] = num
                out.append(f"\t{cname} = {idx}")
    out += [
        ")",
        "",
        "// opBaseNameTable maps active op codes to short base names; holes are \"\".",
        "var opBaseNameTable = [MaxOpCode + 1]string{",
    ]
    for r in op_rows:
        out.append(f'\t{r[0]}: "{r[3]}",')
    out += ["}", "", "var opRouteNameOverrides = map[uint64]string{"]
    for r in routes_op:
        if r[4]:
            key = go_route_key(int(r[0]), r[3], op_go, route_go)
            out.append(f'\t{key}: "{r[4]}",')
    out += ["}", "", "var opBaseRolesTable = [MaxOpCode + 1][3]OpRole{"]
    for r in op_rows:
        out.append(f"\t{r[0]}: {role_literal(r[7], r[8], r[9])},")
    out += ["}", "", "var opRouteRolesOverrides = map[uint64][3]OpRole{"]
    for r in routes_op:
        key = go_route_key(int(r[0]), r[3], op_go, route_go)
        out.append(f"\t{key}: {role_literal(r[5], r[6], r[7])},")
    out += ["}", "", "// opBaseFlagMasks holds the flag bits ops.def declares for each active op code."]
    out.append("var opBaseFlagMasks = [MaxOpCode + 1]uint32{")
    for r in op_rows:
        num = int(r[0])
        out.append(f"\t{num}: {go_flag_mask(op_flags[num], known)},")
    out += ["}", "", "// opRouteFlagMasks holds route-specific flag declarations."]
    out.append("var opRouteFlagMasks = map[uint64]uint32{")
    for (code, route), (c_code, c_route, names) in sorted(route_flags.items()):
        key = go_route_key(code, c_route, op_go, route_go)
        out.append(f"\t{key}: {go_flag_mask(names, known)},")
    out += ["}", "", "// opBaseSlotRO and opBaseSlotRW hold the declared per-slot access masks",
            "// (bit i = slot i) for each active op code."]
    out.append("var opBaseSlotRO = [MaxOpCode + 1]uint32{")
    for r in op_rows:
        num = int(r[0])
        ro, _rw = slot_masks(op_slots[num])
        out.append(f"\t{num}: {ro:#x},")
    out += ["}", "", "var opBaseSlotRW = [MaxOpCode + 1]uint32{"]
    for r in op_rows:
        num = int(r[0])
        _ro, rw = slot_masks(op_slots[num])
        out.append(f"\t{num}: {rw:#x},")
    out += ["}", "", "// opRouteSlotRO and opRouteSlotRW hold route-specific slot declarations."]
    out.append("var opRouteSlotRO = map[uint64]uint32{")
    for (code, route), (c_code, c_route, tokens) in sorted(route_slots.items()):
        key = go_route_key(code, c_route, op_go, route_go)
        ro, _rw = slot_masks(tokens)
        out.append(f"\t{key}: {ro:#x},")
    out += ["}", "", "var opRouteSlotRW = map[uint64]uint32{"]
    for (code, route), (c_code, c_route, tokens) in sorted(route_slots.items()):
        key = go_route_key(code, c_route, op_go, route_go)
        _ro, rw = slot_masks(tokens)
        out.append(f"\t{key}: {rw:#x},")
    out += ["}", "", "// opBaseSlotCounts holds the number of declared buffer slots per op code."]
    out.append("var opBaseSlotCounts = [MaxOpCode + 1]uint8{")
    for r in op_rows:
        num = int(r[0])
        out.append(f"\t{num}: {len(op_slots[num])},")
    out += ["}", "", "var opRouteSlotCounts = map[uint64]uint8{"]
    for (code, route), (c_code, c_route, tokens) in sorted(route_slots.items()):
        key = go_route_key(code, c_route, op_go, route_go)
        out.append(f"\t{key}: {len(tokens)},")
    out += ["}", "", "// opBaseParamSchemas holds the base parameter schema for each active op code."]
    out.append("var opBaseParamSchemas = [MaxOpCode + 1]OpParamSchema{")
    for r in op_rows:
        num = int(r[0])
        out.append(f"\t{num}: {go_schema_literal(op_fields[num])},")
    out += ["}", "", "// opRouteParamSchemas holds route-specific parameter schema overrides."]
    out.append("var opRouteParamSchemas = map[uint64]OpParamSchema{")
    for (code, route), (c_code, c_route, fields) in sorted(route_fields.items()):
        key = go_route_key(code, c_route, op_go, route_go)
        out.append(f"\t{key}: {go_schema_literal(fields)},")
    out += ["}", ""]
    return gofmt_go("\n".join(out))


def render_spec_go() -> str:
    (
        op_rows,
        routes_const,
        routes_op,
        op_fields,
        route_fields,
        _op_flags,
        _route_flags,
        op_slots,
        route_slots,
        _field_attrs,
    ) = parse_def(DEF_PATH)
    op_go, route_go = go_route_name_maps(routes_const, op_rows)
    base_by_code = {int(r[0]): r for r in op_rows}
    route_names = {(int(r[0]), int(r[1])): r[4] for r in routes_op}
    out: list[str] = [
        "// Code generated by scripts/gen_opinfo.py from backend/hip/bridge/ops.def. DO NOT EDIT.",
        "",
        "//go:build hip && linux",
        "",
        "package hip",
        "",
        "import (",
        '\t"github.com/yuuka-ai/yuuka/backend/hip/opinfo"',
        '\t"github.com/yuuka-ai/yuuka/tensor"',
        ")",
        "",
        "// opSpecRegistry maps every active op code to a zero spec of its base row.",
        "var opSpecRegistry = map[uint32]OpSpec{",
    ]
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        out.append(f"\topinfo.{r[2]}: {spec_type_name(r[2])}{{}},")
    out += ["}", "", "// opRouteSpecRegistry maps every declared (opcode, route) row to a zero spec."]
    out.append("var opRouteSpecRegistry = map[uint64]OpSpec{")
    for (code, route), (c_code, c_route, _tokens) in sorted(route_slots.items()):
        base = base_by_code[code]
        type_name = route_spec_type_name(base[2], base[3], route_names[(code, route)])
        if c_route not in route_go:
            raise SystemExit(f"route enum {c_route} has no YUUKA_ROUTE_CONST row")
        key = f"uint64(opinfo.{base[2]})<<32 | uint64(opinfo.{route_go[c_route]})"
        out.append(f"\t{key}: {type_name}{{}},")
    out += ["}", "", "// Generated op specs: one typed struct per base and route schema row plus its",
            "// opRecord encoder. Plan.AddOp turns a spec into a planned operation."]
    seen_specs: set[str] = set()
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        num = int(r[0])
        type_name = spec_type_name(r[2])
        if type_name in seen_specs:
            raise SystemExit(f"duplicate generated spec name {type_name!r}")
        seen_specs.add(type_name)
        out += go_spec_block(num, r[2], r[3], op_fields[num], len(op_slots[num]))
    for (code, route), (c_code, c_route, _tokens) in sorted(route_slots.items()):
        base = base_by_code[code]
        route_name = route_names[(code, route)]
        type_name = route_spec_type_name(base[2], base[3], route_name)
        if type_name in seen_specs:
            raise SystemExit(f"duplicate generated spec name {type_name!r}")
        seen_specs.add(type_name)
        if c_route not in route_go:
            raise SystemExit(f"route enum {c_route} has no YUUKA_ROUTE_CONST row")
        fields = route_fields[(code, route)][2]
        out += go_spec_block(code, base[2], base[3], fields, len(_tokens),
                             route=route, route_go=route_go[c_route], route_name=route_name,
                             type_name=type_name)
    out += [""]
    return gofmt_go("\n".join(out))


def render_cgo_go() -> str:
    (
        op_rows,
        routes_const,
        _routes_op,
        _op_fields,
        _route_fields,
        _op_flags,
        _route_flags,
        _op_slots,
        _route_slots,
        _field_attrs,
    ) = parse_def(DEF_PATH)
    out: list[str] = [
        "// Code generated by scripts/gen_opinfo.py from backend/hip/bridge/ops.def. DO NOT EDIT.",
        "",
        "//go:build hip && linux",
        "",
        "package hip",
        "",
        "/*",
        '#include "yuuka_hip.h"',
        "*/",
        'import "C"',
        "",
        'import "github.com/yuuka-ai/yuuka/backend/hip/opinfo"',
        "",
        "// C-bound op code and route enum constants. The compile-time assertions below",
        "// pin the pure-Go numeric constants in backend/hip/opinfo to the ABI header.",
        "const (",
    ]
    for r in op_rows:
        out.append(f"\tc{r[1]} uint32 = uint32(C.{r[1]})")
    out.append(")")
    out.append("")
    out.append("const (")
    for c_enum, _go_name in routes_const:
        out.append(f"\tc{c_enum} uint32 = uint32(C.{c_enum})")
    out.append("\tcYUUKA_OP_FLAG_TAIL uint32 = uint32(C.YUUKA_OP_FLAG_TAIL)")
    out.append(")")
    out.append("")
    out.append("// Compile-time parity: a mismatch makes the array index non-zero and fails")
    out.append("// the build instead of leaving the numeric tables out of step with C.")
    out.append("var (")
    for r in op_rows:
        out.append(f"\t_ = [1]struct{{}}{{}}[c{r[1]}-opinfo.{r[2]}]")
    for c_enum, go_name in routes_const:
        out.append(f"\t_ = [1]struct{{}}{{}}[c{c_enum}-opinfo.{go_name}]")
    out.append("\t_ = [1]struct{}{}[cYUUKA_OP_FLAG_TAIL-opinfo.OpFlagTail]")
    out.append(")")
    out.append("")
    try:
        text = "\n".join(out)
        proc = subprocess.run(["gofmt"], input=text.encode(), capture_output=True, check=True)
        return proc.stdout.decode()
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace")
        raise SystemExit(f"gofmt failed on generated cgo bindings:\n{stderr}") from exc
    except FileNotFoundError as exc:
        raise SystemExit("gofmt not found on PATH") from exc


def c_uint(value: object) -> str:
    return f"{int(value)}ull"


def c_float(value: object) -> str:
    text = f"{float(value):.9g}"
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def c_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def cxx_flag_mask(names: list[str]) -> str:
    if not names:
        return "0u"
    return " | ".join(f"{FLAG_PREFIX}{name}" for name in names)


def render_cxx() -> str:
    (
        op_rows,
        _routes_const,
        _routes_op,
        op_fields,
        route_fields,
        op_flags,
        route_flags,
        op_slots,
        route_slots,
        field_attrs,
    ) = parse_def(DEF_PATH)
    entries: list[str] = []
    field_index: dict[tuple[int, int], int] = {}
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        num = int(r[0])
        n, u, f, ns, us, fs = cxx_schema_literal(op_fields[num])
        field_index[(num, 0)] = len(entries)
        entries.append(
            f"    {{{num}u, 0u, {n}, {u}, {f}, {c_string(ns)}, {c_string(us)}, {c_string(fs)}}},"
        )
    for (code, route), (_, _, fields) in sorted(route_fields.items()):
        n, u, f, ns, us, fs = cxx_schema_literal(fields)
        field_index[(code, route)] = len(entries)
        entries.append(
            f"    {{{code}u, {route}u, {n}, {u}, {f}, {c_string(ns)}, {c_string(us)}, {c_string(fs)}}},"
        )
    flag_entries: list[str] = []
    flag_index: dict[tuple[int, int], int] = {}
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        num = int(r[0])
        flag_index[(num, 0)] = len(flag_entries)
        flag_entries.append(f"    {{{num}u, 0u, {cxx_flag_mask(op_flags[num])}}},")
    for (code, route), (_, _, names) in sorted(route_flags.items()):
        flag_index[(code, route)] = len(flag_entries)
        flag_entries.append(f"    {{{code}u, {route}u, {cxx_flag_mask(names)}}},")

    route_entries: list[str] = []
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        route_entries.append(f"    {{{int(r[0])}u, 0u}},")
    for (code, route), (_c_code, _c_route, _tokens) in sorted(route_slots.items()):
        route_entries.append(f"    {{{code}u, {route}u}},")

    slot_entries: list[str] = []
    slot_index: dict[tuple[int, int], int] = {}
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        num = int(r[0])
        ro, rw = slot_masks(op_slots[num])
        slot_index[(num, 0)] = len(slot_entries)
        slot_entries.append(f"    {{{num}u, 0u, {ro:#x}u, {rw:#x}u}},")
    for (code, route), (_, _, tokens) in sorted(route_slots.items()):
        ro, rw = slot_masks(tokens)
        slot_index[(code, route)] = len(slot_entries)
        slot_entries.append(f"    {{{code}u, {route}u, {ro:#x}u, {rw:#x}u}},")

    attr_entries: list[str] = []
    attr_range: dict[tuple[int, int], list[int]] = {}
    for code, route, block, index, name, attrs in field_attrs:
        attr_range.setdefault((code, route), [len(attr_entries), 0])[1] += 1
        flags = 0
        for key, bit in ATTR_FLAG_BITS.items():
            if key in attrs:
                flags |= bit
        if block == "f":
            min_u = max_u = sentinel_u = "0ull"
            min_f = c_float(attrs.get("min", 0.0))
            max_f = c_float(attrs.get("max", 0.0))
            sentinel_f = c_float(attrs.get("sentinel", 0.0))
        else:
            min_u = c_uint(attrs.get("min", 0))
            max_u = c_uint(attrs.get("max", 0))
            sentinel_u = c_uint(attrs.get("sentinel", 0))
            min_f = max_f = sentinel_f = "0.0f"
        attr_entries.append(
            f"    {{{code}u, {route}u, {ATTR_BLOCK_INDEX[block]}, {index}, {flags}u, "
            f"{c_string(name)}, {min_u}, {max_u}, {sentinel_u}, {min_f}, {max_f}, {sentinel_f}}},"
        )

    row_keys = sorted(set(field_index) | set(flag_index) | set(slot_index) | set(attr_range))
    row_entries: list[str] = []
    for code, route in row_keys:
        fields_i = field_index.get((code, route), -1)
        flags_i = flag_index.get((code, route), -1)
        slots_i = slot_index.get((code, route), -1)
        begin, count = attr_range.get((code, route), [0, 0])
        row_entries.append(
            f"    {{{code}u, {route}u, {fields_i}, {flags_i}, {slots_i}, {begin}, {count}}},"
        )

    out = [
        "// Code generated by scripts/gen_opinfo.py from backend/hip/bridge/ops.def. DO NOT EDIT.",
        "#ifndef YUUKA_OP_SCHEMA_GEN_H",
        "#define YUUKA_OP_SCHEMA_GEN_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        '#include "yuuka_types.h"',
        "",
        "namespace yuuka {",
        "",
        "// One base or route-specific op parameter schema. The count fields are the",
        "// number of used n[], u[], and f[] slots; the spec strings list them as",
        "// semicolon-separated name:type descriptors.",
        "struct OpFieldSchemaDesc {",
        "    uint32_t code;",
        "    uint32_t route;",
        "    uint8_t n_count;",
        "    uint8_t u_count;",
        "    uint8_t f_count;",
        "    const char * n_spec;",
        "    const char * u_spec;",
        "    const char * f_spec;",
        "};",
        "",
        "inline constexpr OpFieldSchemaDesc kOpFieldSchemas[] = {",
        *entries,
        "};",
        "inline constexpr size_t kOpFieldSchemaCount =",
        "    sizeof(kOpFieldSchemas) / sizeof(kOpFieldSchemas[0]);",
        "",
        "// One row of every declared (opcode, route) pair, sorted by (code, route),",
        "// with the position of that row in the field-schema, flag-mask, and",
        "// slot-access tables and the range of its field attributes. A position is",
        "// -1 when the row has no entry of that kind. The index keeps yuuka_plan_add",
        "// from scanning a whole table for every operation it validates.",
        "struct OpRowIndex {",
        "    uint32_t code;",
        "    uint32_t route;",
        "    int32_t fields;",
        "    int32_t flags;",
        "    int32_t slots;",
        "    int32_t attr_begin;",
        "    int32_t attr_count;",
        "};",
        "",
        "inline constexpr OpRowIndex kOpRowIndex[] = {",
        *row_entries,
        "};",
        "inline constexpr size_t kOpRowIndexCount =",
        "    sizeof(kOpRowIndex) / sizeof(kOpRowIndex[0]);",
        "",
        "// op_row_find returns the index row of (code, route), or nullptr. The table",
        "// is sorted, so the lookup is a binary search.",
        "constexpr const OpRowIndex * op_row_find(uint32_t code, uint32_t route) {",
        "    const uint64_t want = (uint64_t(code) << 32) | route;",
        "    size_t lo = 0;",
        "    size_t hi = kOpRowIndexCount;",
        "    while (lo < hi) {",
        "        const size_t mid = (lo + hi) / 2;",
        "        const uint64_t key = (uint64_t(kOpRowIndex[mid].code) << 32) |",
        "                             kOpRowIndex[mid].route;",
        "        if (key < want) {",
        "            lo = mid + 1;",
        "        } else if (key > want) {",
        "            hi = mid;",
        "        } else {",
        "            return &kOpRowIndex[mid];",
        "        }",
        "    }",
        "    return nullptr;",
        "}",
        "",
        "// op_field_row_declared reports whether ops.def declares its own field",
        "// schema for (code, route). A route with its own row replaces the base",
        "// row, so the attributes of that row replace the base attributes too.",
        "constexpr bool op_field_row_declared(uint32_t code, uint32_t route) {",
        "    const OpRowIndex * row = op_row_find(code, route);",
        "    return row != nullptr && row->fields >= 0;",
        "}",
        "",
        "// One declared per-field encoding attribute of an ops.def row. block selects",
        "// the parameter block (0 = n[], 1 = u[], 2 = f[]), index the slot inside it,",
        "// and flags carries bit0 min, bit1 max, bit2 sentinel, and bit3 required.",
        "// The *_u fields hold the bounds and the sentinel of an integral field, the",
        "// *_f fields those of an f[] field; the other set stays zero.",
        "struct OpFieldAttrDesc {",
        "    uint32_t code;",
        "    uint32_t route;",
        "    uint8_t block;",
        "    uint8_t index;",
        "    uint8_t flags;",
        "    const char * name;",
        "    uint64_t min_u;",
        "    uint64_t max_u;",
        "    uint64_t sentinel_u;",
        "    float min_f;",
        "    float max_f;",
        "    float sentinel_f;",
        "};",
        "",
        "inline constexpr OpFieldAttrDesc kOpFieldAttrs[] = {",
        *attr_entries,
        "};",
        "inline constexpr size_t kOpFieldAttrCount =",
        "    sizeof(kOpFieldAttrs) / sizeof(kOpFieldAttrs[0]);",
        "",
        "// One declared flag mask for an opcode (route 0) or an (opcode, route) pair.",
        "struct OpFlagMaskDesc {",
        "    uint32_t code;",
        "    uint32_t route;",
        "    uint32_t mask;",
        "};",
        "",
        "inline constexpr OpFlagMaskDesc kOpFlagMasks[] = {",
        *flag_entries,
        "};",
        "inline constexpr size_t kOpFlagMaskCount =",
        "    sizeof(kOpFlagMasks) / sizeof(kOpFlagMasks[0]);",
        "",
        "// One declared (opcode, route) pair. Every active opcode declares route 0.",
        "struct OpRouteDesc {",
        "    uint32_t code;",
        "    uint32_t route;",
        "};",
        "",
        "inline constexpr OpRouteDesc kOpRoutes[] = {",
        *route_entries,
        "};",
        "inline constexpr size_t kOpRouteCount =",
        "    sizeof(kOpRoutes) / sizeof(kOpRoutes[0]);",
        "",
        "// op_route_declared reports whether ops.def declares (code, route). A route",
        "// declared for another opcode does not count, so a row on the wrong opcode",
        "// rejects the operations that actually use the route.",
        "constexpr bool op_route_declared(uint32_t code, uint32_t route) {",
        "    return op_row_find(code, route) != nullptr;",
        "}",
        "",
        "// One declared slot-access pair: bit i of ro_mask is set when slot i is read",
        "// only, bit i of rw_mask when the pair writes slot i.",
        "struct OpSlotAccessDesc {",
        "    uint32_t code;",
        "    uint32_t route;",
        "    uint32_t ro_mask;",
        "    uint32_t rw_mask;",
        "};",
        "",
        "inline constexpr OpSlotAccessDesc kOpSlotAccess[] = {",
        *slot_entries,
        "};",
        "inline constexpr size_t kOpSlotAccessCount =",
        "    sizeof(kOpSlotAccess) / sizeof(kOpSlotAccess[0]);",
        "",
        "struct OpSlotAccess {",
        "    uint32_t ro;",
        "    uint32_t rw;",
        "};",
        "",
        "// op_slot_access returns the declared slot masks for (code, route). A route",
        "// without its own row inherits the base row.",
        "constexpr OpSlotAccess op_slot_access(uint32_t code, uint32_t route) {",
        "    const OpRowIndex * row = op_row_find(code, route);",
        "    if (row == nullptr || row->slots < 0) {",
        "        row = op_row_find(code, 0u);",
        "    }",
        "    if (row == nullptr || row->slots < 0) {",
        "        return OpSlotAccess{0u, 0u};",
        "    }",
        "    const OpSlotAccessDesc & entry = kOpSlotAccess[row->slots];",
        "    return OpSlotAccess{entry.ro_mask, entry.rw_mask};",
        "}",
        "",
        "// op_flag_mask returns the flag bits ops.def declares for (code, route). A",
        "// route without its own row inherits the base row, and an unknown code",
        "// accepts no flags.",
        "constexpr uint32_t op_flag_mask(uint32_t code, uint32_t route) {",
        "    const OpRowIndex * row = op_row_find(code, route);",
        "    if (row == nullptr || row->flags < 0) {",
        "        row = op_row_find(code, 0u);",
        "    }",
        "    if (row == nullptr || row->flags < 0) {",
        "        return 0u;",
        "    }",
        "    return kOpFlagMasks[row->flags].mask;",
        "}",
        "",
        "} // namespace yuuka",
        "",
        "#endif // YUUKA_OP_SCHEMA_GEN_H",
        "",
    ]
    return "\n".join(out)


def check_or_write(path: Path, text: str, check: bool) -> bool:
    if check:
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        if existing != text:
            print(f"{path} is stale: run scripts/gen_opinfo.py", file=sys.stderr)
            return False
        return True
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    return True


def main() -> int:
    check = "--check" in sys.argv[1:]
    ok = check_or_write(OPINFO_OUT_PATH, render_opinfo_go(), check)
    ok = check_or_write(SPEC_OUT_PATH, render_spec_go(), check) and ok
    ok = check_or_write(CGO_OUT_PATH, render_cgo_go(), check) and ok
    ok = check_or_write(CXX_OUT_PATH, render_cxx(), check) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
