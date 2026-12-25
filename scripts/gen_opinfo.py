#!/usr/bin/env python3
"""Generate op metadata from backend/hip/bridge/ops.def.

ops.def is the single source for opcode numbers, C enum bindings, Go Op*/Route*
constant bindings, base short names, base buffer roles, per-route name/role
overrides, and per-op parameter field schemas. C++ consumes the descriptor
tables through bridge.cpp, while this script emits both the Go metadata
(backend/hip/opinfo_gen.go) and the native schema descriptor header
(backend/hip/bridge/op_schema_gen.h).

Usage:
    python3 scripts/gen_opinfo.py          # write generated files
    python3 scripts/gen_opinfo.py --check  # fail if generated files are stale
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEF_PATH = ROOT / "backend" / "hip" / "bridge" / "ops.def"
OUT_PATH = ROOT / "backend" / "hip" / "opinfo_gen.go"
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


def parse_def(path: Path):
    holes: dict[int, None] = {}
    op_rows: list[list[str]] = []
    routes_const: list[tuple[str, str]] = []
    routes_op: list[list[str]] = []
    op_fields: dict[int, tuple[list[tuple[str, str]], ...]] = {}
    route_fields: dict[tuple[int, int], tuple[str, str, tuple[list[tuple[str, str]], ...]]] = {}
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
    route_ops = {(int(r[0]), int(r[1])): r for r in routes_op}
    for key, (c_code, c_route, _) in route_fields.items():
        if key not in route_ops:
            raise SystemExit(f"ops.def route field schema {key} has no YUUKA_ROUTE_OP row")
        row = route_ops[key]
        if row[2] != c_code or row[3] != c_route:
            raise SystemExit(f"ops.def route field schema {key} enum mismatch: {c_code}/{c_route} vs {row[2]}/{row[3]}")

    return op_rows, routes_const, routes_op, op_fields, route_fields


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


def render_go() -> str:
    op_rows, routes_const, routes_op, op_fields, route_fields = parse_def(DEF_PATH)
    max_num = max(int(r[0]) for r in op_rows)
    max_go = next(r[2] for r in op_rows if int(r[0]) == max_num)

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
        "// Op codes from the yuuka_op_code enum, bound to C constants.",
        "const (",
    ]
    for r in op_rows:
        _, c_enum, go_name = r[0], r[1], r[2]
        out.append(f"\t{go_name} uint32 = uint32(C.{c_enum})")
    out.append("\t// MaxOpCode is the highest op code declared by the bound ABI.")
    out.append(f"\tMaxOpCode uint32 = {max_go}")
    out.append(")")
    out += [
        "",
        "// opFlagTail is bound to YUUKA_OP_FLAG_TAIL.",
        "const opFlagTail uint32 = uint32(C.YUUKA_OP_FLAG_TAIL)",
        "",
        "// Route selectors from yuuka_route, bound to C enum constants.",
        "const (",
    ]
    for c_enum, go_name in routes_const:
        out.append(f"\t{go_name} uint32 = uint32(C.{c_enum})")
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
            out.append(f'\tuint64(C.{r[2]})<<32 | uint64(C.{r[3]}): "{r[4]}",')
    out += ["}", "", "var opBaseRolesTable = [MaxOpCode + 1][3]OpRole{"]
    for r in op_rows:
        out.append(f"\t{r[0]}: {role_literal(r[7], r[8], r[9])},")
    out += ["}", "", "var opRouteRolesOverrides = map[uint64][3]OpRole{"]
    for r in routes_op:
        out.append(f"\tuint64(C.{r[2]})<<32 | uint64(C.{r[3]}): {role_literal(r[5], r[6], r[7])},")
    out += ["}", "", "// opBaseParamSchemas holds the base parameter schema for each active op code."]
    out.append("var opBaseParamSchemas = [MaxOpCode + 1]OpParamSchema{")
    for r in op_rows:
        num = int(r[0])
        out.append(f"\t{num}: {go_schema_literal(op_fields[num])},")
    out += ["}", "", "// opRouteParamSchemas holds route-specific parameter schema overrides."]
    out.append("var opRouteParamSchemas = map[uint64]OpParamSchema{")
    for (code, route), (c_code, c_route, fields) in sorted(route_fields.items()):
        out.append(
            f"\tuint64(C.{c_code})<<32 | uint64(C.{c_route}): {go_schema_literal(fields)},"
        )
    out += ["}", ""]

    text = "\n".join(out)
    try:
        proc = subprocess.run(["gofmt"], input=text.encode(), capture_output=True, check=True)
        return proc.stdout.decode()
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace")
        raise SystemExit(f"gofmt failed on generated opinfo:\n{stderr}") from exc
    except FileNotFoundError as exc:
        raise SystemExit("gofmt not found on PATH") from exc


def c_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_cxx() -> str:
    op_rows, _, _, op_fields, route_fields = parse_def(DEF_PATH)
    entries: list[str] = []
    for r in sorted(op_rows, key=lambda row: int(row[0])):
        num = int(r[0])
        n, u, f, ns, us, fs = cxx_schema_literal(op_fields[num])
        entries.append(
            f"    {{{num}u, 0u, {n}, {u}, {f}, {c_string(ns)}, {c_string(us)}, {c_string(fs)}}},"
        )
    for (code, route), (_, _, fields) in sorted(route_fields.items()):
        n, u, f, ns, us, fs = cxx_schema_literal(fields)
        entries.append(
            f"    {{{code}u, {route}u, {n}, {u}, {f}, {c_string(ns)}, {c_string(us)}, {c_string(fs)}}},"
        )
    out = [
        "// Code generated by scripts/gen_opinfo.py from backend/hip/bridge/ops.def. DO NOT EDIT.",
        "#ifndef YUUKA_OP_SCHEMA_GEN_H",
        "#define YUUKA_OP_SCHEMA_GEN_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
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
    ok = check_or_write(OUT_PATH, render_go(), check)
    ok = check_or_write(CXX_OUT_PATH, render_cxx(), check) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
