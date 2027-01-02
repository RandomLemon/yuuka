#!/usr/bin/env python3
"""Lightweight documentation consistency checks (stdlib only, no GPU/cgo).

Checks current ABI version references, yuuka_op struct field parity with the
C header, the ops.def-generated active opcode and op parameter schema tables in
architecture.md, stale retired opcode labels in header comments, AGENTS.md
section 3 size/content constraints, docs/README.md index completeness, and
relative .md link targets.
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent


def fail(msg: str) -> None:
    print(f"doc consistency error: {msg}", file=sys.stderr)
    sys.exit(1)


def parse_c_struct_fields(header_text: str, struct_name: str) -> list[str]:
    m = re.search(
        rf"typedef struct {struct_name}\s*\{{(.*?)\}}\s*{struct_name}\s*;",
        header_text,
        re.S,
    )
    if not m:
        fail(f"struct {struct_name} not found in yuuka_hip.h")
    body = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
    fields = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        fm = re.search(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\[[^\]]+\])?\s*;", line)
        if fm:
            fields.append(fm.group(1))
    return fields


def expected_opcode_rows(ops_def: str) -> list[str]:
    descs = []
    routes: dict[int, list[tuple[int, str]]] = {}
    for raw in ops_def.splitlines():
        ln = raw.strip()
        if ln.startswith("YUUKA_OP_DESC("):
            f = [x.strip() for x in ln[len("YUUKA_OP_DESC(") : -1].split(",")]
            descs.append(f)
        elif ln.startswith("YUUKA_ROUTE_OP("):
            f = [x.strip() for x in ln[len("YUUKA_ROUTE_OP(") : -1].split(",")]
            code = int(f[0])
            routes.setdefault(code, []).append((int(f[1]), f[4].strip('"')))
    rows = []
    for f in descs:
        code = int(f[0])
        cenum, base, cap = f[1], f[3], f[6]
        roles = f"{f[7]}, {f[8]}, {f[9]}"
        rlist = sorted(routes.get(code, []), key=lambda x: x[0])
        rtxt = "<br>".join(f"{rn}: `{short}`" for rn, short in rlist) if rlist else "— (route 0 only)"
        rows.append(f"| {code} | `{base}` (`{cenum}`) | {rtxt} | `{cap}` | {roles} |")
    return rows


FIELD_TYPES = {"u64", "u32", "f32", "dtype", "bool"}
FIELD_CAP = {"n": 6, "u": 4, "f": 4}


def parse_field_spec(raw: str, label: str, slot: str) -> list[str]:
    spec = raw.strip()
    if not (spec.startswith('"') and spec.endswith('"')):
        fail(f"{label} {slot} field spec must be quoted")
    spec = spec[1:-1]
    if spec == "":
        return []
    fields = []
    for item in spec.split(";"):
        if item.count(":") != 1:
            fail(f"{label} bad {slot} field descriptor {item!r}")
        name, typ = item.split(":")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or typ not in FIELD_TYPES:
            fail(f"{label} bad {slot} field descriptor {item!r}")
        fields.append(item)
    if len(fields) > FIELD_CAP[slot]:
        fail(f"{label} {slot} schema has too many fields")
    return fields


def parse_ops_field_schemas(ops_def: str):
    """Return base/route schemas keyed as in ops.def: n/u/f lists of descriptors."""
    base = {}
    routes = {}
    route_ops = {}
    active = set()
    for raw in ops_def.splitlines():
        ln = raw.strip()
        if ln.startswith("YUUKA_OP_DESC("):
            f = [x.strip() for x in ln[len("YUUKA_OP_DESC(") : -1].split(",")]
            active.add(int(f[0]))
        elif ln.startswith("YUUKA_ROUTE_OP("):
            f = [x.strip() for x in ln[len("YUUKA_ROUTE_OP(") : -1].split(",")]
            route_ops[(int(f[0]), int(f[1]))] = f[4].strip('"')
        elif ln.startswith("YUUKA_OP_FIELDS("):
            f = [x.strip() for x in ln[len("YUUKA_OP_FIELDS(") : -1].split(",")]
            if len(f) != 4:
                fail(f"malformed YUUKA_OP_FIELDS row: {ln}")
            code = int(f[0])
            base[code] = {
                slot: parse_field_spec(f[i], f"op {code}", slot)
                for i, slot in enumerate(("n", "u", "f"), 1)
            }
        elif ln.startswith("YUUKA_ROUTE_FIELDS("):
            f = [x.strip() for x in ln[len("YUUKA_ROUTE_FIELDS(") : -1].split(",")]
            if len(f) != 7:
                fail(f"malformed YUUKA_ROUTE_FIELDS row: {ln}")
            code, route = int(f[0]), int(f[1])
            routes[(code, route)] = {
                slot: parse_field_spec(f[i], f"route {code}/{route}", slot)
                for i, slot in enumerate(("n", "u", "f"), 4)
            }
    if set(base) != active:
        fail("ops.def field schemas must cover every active opcode exactly once")
    for key in routes:
        if key not in route_ops:
            fail(f"ops.def route field schema {key} has no YUUKA_ROUTE_OP row")
    return base, routes, route_ops


def render_field_set(schema) -> tuple[str, str, str]:
    def fmt(items):
        return ", ".join(f"`{item}`" for item in items) if items else "—"
    return fmt(schema["n"]), fmt(schema["u"]), fmt(schema["f"])


def parse_ops_flags(ops_def: str):
    """Return the declared flag names per opcode and per (opcode, route)."""
    base = {}
    routes = {}
    active = set()
    route_ops = set()
    for raw in ops_def.splitlines():
        ln = raw.strip()
        if ln.startswith("YUUKA_OP_DESC("):
            f = [x.strip() for x in ln[len("YUUKA_OP_DESC(") : -1].split(",")]
            active.add(int(f[0]))
        elif ln.startswith("YUUKA_ROUTE_OP("):
            f = [x.strip() for x in ln[len("YUUKA_ROUTE_OP(") : -1].split(",")]
            route_ops.add((int(f[0]), int(f[1])))
        elif ln.startswith("YUUKA_OP_FLAGS("):
            f = [x.strip() for x in ln[len("YUUKA_OP_FLAGS(") : -1].split(",")]
            if len(f) != 2 or not (f[1].startswith('"') and f[1].endswith('"')):
                fail(f"malformed YUUKA_OP_FLAGS row: {ln}")
            spec = f[1][1:-1]
            base[int(f[0])] = [name for name in spec.split("|") if name]
        elif ln.startswith("YUUKA_ROUTE_FLAGS("):
            f = [x.strip() for x in ln[len("YUUKA_ROUTE_FLAGS(") : -1].split(",")]
            if len(f) != 5 or not (f[4].startswith('"') and f[4].endswith('"')):
                fail(f"malformed YUUKA_ROUTE_FLAGS row: {ln}")
            spec = f[4][1:-1]
            routes[(int(f[0]), int(f[1]))] = [name for name in spec.split("|") if name]
    if set(base) != active:
        fail("ops.def flag declarations must cover every active opcode exactly once")
    if set(routes) != route_ops:
        fail("ops.def route flag declarations must match the route rows")
    return base, routes


def render_flag_set(names) -> str:
    return ", ".join(f"`{name}`" for name in names) if names else "—"


def parse_ops_slots(ops_def: str):
    """Return the declared slot tokens per opcode and per (opcode, route)."""
    base = {}
    routes = {}
    active = set()
    route_ops = set()
    for raw in ops_def.splitlines():
        ln = raw.strip()
        if ln.startswith("YUUKA_OP_DESC("):
            f = [x.strip() for x in ln[len("YUUKA_OP_DESC(") : -1].split(",")]
            active.add(int(f[0]))
        elif ln.startswith("YUUKA_ROUTE_OP("):
            f = [x.strip() for x in ln[len("YUUKA_ROUTE_OP(") : -1].split(",")]
            route_ops.add((int(f[0]), int(f[1])))
        elif ln.startswith("YUUKA_OP_SLOTS("):
            f = [x.strip() for x in ln[len("YUUKA_OP_SLOTS(") : -1].split(",")]
            if len(f) != 2 or not (f[1].startswith('"') and f[1].endswith('"')):
                fail(f"malformed YUUKA_OP_SLOTS row: {ln}")
            spec = f[1][1:-1]
            base[int(f[0])] = spec.split(";") if spec else []
        elif ln.startswith("YUUKA_ROUTE_SLOTS("):
            f = [x.strip() for x in ln[len("YUUKA_ROUTE_SLOTS(") : -1].split(",")]
            if len(f) != 5 or not (f[4].startswith('"') and f[4].endswith('"')):
                fail(f"malformed YUUKA_ROUTE_SLOTS row: {ln}")
            spec = f[4][1:-1]
            routes[(int(f[0]), int(f[1]))] = spec.split(";") if spec else []
    if set(base) != active:
        fail("ops.def slot declarations must cover every active opcode exactly once")
    if set(routes) != route_ops:
        fail("ops.def route slot declarations must match the route rows")
    return base, routes


def render_slot_set(tokens) -> str:
    used = [f"`{index}:{token}`" for index, token in enumerate(tokens) if token != "-"]
    return ", ".join(used) if used else "—"


def expected_field_tables(ops_def: str):
    base, routes, route_ops = parse_ops_field_schemas(ops_def)
    base_flags, route_flags = parse_ops_flags(ops_def)
    base_slots, route_slots = parse_ops_slots(ops_def)
    names = {}
    for raw in ops_def.splitlines():
        ln = raw.strip()
        if ln.startswith("YUUKA_OP_DESC("):
            f = [x.strip() for x in ln[len("YUUKA_OP_DESC(") : -1].split(",")]
            names[int(f[0])] = f[3].strip('"')
    base_rows = []
    for code, schema in sorted(base.items()):
        n, u, f = render_field_set(schema)
        base_rows.append(
            f"| {code} | `{names[code]}` | {n} | {u} | {f} | {render_flag_set(base_flags[code])} | "
            f"{render_slot_set(base_slots[code])} |"
        )
    route_rows = []
    for (code, route), schema in sorted(routes.items()):
        n, u, f = render_field_set(schema)
        route_rows.append(
            f"| {code} | {route} | `{route_ops[(code, route)]}` | {n} | {u} | {f} | "
            f"{render_flag_set(route_flags[(code, route)])} | "
            f"{render_slot_set(route_slots[(code, route)])} |"
        )
    return base_rows, route_rows


def main() -> None:
    hdr_path = ROOT / "backend" / "hip" / "bridge" / "yuuka_hip.h"
    hdr = hdr_path.read_text()
    types_h = (ROOT / "backend" / "hip" / "bridge" / "yuuka_types.h").read_text()
    m_abi = re.search(r"#define\s+YUUKA_HIP_ABI_VERSION\s+(\d+)", hdr)
    if not m_abi:
        fail("YUUKA_HIP_ABI_VERSION missing from yuuka_hip.h")
    abi_ver = int(m_abi.group(1))

    arch_path = ROOT / "docs" / "architecture.md"
    arch = arch_path.read_text()
    kernels = (ROOT / "docs" / "kernels.md").read_text()

    # 1. Current ABI claims in current-contract docs match the header version.
    for name, text in [("architecture.md", arch), ("kernels.md", kernels)]:
        for m in re.finditer(r"Current ABI version is \*\*(\d+)\*\*", text):
            if int(m.group(1)) != abi_ver:
                fail(f"{name} states Current ABI {m.group(1)} but header is {abi_ver}")
    if f"Current ABI version is **{abi_ver}**" not in arch:
        fail("architecture.md lacks current ABI version line matching header")

    # 2. yuuka_op struct fields in architecture.md match header order.
    hdr_fields = parse_c_struct_fields(hdr, "yuuka_op")
    cm = re.search(r"```c\n(typedef struct yuuka_op \{.*?\} yuuka_op;)\n```", arch, re.S)
    if not cm:
        fail("yuuka_op C code block missing in architecture.md")
    doc_fields = parse_c_struct_fields(cm.group(1), "yuuka_op")
    if doc_fields != hdr_fields:
        fail(f"architecture.md yuuka_op fields {doc_fields} != header {hdr_fields}")

    # 3. Active opcode table rows match ops.def exactly.
    ops_def = (ROOT / "backend" / "hip" / "bridge" / "ops.def").read_text()
    expected_rows = expected_opcode_rows(ops_def)
    s61 = arch[arch.index("### 6.1 ABI rules") : arch.index("### 6.2 Memory safety rules")]
    for row in expected_rows:
        if row not in s61:
            fail(f"architecture.md §6.1 opcode table missing/mismatched row: {row[:90]}")
    found_rows = re.findall(r"(?m)^\| \d+ \| `[^`]+` \(`[^`]+`\) \|.*\|$", s61)
    if len(found_rows) != len(expected_rows):
        fail(f"architecture.md §6.1 table has {len(found_rows)} rows, expected {len(expected_rows)}")

    # 3b. Op parameter schema tables match ops.def field schema rows.
    base_fields, route_fields = expected_field_tables(ops_def)
    for row in base_fields + route_fields:
        if row not in s61:
            fail(f"architecture.md §6.1 parameter schema table missing/mismatched row: {row[:100]}")
    found_base = re.findall(r"(?m)^\| \d+ \| `[^`]+` \| .*\|$", s61)
    if len(found_base) != len(base_fields):
        fail(f"architecture.md §6.1 base schema table has {len(found_base)} rows, expected {len(base_fields)}")
    found_route = re.findall(r"(?m)^\| \d+ \| \d+ \| `[^`]+` \| .*\|$", s61)
    if len(found_route) != len(route_fields):
        fail(f"architecture.md §6.1 route schema table has {len(found_route)} rows, expected {len(route_fields)}")

    # 4. No stale bare retired opcode labels in non-retirement header comments.
    retired_names = re.findall(r"Code \d+ retired in ABI 51 \(was ([A-Z0-9_]+)\)", hdr)
    if len(retired_names) != 22:
        fail(f"expected 22 retired ABI 51 comments in header, found {len(retired_names)}")
    for label, text in [("yuuka_hip.h", hdr), ("yuuka_types.h", types_h)]:
        for cm2 in re.finditer(r"/\*.*?\*/", text, re.S):
            c = cm2.group(0)
            if "retired in ABI 51" in c:
                continue
            for old in retired_names:
                if re.search(rf"(?<![A-Z0-9_]){old}(?![A-Z0-9_])", c):
                    fail(f"{label} comment uses retired opcode name {old} without retired-hole note")

    # 5. AGENTS.md section 3 constraints.
    ag_lines = (ROOT / "AGENTS.md").read_text().splitlines()
    a_idx = next(i for i, l in enumerate(ag_lines) if l.startswith("## 3. "))
    b_idx = next(i for i, l in enumerate(ag_lines) if l.startswith("## 4. "))
    sec3_lines = ag_lines[a_idx:b_idx]
    while sec3_lines and sec3_lines[-1].strip() == "":
        sec3_lines.pop()
    n_lines = len(sec3_lines)
    if not (15 <= n_lines <= 25):
        fail(f"AGENTS.md section 3 is {n_lines} lines, want 15..25")
    sec3_text = "\n".join(sec3_lines)
    if "YUUKA_" in sec3_text or "VGPR" in sec3_text or re.search(r"\bABI\s+\d+", sec3_text):
        fail("AGENTS.md section 3 contains env names, VGPR figures, or ABI number lists")

    # 6. docs/README.md indexes every top-level docs/*.md file.
    readme = (ROOT / "docs" / "README.md").read_text()
    for md in sorted((ROOT / "docs").glob("*.md")):
        if f"]({md.name})" not in readme:
            fail(f"docs/README.md does not link top-level document {md.name}")

    # 7. Relative .md links in top-level docs resolve to existing files.
    link_re = re.compile(r"\]\(([^)\s]+\.md)(?:#[^)]*)?\)")
    for md in sorted((ROOT / "docs").glob("*.md")):
        for lm in link_re.finditer(md.read_text()):
            target = lm.group(1)
            if target.startswith(("http://", "https://", "/")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.is_file():
                fail(f"{md.relative_to(ROOT)} links to missing file {target}")

    # 8. Numbered headings are unique within each document.
    heading_re = re.compile(r"(?m)^#{2,6}\s+(\d+(?:\.\d+)*)(?:[\.\s])")
    for md in sorted((ROOT / "docs").rglob("*.md")):
        seen = {}
        text = md.read_text()
        for hm in heading_re.finditer(text):
            number = hm.group(1)
            line = text.count("\n", 0, hm.start()) + 1
            if number in seen:
                fail(f"{md.relative_to(ROOT)}:{line} duplicates heading number {number} (first at line {seen[number]})")
            seen[number] = line

    # 9. docs/README.md indexes every document under benchmarks/, plans/, and issues/.
    for sub in ("benchmarks", "plans", "issues"):
        for md in sorted((ROOT / "docs" / sub).rglob("*.md")):
            rel = md.relative_to(ROOT / "docs").as_posix()
            if f"]({rel})" not in readme:
                fail(f"docs/README.md does not index {rel}")

    print(f"doc consistency checks passed (ABI {abi_ver}, {len(expected_rows)} active base opcodes)")


if __name__ == "__main__":
    main()
