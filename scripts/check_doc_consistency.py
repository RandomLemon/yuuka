#!/usr/bin/env python3
"""Lightweight documentation consistency checks (stdlib only, no GPU/cgo).

Checks current ABI version references, yuuka_op struct field parity with the
C header, the ops.def-generated active opcode table in architecture.md, stale
retired opcode labels in header comments, AGENTS.md section 3 size/content
constraints, docs/README.md index completeness, and relative .md link targets.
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

    print(f"doc consistency checks passed (ABI {abi_ver}, {len(expected_rows)} active base opcodes)")


if __name__ == "__main__":
    main()
