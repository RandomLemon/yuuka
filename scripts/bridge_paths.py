#!/usr/bin/env python3
"""Shared function-path analysis for the bridge coverage gates.

The gates in this directory pair a C++ validator or dispatcher with the ops.def
row that describes it, and they all need the same three things: the bodies of
the functions on a path, the route arms of a route switch, and the per-code
branches of a function that switches on `op.code`. This module provides those
so the gates do not each carry a copy, and so a path can be scoped to one op
code instead of unioning every branch a shared dispatcher serves.

Scope and limitations:

* The call graph is resolved by name, so same-named functions are unioned and a
  path can only be over-approximated.
* Per-code scoping rewrites every `switch (op.code)` block to the branch of one
  op code, or to the block's `default:` arm when that code has no branch. A
  branch written as `if (op.code == ...)` and a switch on a copy of the code are
  not recognised, so their reads stay in every code's path.
* Per-route scoping resolves the `case YUUKA_ROUTE_*: return fn(...)` arms of a
  route switch; a route handled inline is not recognised.
"""

from __future__ import annotations

import collections
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIDGE = os.path.join(ROOT, "backend", "hip", "bridge")
KERNELS = os.path.join(ROOT, "kernels", "hip")
OPS_DEF = os.path.join(BRIDGE, "ops.def")

FN_RE = re.compile(
    r"^(?:static\s+|inline\s+|constexpr\s+|template\s*<[^>]*>\s*)*"
    r"[A-Za-z_][A-Za-z0-9_:<>,\s\*&]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{)]*)\)\s*(?:const\s*)?\{",
    re.M,
)
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
ROUTE_CASE_RE = re.compile(
    r"case\s+(YUUKA_ROUTE_[A-Z0-9_]+)\s*:\s*return\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
CODE_SWITCH_RE = re.compile(r"switch\s*\(\s*op(?:->|\.)code\s*\)\s*\{")
SWITCH_LABEL_RE = re.compile(r"\bcase\s+(YUUKA_OP_[A-Z0-9_]+)\s*:|\bdefault\s*:")
OP_DESC_RE = re.compile(r"YUUKA_OP_DESC\((\d+),\s*([A-Za-z0-9_]+),")
ROUTE_DEF_RE = re.compile(r"^\s*(YUUKA_ROUTE_[A-Z0-9_]+)\s*=\s*(\d+)", re.M)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def bridge_sources(extra_headers: tuple[str, ...] = ()) -> list[str]:
    """Return the bridge translation units and headers, plus any named extras."""
    names = [name for name in sorted(os.listdir(BRIDGE)) if name.endswith((".cpp", ".h"))]
    for extra in extra_headers:
        if extra not in names:
            names.append(extra)
    return [os.path.join(BRIDGE, name) for name in names]


def kernel_sources() -> list[str]:
    paths: list[str] = []
    for base, _dirs, files in os.walk(KERNELS):
        for name in sorted(files):
            if name.endswith((".hip", ".cuh", ".h", ".cpp")):
                paths.append(os.path.join(base, name))
    return paths


def function_bodies(paths: list[str], require_op_param: bool = False) -> dict[str, list[str]]:
    """Return {function name: [body, ...]} for the given sources.

    With require_op_param only functions that take the op record are indexed,
    which keeps a gate from following helpers that never see an operation.
    """
    bodies: dict[str, list[str]] = collections.defaultdict(list)
    for path in paths:
        text = strip_comments(open(path, errors="replace").read())
        for match in FN_RE.finditer(text):
            if require_op_param and "yuuka_op" not in match.group(2):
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


def route_cases(bodies: dict[str, list[str]], name: str) -> dict[str, list[str]]:
    """Return the {route enum: [callee, ...]} arms of a route switch function."""
    out: dict[str, list[str]] = collections.defaultdict(list)
    for body in bodies.get(name, []):
        for route, callee in ROUTE_CASE_RE.findall(body):
            out[route].append(callee)
    return out


def route_values() -> dict[str, int]:
    """Return {route enum: numeric value} from the public header."""
    text = open(os.path.join(BRIDGE, "yuuka_hip.h")).read()
    return {m.group(1): int(m.group(2)) for m in ROUTE_DEF_RE.finditer(text)}


def opcode_enums() -> dict[int, str]:
    """Return {opcode number: C enum name} from ops.def."""
    out: dict[int, str] = {}
    for line in open(OPS_DEF):
        match = OP_DESC_RE.match(line)
        if match:
            out[int(match.group(1))] = match.group(2)
    return out


def _block_end(text: str, brace: int) -> int:
    """Return the index of the '}' that closes the '{' at brace."""
    depth, index = 0, brace
    while index < len(text):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return len(text) - 1


def _switch_branches(block: str) -> tuple[dict[str, list[str]], list[str]]:
    """Split one switch block into its per-code segments and its default arm."""
    segments: dict[str, list[str]] = collections.defaultdict(list)
    defaults: list[str] = []
    labels = list(SWITCH_LABEL_RE.finditer(block))
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(block)
        text = block[label.end() : end]
        if label.group(1):
            segments[label.group(1)].append(text)
        else:
            defaults.append(text)
    return segments, defaults


def effective_body(body: str, code_enum: str | None) -> str:
    """Return the part of a body that serves one op code.

    A body that never switches on `op.code` is returned unchanged. Every
    `switch (op.code)` block keeps the branch for code_enum, or its `default:`
    arm when the code has no branch of its own; the rest of the body is kept.
    """
    if code_enum is None:
        return body
    out: list[str] = []
    position = 0
    consumed = 0
    for match in CODE_SWITCH_RE.finditer(body):
        brace = match.end() - 1
        if brace < consumed:
            continue  # a nested switch inside a block already rewritten
        end = _block_end(body, brace)
        consumed = end + 1
        out.append(body[position : brace + 1])
        segments, defaults = _switch_branches(body[brace + 1 : end])
        if code_enum in segments:
            out.append("".join(segments[code_enum]))
        else:
            out.append("".join(defaults))
        out.append("}")
        position = end + 1
    out.append(body[position:])
    return "".join(out)


def resolve(bodies: dict[str, list[str]], name: str, local_fn, merge_fn,
            code_enum: str | None = None, seen: set[str] | None = None):
    """Merge the local facts of a function and its callees, scoped to one op code.

    local_fn(body) returns the facts of one body and merge_fn(a, b) combines two
    fact sets. The result is None when the function is not indexed.
    """
    seen = seen if seen is not None else set()
    if name in seen or name not in bodies:
        return None
    seen.add(name)
    fact = None
    for body in bodies[name]:
        scoped = effective_body(body, code_enum)
        local = local_fn(scoped)
        fact = local if fact is None else merge_fn(fact, local)
        for callee in set(CALL_RE.findall(scoped)):
            if callee in bodies and callee != name:
                sub = resolve(bodies, callee, local_fn, merge_fn, code_enum, seen)
                if sub is not None:
                    fact = sub if fact is None else merge_fn(fact, sub)
    return fact
