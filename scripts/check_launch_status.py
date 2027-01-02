#!/usr/bin/env python3
"""Enforce the kernel launcher status contract.

Launchers come in three status domains (kernels/hip/yuuka_kernels.h):

* hipError_t launchers return their own status code to the bridge.
* int / yuuka_status launchers return a yuuka_status or rocBLAS status code.
* bool launchers may submit a kernel; false means the route was not attempted
  (the caller may fall back), true means the route was attempted and the caller
  must observe hipGetLastError() itself.

A launcher that returns a success status after a kernel launch without
observing hipGetLastError() clears nothing and hides a launch-configuration
failure. hipPeekAtLastError() is not an acceptable observation for a launcher
that returns a status code: it leaves the sticky HIP error in place, so a later
operation's hipGetLastError() can misattribute the stale failure. A bool
launcher must not return false after a launch (the fallback contract says false
means not attempted) and must leave the launch error for its caller to observe.

Exit status is 1 when any launcher violates the contract.
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNELS = os.path.join(ROOT, "kernels", "hip")

FN_RE = re.compile(
    r"^(?:template\s*<[^;\n]*>\s*)?"
    r"(?P<ret>hipError_t|int|yuuka_status|void|bool)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_:<>]*)\s*\([^;{]*\)\s*\{",
    re.M | re.S,
)
LAUNCH_RE = re.compile(r"<<<")
GETERR_RE = re.compile(r"\bhipGetLastError\s*\(")
PEEK_RE = re.compile(r"\bhipPeekAtLastError\s*\(")
SUCCESS_RET_RE = {
    "hipError_t": re.compile(r"\breturn\s+hipSuccess\s*;"),
    "int": re.compile(r"\breturn\s+(?:YUUKA_OK|0)\s*;"),
    "yuuka_status": re.compile(r"\breturn\s+YUUKA_OK\s*;"),
}
BOOL_FALSE_RE = re.compile(r"\breturn\s+false\s*;")
BOOL_TRUE_RE = re.compile(r"\breturn\s+true\s*;")

STATUS_TYPES = ("hipError_t", "int", "yuuka_status")


def function_bodies(text: str):
    """Yield (return type, name, start offset, body) for every function."""
    for match in FN_RE.finditer(text):
        start = match.end() - 1
        depth, index = 0, start
        while index < len(text):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        yield match.group("ret"), match.group("name"), start, text[start : index + 1]


def branch_paths(text: str):
    """Map every offset to its preprocessor branch path.

    A path is a tuple of (conditional-group-id, branch-index) pairs. The check
    uses it to ignore a #else fallback branch that contains no launch when
    checking whether a bool launcher returns false after a launch.
    """
    paths = []
    stack = []
    next_group = 0
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("#if"):
            stack.append((next_group, 0))
            next_group += 1
        elif stripped.startswith("#else"):
            if stack:
                group, branch = stack.pop()
                stack.append((group, branch + 1))
        elif stripped.startswith("#elif"):
            if stack:
                group, branch = stack.pop()
                stack.append((group, branch + 1))
        elif stripped.startswith("#endif"):
            if stack:
                stack.pop()
        path = tuple(stack)
        paths.append((offset, offset + len(line), path))
        offset += len(line)
    return paths


def path_at(paths, offset: int):
    for start, end, path in paths:
        if start <= offset < end:
            return path
    return ()


def same_branch(left, right) -> bool:
    left_map = dict(left)
    right_map = dict(right)
    for group in left_map.keys() & right_map.keys():
        if left_map[group] != right_map[group]:
            return False
    return True


def main() -> int:
    violations = []
    scanned = {name: 0 for name in ("hipError_t", "int", "yuuka_status", "bool")}
    for dirpath, _dirs, files in os.walk(KERNELS):
        for name in sorted(files):
            if not name.endswith((".hip", ".cuh")):
                continue
            path = os.path.join(dirpath, name)
            text = open(path, errors="replace").read()
            paths = None
            for ret, fn, start, body in function_bodies(text):
                if ret not in scanned:
                    continue
                scanned[ret] += 1
                launches = [m.start() for m in LAUNCH_RE.finditer(body)]
                if not launches:
                    continue
                to_abs = lambda offset: start + offset
                line = text.count("\n", 0, start) + 1

                if ret in STATUS_TYPES:
                    last_launch = max(launches)
                    observed = GETERR_RE.search(body[last_launch:])
                    for match in SUCCESS_RET_RE[ret].finditer(body):
                        if match.start() < last_launch:
                            continue
                        between = body[last_launch : match.start()]
                        if GETERR_RE.search(between) or "hipGetLastError" in match.group(0):
                            continue
                        vline = text.count("\n", 0, to_abs(match.start())) + 1
                        violations.append((os.path.relpath(path, ROOT), vline, fn,
                                           f"{ret} success return after launch without hipGetLastError"))
                    if not observed and PEEK_RE.search(body[last_launch:]):
                        peek_match = PEEK_RE.search(body[last_launch:])
                        vline = text.count("\n", 0, to_abs(last_launch + peek_match.start())) + 1
                        violations.append((os.path.relpath(path, ROOT), vline, fn,
                                           "hipPeekAtLastError does not clear the sticky error in a status launcher"))
                    elif PEEK_RE.search(body[last_launch:]) and any(
                        not GETERR_RE.search(body[last_launch : m.start()])
                        for m in SUCCESS_RET_RE[ret].finditer(body)
                        if m.start() >= last_launch
                    ):
                        peek_match = PEEK_RE.search(body[last_launch:])
                        vline = text.count("\n", 0, to_abs(last_launch + peek_match.start())) + 1
                        violations.append((os.path.relpath(path, ROOT), vline, fn,
                                           "hipPeekAtLastError does not clear the sticky error in a status launcher"))
                elif ret == "bool":
                    if paths is None:
                        paths = branch_paths(text)
                    for match in BOOL_FALSE_RE.finditer(body):
                        for launch in launches:
                            if launch >= match.start():
                                break
                            if same_branch(path_at(paths, to_abs(launch)),
                                           path_at(paths, to_abs(match.start()))):
                                vline = text.count("\n", 0, to_abs(match.start())) + 1
                                violations.append((os.path.relpath(path, ROOT), vline, fn,
                                                   "bool launcher returns false after a launch"))
                                break
                    if GETERR_RE.search(body[max(launches):]):
                        match = GETERR_RE.search(body[max(launches):])
                        vline = text.count("\n", 0, to_abs(max(launches) + match.start())) + 1
                        violations.append((os.path.relpath(path, ROOT), vline, fn,
                                           "bool launcher clears the launch error its caller must observe"))

    print("non-void launchers scanned: " + ", ".join(f"{k}={v}" for k, v in scanned.items()))
    print(f"launch-status contract violations: {len(violations)}")
    for path, line, fn, reason in violations:
        print(f"  {path}:{line}  {fn}: {reason}")
    if violations:
        return 1
    print("every launcher satisfies its launch-status contract")
    return 0


if __name__ == "__main__":
    sys.exit(main())
