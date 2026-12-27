#!/usr/bin/env python3
"""Report hipError_t launchers that return success after a kernel launch without
observing hipGetLastError() in between.

A launcher that returns hipError_t is trusted by its caller: the caller
inspects the returned code. A launcher that launches a kernel and then returns
a constant hipSuccess therefore hides a launch-configuration failure, and the
failure surfaces later as an undifferentiated plan-level error.

The check is deliberately narrow: it only looks at functions whose return type
is hipError_t, that contain a kernel launch, and that return hipSuccess after
their last launch with no hipGetLastError() between the two. A launcher whose
last action is a status check passes.

Exit status is 1 when any launcher violates the rule.
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNELS = os.path.join(ROOT, "kernels", "hip")

FN_RE = re.compile(
    r"^(?P<ret>hipError_t|int|yuuka_status|void|bool)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_:<>]*)\s*\([^;{]*\)\s*\{",
    re.M,
)
LAUNCH_RE = re.compile(r"<<<")
GETERR_RE = re.compile(r"\bhipGetLastError\s*\(")
RET_OK_RE = re.compile(r"\breturn\s+hipSuccess\s*;")


def function_bodies(text: str):
    """Yield (return type, name, body) for every function in a source file."""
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


def main() -> int:
    violations = []
    scanned = 0
    for dirpath, _dirs, files in os.walk(KERNELS):
        for name in sorted(files):
            if not name.endswith((".hip", ".cuh")):
                continue
            path = os.path.join(dirpath, name)
            text = open(path, errors="replace").read()
            for ret, fn, start, body in function_bodies(text):
                if ret != "hipError_t":
                    continue
                scanned += 1
                launches = [m.start() for m in LAUNCH_RE.finditer(body)]
                if not launches:
                    continue
                last_launch = max(launches)
                for match in RET_OK_RE.finditer(body):
                    if match.start() < last_launch:
                        continue
                    if GETERR_RE.search(body[last_launch : match.start()]):
                        continue
                    line = text.count("\n", 0, start + match.start()) + 1
                    violations.append((os.path.relpath(path, ROOT), line, fn))

    print(f"hipError_t launchers scanned: {scanned}")
    print(f"returning success after a launch without observing hipGetLastError: {len(violations)}")
    for path, line, fn in violations:
        print(f"  {path}:{line}  {fn}")
    if violations:
        return 1
    print("every hipError_t launcher observes its last launch before returning success")
    return 0


if __name__ == "__main__":
    sys.exit(main())
