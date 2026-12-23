#!/usr/bin/env bash
# The verification gate: this script is the single source of the command list.
# CI calls it, the GPU workflow calls it with --hip, and docs/testing.md quotes
# it. Change the gate here, not in the workflows.
#
# Usage:
#   scripts/check_clean_build.sh          # Go/CPU tiers
#   scripts/check_clean_build.sh --hip    # also CMake, CTest, and HIP Go tests
#
# Tiers (docs/testing.md section 10.1):
#   1. fast loop: gofmt, go vet (hip and hip,profile tag sets), build, race tests,
#      prefill-compare Python unit tests
#   2. phase-end gate (--hip): CMake build, parallel CTest, HIP Go tests,
#      and the opt-in real-model run when YUUKA_TEST_QWEN4_MODEL points at a
#      model shard
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "clean export: $tmp"
git -C "$root" archive --format=tar HEAD | tar -x -C "$tmp"
cd "$tmp"

unformatted="$(gofmt -l $(git -C "$root" ls-files '*.go'))"
if [ -n "$unformatted" ]; then
    printf 'gofmt required for:\n%s\n' "$unformatted"
    exit 1
fi
go vet ./...
go vet -tags hip ./...
go vet -tags 'hip profile' ./...
go build ./...
go test -race ./...
python3 -B -m unittest discover -s bench/prefill-compare -p '*_test.py'

if [ "${1:-}" = "--hip" ]; then
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j"$(nproc)"
    ctest --test-dir build -j4 --output-on-failure
    go build -tags hip ./...
    go test -race -short -tags hip ./...
    if [ -n "${YUUKA_TEST_QWEN4_MODEL:-}" ]; then
        go test -race -tags hip -v ./engine/gpu -run 'TestRealQwen4ExpGPU'
    else
        echo "YUUKA_TEST_QWEN4_MODEL is unset: skipping the real-model GPU run"
    fi
fi

echo "clean build checks passed"
