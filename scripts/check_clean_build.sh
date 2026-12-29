#!/usr/bin/env bash
# The verification gate: this script is the single source of the command list.
# CI calls it, the GPU workflow calls it with --hip, and docs/testing.md quotes
# it. Change the gate here, not in the workflows.
#
# Usage:
#   scripts/check_clean_build.sh                   # workspace snapshot, Go/CPU tiers
#   scripts/check_clean_build.sh --hip             # workspace snapshot, + HIP tiers
#   scripts/check_clean_build.sh --hip --quick     # fast CTest subset (-LE slow), no real-model run
#   scripts/check_clean_build.sh --head [--hip]    # HEAD archive snapshot instead
#
# By default the gate copies tracked files plus untracked, non-ignored files
# from the working tree so uncommitted changes and new files are tested.
# --head (alias --committed) exports HEAD via git archive for CI clean-checkout
# verification. Both modes exclude ignored build outputs from the snapshot.
#
# Tiers (docs/testing.md section 10.1):
#   1. fast loop: gofmt, go vet (hip and hip,profile tag sets), build, race tests,
#      prefill-compare Python unit tests
#   2. phase-end gate (--hip): CMake build, parallel CTest, HIP Go tests,
#      and the opt-in real-model run when YUUKA_TEST_QWEN4_MODEL points at a
#      model shard. --quick runs only the non-"slow" CTest tier and skips the
#      real-model run (used by same-repo pull_request PR GPU gates).
set -euo pipefail

hip=0
quick=0
mode="workspace"
for arg in "$@"; do
    case "$arg" in
        --hip) hip=1 ;;
        --quick) quick=1 ;;
        --head|--committed) mode="head" ;;
        -h|--help)
            sed -n '2,22p' "$0"
            exit 0
            ;;
        *)
            echo "unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

root="$(git rev-parse --show-toplevel)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "snapshot mode: $mode -> $tmp"
if [ "$mode" = "head" ]; then
    git -C "$root" archive --format=tar HEAD | tar -x -C "$tmp"
    go_files_z() { git -C "$root" ls-files -z -- '*.go'; }
else
    # Copy tracked and untracked non-ignored files with their relative paths.
    git -C "$root" ls-files -z --cached --others --exclude-standard |
        (cd "$root" && xargs -0 -r cp -a --parents --target-directory="$tmp")
    go_files_z() { git -C "$root" ls-files -z --cached --others --exclude-standard -- '*.go'; }
fi
cd "$tmp"

unformatted="$(go_files_z | xargs -0 -r gofmt -l)"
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
python3 scripts/gen_opinfo.py --check
python3 scripts/gen_quant_traits.py --check
python3 scripts/check_doc_consistency.py
python3 scripts/check_validator_coverage.py
python3 scripts/check_flag_coverage.py
python3 scripts/check_slot_coverage.py
python3 scripts/check_builder_fields.py
python3 scripts/check_field_attrs.py
python3 scripts/check_launch_status.py
go test -run . ./tests/opbindings ./tests/kernelpolicy

if [ "$quick" -eq 1 ] && [ "$hip" -eq 0 ]; then
    echo "--quick requires --hip" >&2
    exit 2
fi
if [ "$hip" -eq 1 ]; then
    # The HIP tier pins the reference architecture: the measured feature paths
    # are gfx1151-only, and a portable build would compile them out and still
    # pass every native test. A portable build is an explicit opt-out in
    # CMakeLists.txt, not something the gate may fall into.
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
    cmake --build build -j"$(nproc)"
    if [ "$quick" -eq 1 ]; then
        ctest --test-dir build -j4 --output-on-failure -LE slow
    else
        ctest --test-dir build -j4 --output-on-failure
    fi
    # shellcheck disable=SC1091
    source "$tmp/scripts/hip_env.sh" "$tmp/build"
    go build -tags hip ./...
    go test -race -short -tags hip ./...
    if [ "$quick" -eq 1 ]; then
        echo "--quick set: skipping the real-model GPU run"
    elif [ -n "${YUUKA_TEST_QWEN4_MODEL:-}" ]; then
        go test -race -tags hip -v ./engine/gpu/qwen4exp -run 'TestRealQwen4ExpGPU'
    else
        echo "YUUKA_TEST_QWEN4_MODEL is unset: skipping the real-model GPU run"
    fi
fi

echo "clean build checks passed"
