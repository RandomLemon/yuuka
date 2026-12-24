#!/usr/bin/env bash
# Build libyuuka_hip and run HIP Go tests linked against that exact build tree.
# Prevents running Go tests against a stale .so after editing C++ kernels.
#
# Usage:
#   scripts/build_and_test_hip.sh                        # build/ + ctest + go test -short -tags hip ./...
#   scripts/build_and_test_hip.sh --build-dir out        # custom CMake build dir out/
#   scripts/build_and_test_hip.sh --arch native          # override CMAKE_HIP_ARCHITECTURES
#   scripts/build_and_test_hip.sh --skip-ctest           # skip CTest
#   scripts/build_and_test_hip.sh -- -run TestFoo ./backend/hip/   # extra go test args after --
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

build_dir="build"
arch=""
skip_ctest=0
extra_go_args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir)
            build_dir="${2:?--build-dir needs a directory}"
            shift 2
            ;;
        --arch)
            arch="${2:?--arch needs an architecture}"
            shift 2
            ;;
        --skip-ctest)
            skip_ctest=1
            shift
            ;;
        --)
            shift
            extra_go_args=("$@")
            break
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

cmake_args=(-S "$root" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release)
if [ -n "$arch" ]; then
    cmake_args+=("-DCMAKE_HIP_ARCHITECTURES=$arch")
fi
cmake "${cmake_args[@]}"
cmake --build "$build_dir" -j"$(nproc)"
if [ "$skip_ctest" -eq 0 ]; then
    ctest --test-dir "$build_dir" -j4 --output-on-failure
fi

# shellcheck disable=SC1091
source "$root/scripts/hip_env.sh" "$build_dir"
export CGO_CFLAGS="-I$root/backend/hip/bridge"
export PKG_CONFIG_PATH="$build_dir/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

if [ ${#extra_go_args[@]} -gt 0 ]; then
    go test -count=1 -tags hip "${extra_go_args[@]}"
else
    go test -count=1 -race -short -tags hip ./...
fi
