#!/usr/bin/env bash
# Source this script to point Go cgo builds and runtime loading at a specific
# libyuuka_hip.so build tree or CMake install prefix.
#
# Usage:
#   source scripts/hip_env.sh [build_dir]
#   source scripts/hip_env.sh /path/to/install/prefix/lib
#
# When given a build directory (containing libyuuka_hip.so), it sets
# CGO_LDFLAGS so that directory wins both link-time -L search and runtime
# RUNPATH over the source-tree default fallback in hip_link.go, and prepends
# the build-tree pkgconfig directory to PKG_CONFIG_PATH.
#
# For a CMake install prefix (containing lib/libyuuka_hip.so), it also exports
# YUUKA_HIP_LIB_DIR and sets CGO_LDFLAGS with an rpath to the installed lib
# directory. Callers wanting a relocatable $ORIGIN-relative rpath on their own
# binary should pass their own -Wl,-rpath,'$ORIGIN/...' in CGO_LDFLAGS.

_yuuka_hip_env_dir="${1:-build}"
if [ -d "${_yuuka_hip_env_dir}/lib" ] && [ -f "${_yuuka_hip_env_dir}/lib/libyuuka_hip.so" ] && [ ! -f "${_yuuka_hip_env_dir}/libyuuka_hip.so" ]; then
    _yuuka_hip_libdir="${_yuuka_hip_env_dir}/lib"
    _yuuka_hip_pc="${_yuuka_hip_libdir}/pkgconfig"
else
    _yuuka_hip_libdir="${_yuuka_hip_env_dir}"
    _yuuka_hip_pc="${_yuuka_hip_env_dir}/pkgconfig"
fi
_yuuka_hip_libdir="$(cd "${_yuuka_hip_libdir}" && pwd)"
export YUUKA_HIP_LIB_DIR="${_yuuka_hip_libdir}"
export CGO_LDFLAGS="-L${_yuuka_hip_libdir} -lyuuka_hip -Wl,-rpath,${_yuuka_hip_libdir}"
if [ -d "${_yuuka_hip_pc}" ]; then
    export PKG_CONFIG_PATH="${_yuuka_hip_pc}${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
fi
unset _yuuka_hip_env_dir _yuuka_hip_libdir _yuuka_hip_pc
