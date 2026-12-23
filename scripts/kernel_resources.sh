#!/usr/bin/env bash
# Prints the compiler-reported VGPR, SGPR, LDS, scratch, and occupancy figures
# for the dispatched kernel families. Dynamic shared memory is allocated by the
# launcher and is not included in the static LDS number. The per-file feature
# defines mirror the gfx1151 source properties in CMakeLists.txt.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
hipcc="${HIPCC:-hipcc}"
arch="${YUUKA_GPU_TARGET:-gfx1151}"
out="$(mktemp "${TMPDIR:-/tmp}/yuuka-kernel-resources.XXXXXX.o")"
trap 'rm -f "$out"' EXIT

gfx1151=false
case ";${arch};" in
    *";gfx1151;"*) gfx1151=true ;;
esac

for source in \
    kernels/hip/gemv/gemv_quant.hip \
    kernels/hip/gemv/gemv_i8.hip \
    kernels/hip/moe/moe.hip \
    kernels/hip/moe/moe_mmq.hip \
    kernels/hip/moe/moe_f16.hip \
    kernels/hip/gemm/wmma_gemm.hip \
    kernels/hip/gemm/gemm_bf16_wmma.hip \
    kernels/hip/gemm/mmq_gemm.hip \
    kernels/hip/gemm/lm_head.hip \
    kernels/hip/prefill/prefill.hip \
    kernels/hip/prefill/gdn_rowsplit.hip \
    kernels/hip/prefill/attention_wmma.hip \
    kernels/hip/attention/qsa.hip \
    kernels/hip/ops/hc.hip; do
    echo "== ${source}"
    definitions=()
    if "${gfx1151}"; then
        case "${source}" in
            kernels/hip/moe/moe_mmq.hip)
                definitions+=(-DYUUKA_MOE_J16_SPLIT_WAVES) ;;
            kernels/hip/attention/qsa.hip)
                definitions+=(-DYUUKA_QSA_WAVE_SCORES -DYUUKA_QSA_PACKED) ;;
            kernels/hip/gemm/wmma_gemm.hip)
                definitions+=(-DYUUKA_DIRECT_FP16_WMMA) ;;
            kernels/hip/gemm/gemm_bf16_wmma.hip)
                definitions+=(-DYUUKA_DIRECT_BF16_WMMA) ;;
            kernels/hip/prefill/prefill.hip)
                definitions+=(-DYUUKA_GDN_K4_ROW_TILE) ;;
        esac
    fi
    "${hipcc}" --offload-arch="${arch}" -O3 -std=c++17 \
        -I"${root}/backend/hip/bridge" -I"${root}/kernels/hip" \
        "${definitions[@]}" \
        -c "${root}/${source}" -o "${out}" \
        -Rpass-analysis=kernel-resource-usage 2>&1 |
        grep -E 'Function Name|TotalSGPRs|VGPRs:|ScratchSize|Occupancy|VGPRs Spill|LDS Size'
done
