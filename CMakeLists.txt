cmake_minimum_required(VERSION 3.20)
project(yuuka LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(YUUKA_BUILD_TESTS "Build native tests" ON)
option(YUUKA_BUILD_BENCH "Build native hardware benchmarks" ON)
option(YUUKA_BUILD_PROTOTYPES "Build the one-shot prototype gates" OFF)
option(YUUKA_ENABLE_HIP "Build the HIP backend" ON)
option(YUUKA_MOE_MMQ_IQ4_LUT_OFF "Compile the plain IQ4_NL decode instead of the permuted LUT arm" OFF)

if(YUUKA_ENABLE_HIP)
    if(DEFINED ENV{ROCM_PATH})
        list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
    endif()
    file(GLOB _yuuka_rocm_cmake_dirs "/opt/rocm/*/lib/cmake/hip"
         "/opt/rocm/*/lib/cmake/rocblas" "/opt/rocm/*/lib/cmake/rocwmma")
    list(APPEND CMAKE_PREFIX_PATH ${_yuuka_rocm_cmake_dirs})
    find_package(hip REQUIRED)
    find_package(rocblas REQUIRED)
    find_package(rocwmma REQUIRED)
    find_package(OpenMP REQUIRED)
    # roc::rocwmma's exported link interface references OpenMP::omp even though
    # yuuka targets do not call OpenMP directly; define it if ROCm's package does
    # not provide it.
    if(NOT TARGET OpenMP::omp)
        add_library(OpenMP::omp INTERFACE IMPORTED)
        set_target_properties(OpenMP::omp PROPERTIES
            INTERFACE_LINK_LIBRARIES OpenMP::OpenMP_CXX)
    endif()
    enable_language(HIP)
    # Every target in this tree compiles with warnings as errors, including the
    # tests and benchmarks, so a warning in a touched file cannot accumulate.
    add_compile_options(-Wall -Wextra -Werror)
    # The bridge is host code (it only calls the HIP runtime API), but it is
    # compiled as HIP so every translation unit of the library uses the same
    # compiler driver and the same include paths as the kernels it launches.
    # The bridge is split per operator family behind bridge_internal.h; the
    # plan validator/dispatcher table and the device/plan C ABI stay in
    # bridge.cpp.
    set(_yuuka_bridge_sources
        backend/hip/bridge/bridge.cpp
        backend/hip/bridge/bridge_common.cpp
        backend/hip/bridge/bridge_gemv.cpp
        backend/hip/bridge/bridge_gemm.cpp
        backend/hip/bridge/bridge_batch.cpp
        backend/hip/bridge/bridge_ops.cpp
        backend/hip/bridge/bridge_attention.cpp
        backend/hip/bridge/bridge_moe.cpp
        backend/hip/bridge/bridge_hc.cpp
        backend/hip/bridge/mmq_policy.cpp
        backend/hip/bridge/quant_traits.cpp
    )
    set_source_files_properties(${_yuuka_bridge_sources} PROPERTIES
                                LANGUAGE HIP
                                COMPILE_OPTIONS "-fvisibility=hidden;-fvisibility-inlines-hidden")

    # The five measured feature paths below are gfx1151-only. The architecture
    # list may be a list, `native`, or unset, so test membership instead of
    # equality and say which paths are compiled out.
    set(_yuuka_gfx1151 OFF)
    if(CMAKE_HIP_ARCHITECTURES MATCHES "(^|;)gfx1151(;|$)")
        set(_yuuka_gfx1151 ON)
    endif()
    if(NOT _yuuka_gfx1151)
        message(WARNING "yuuka: gfx1151 is not in CMAKE_HIP_ARCHITECTURES='${CMAKE_HIP_ARCHITECTURES}'; "
                        "compiled out: packed HC down, direct FP16 WMMA, direct BF16 WMMA, "
                        "the QSA packed tile, the GDN K4 row tile, and the MoE J16 split waves")
    endif()
    if(_yuuka_gfx1151)
        # These definitions are directory-scoped on the source files so the
        # library, the tests, and the benchmarks that compile the same kernel
        # sources always agree on the feature set.
        set_source_files_properties(kernels/hip/moe/moe_mmq.hip PROPERTIES
                                    COMPILE_DEFINITIONS YUUKA_MOE_J16_SPLIT_WAVES)
        set_source_files_properties(kernels/hip/attention/qsa.hip PROPERTIES
                                    COMPILE_DEFINITIONS "YUUKA_QSA_WAVE_SCORES;YUUKA_QSA_PACKED")
        set_source_files_properties(kernels/hip/gemm/wmma_gemm.hip PROPERTIES
                                    COMPILE_DEFINITIONS YUUKA_DIRECT_FP16_WMMA)
        set_source_files_properties(kernels/hip/gemm/gemm_bf16_wmma.hip PROPERTIES
                                    COMPILE_DEFINITIONS YUUKA_DIRECT_BF16_WMMA)
        set_source_files_properties(kernels/hip/prefill/prefill.hip PROPERTIES
                                    COMPILE_DEFINITIONS YUUKA_GDN_K4_ROW_TILE)
    endif()
    add_library(yuuka_hip SHARED
        ${_yuuka_bridge_sources}
        kernels/hip/attention/qsa.hip
        kernels/hip/attention/attention.hip
        kernels/hip/embedding/embedding.hip
        kernels/hip/gemv/gemv_quant.hip
        kernels/hip/gemv/gemv_i8.hip
        kernels/hip/gemm/gemm.hip
        kernels/hip/gemm/wmma_gemm.hip
        kernels/hip/gemm/mmq_gemm.hip
        kernels/hip/gemm/lm_head.hip
        kernels/hip/gemm/lm_head_ws.hip
        kernels/hip/gemv/gemv_row.hip
        kernels/hip/gemm/gemm_blas.hip
        kernels/hip/gemm/gemm_bf16_wmma.hip
        kernels/hip/gemm/dequant.hip
        kernels/hip/moe/moe.hip
        kernels/hip/moe/moe_mmq.hip
        kernels/hip/moe/moe_f16.hip
        kernels/hip/ops/elementwise.hip
        kernels/hip/ops/hc.hip
        kernels/hip/ops/ple.hip
        kernels/hip/ops/norm.hip
        kernels/hip/ops/rope.hip
        kernels/hip/prefill/prefill.hip
        kernels/hip/prefill/attention_wmma.hip
        kernels/hip/prefill/gdn_chunk.hip
        kernels/hip/prefill/gdn_rowsplit.hip
        kernels/hip/prefill/attention_blas.hip
        kernels/hip/ssm/ssm.hip
        kernels/hip/ssm/deltanet.hip
    )
    target_include_directories(yuuka_hip PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/hip
    )
    target_link_libraries(yuuka_hip PRIVATE hip::device roc::rocblas roc::rocwmma)
    set_target_properties(yuuka_hip PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    install(TARGETS yuuka_hip LIBRARY DESTINATION lib)
    # yuuka_hip.h includes yuuka_types.h, so both are installed together.
    install(FILES backend/hip/bridge/yuuka_hip.h backend/hip/bridge/yuuka_types.h
            DESTINATION include)

    # The native benchmarks and tests share the host reference and harness
    # headers under tests/hip.
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/tests/hip)

    if(YUUKA_BUILD_BENCH)
        add_executable(yuuka_hardware_probe bench/hip/hardware_probe.hip)
        target_link_libraries(yuuka_hardware_probe PRIVATE hip::device roc::rocblas roc::rocwmma)

        add_executable(yuuka_dot_probe bench/hip/dot_probe.hip)
        target_link_libraries(yuuka_dot_probe PRIVATE hip::device roc::rocwmma)
        # RDNA 3.5 parts have no dot1-insts, so the int8 dot4 builtin does not
        # compile for them. The flag is set here because the arch macro is only
        # defined in the device pass and the host pass must agree.
        if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx115[0-9]")
            target_compile_definitions(yuuka_dot_probe PRIVATE YUUKA_PROBE_DOT1=0)
        else()
            target_compile_definitions(yuuka_dot_probe PRIVATE YUUKA_PROBE_DOT1=1)
        endif()

        add_executable(yuuka_gemv_sweep bench/hip/gemv_sweep.cpp)
        target_link_libraries(yuuka_gemv_sweep PRIVATE yuuka_hip)

        add_executable(yuuka_prefill_sweep bench/hip/prefill_sweep.cpp)
        target_link_libraries(yuuka_prefill_sweep PRIVATE yuuka_hip)

        add_executable(yuuka_moe_sweep bench/hip/moe_sweep.cpp)
        target_link_libraries(yuuka_moe_sweep PRIVATE yuuka_hip)

        add_executable(yuuka_gemv_decode_sweep bench/hip/gemv_decode_sweep.cpp)
        target_link_libraries(yuuka_gemv_decode_sweep PRIVATE yuuka_hip)

        add_executable(yuuka_deltanet_sweep bench/hip/deltanet_sweep.hip)
        target_link_libraries(yuuka_deltanet_sweep PRIVATE hip::device)

        add_executable(yuuka_hc_down_isolation
            bench/hip/hc_down_isolation.hip
            kernels/hip/ops/hc.hip
            kernels/hip/gemm/gemm_bf16_wmma.hip
            kernels/hip/gemm/gemm.hip
        )
        target_include_directories(yuuka_hc_down_isolation PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels/hip
        )
        target_link_libraries(yuuka_hc_down_isolation PRIVATE hip::device)
        if(_yuuka_gfx1151)
            target_compile_definitions(yuuka_hc_down_isolation PRIVATE YUUKA_BENCH_HC_DOWN_PACKED)
        endif()

        # The two BF16 prototype gates compile the production MoE kernel sources
        # a second time to compare a candidate route on a frozen layer. They are
        # measurement gates, not part of the runtime, so a default configure does
        # not build them; pass -DYUUKA_BUILD_PROTOTYPES=ON to get them.
        if(YUUKA_BUILD_PROTOTYPES)
            add_executable(yuuka_moe_bf16_proto_gate
                bench/hip/moe_bf16_proto_gate.hip
                kernels/hip/moe/moe_mmq.hip
                kernels/hip/gemm/mmq_gemm.hip
            )
            target_include_directories(yuuka_moe_bf16_proto_gate PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/hip
            )
            target_link_libraries(yuuka_moe_bf16_proto_gate PRIVATE hip::device roc::rocwmma)
            # The gate compares the permuted IQ4_NL LUT arm with the plain decode,
            # so this target compiles the production kernel with the LUT arm off.
            if(YUUKA_MOE_MMQ_IQ4_LUT_OFF OR NOT _yuuka_gfx1151)
                target_compile_definitions(yuuka_moe_bf16_proto_gate PRIVATE YUUKA_MOE_MMQ_IQ4_LUT_OFF)
            endif()

            add_executable(yuuka_moe_bf16_gateup_proto
                bench/hip/moe_bf16_gateup_proto.hip
                kernels/hip/moe/moe_mmq.hip
                kernels/hip/gemm/mmq_gemm.hip
            )
            target_include_directories(yuuka_moe_bf16_gateup_proto PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/hip
            )
            target_link_libraries(yuuka_moe_bf16_gateup_proto PRIVATE hip::device roc::rocwmma)
        endif()
    endif()

    if(YUUKA_BUILD_TESTS)
        enable_testing()

        # yuuka_add_hip_test(<target> <test-name> <source>...) builds one native
        # ABI test binary, links it against the shared library, registers the
        # CTest entry, and applies the shared skip code. Per-target compile
        # definitions stay at the call site.
        function(yuuka_add_hip_test target test_name)
            add_executable(${target} ${ARGN})
            target_link_libraries(${target} PRIVATE yuuka_hip)
            add_test(NAME ${test_name} COMMAND ${target})
            set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77)
        endfunction()
        yuuka_add_hip_test(yuuka_hip_abi_test hip_abi_smoke tests/hip/abi_smoke.cpp)
        if(_yuuka_gfx1151)
            target_compile_definitions(yuuka_hip_abi_test PRIVATE YUUKA_TEST_PACKED_HC_DOWN)
        endif()

        yuuka_add_hip_test(yuuka_hip_gemv_test hip_gemv_correctness tests/hip/gemv_test.cpp)

        yuuka_add_hip_test(yuuka_hip_ops_test hip_ops_correctness tests/hip/ops_test.cpp)

        yuuka_add_hip_test(yuuka_hip_argmax_test hip_argmax_correctness tests/hip/argmax_test.cpp)

        yuuka_add_hip_test(yuuka_hip_gemm_test hip_gemm_correctness tests/hip/gemm_test.cpp)

        yuuka_add_hip_test(yuuka_hip_gemm_f16_test hip_gemm_f16_correctness tests/hip/gemm_f16_test.cpp)

        yuuka_add_hip_test(yuuka_hip_gemm_f16_tile_invariance_test
            hip_gemm_f16_tile_invariance tests/hip/gemm_f16_tile_invariance_test.cpp)

        yuuka_add_hip_test(yuuka_hip_ssm_conv_f16_test hip_ssm_conv_f16_exact tests/hip/ssm_conv_f16_test.cpp)

        yuuka_add_hip_test(yuuka_hip_prefill_wmma_test hip_prefill_wmma tests/hip/prefill_wmma_test.cpp)

        yuuka_add_hip_test(yuuka_hip_prefill_mmq_test hip_prefill_mmq tests/hip/prefill_mmq_test.cpp)

        yuuka_add_hip_test(yuuka_hip_prefill_blas_bf16_test hip_prefill_blas_bf16 tests/hip/prefill_blas_bf16_test.cpp)
        if(_yuuka_gfx1151)
            target_compile_definitions(yuuka_hip_prefill_blas_bf16_test PRIVATE YUUKA_DIRECT_BF16_WMMA)
        endif()

        yuuka_add_hip_test(yuuka_hip_prefill_attention_recurrent_test
            hip_prefill_attention_recurrent tests/hip/prefill_attention_recurrent_test.cpp)

        yuuka_add_hip_test(yuuka_hip_lm_head_ws_test hip_lm_head_ws_correctness tests/hip/lm_head_ws_test.cpp)

        yuuka_add_hip_test(yuuka_hip_moe_grouped_ws_test hip_moe_grouped_ws_correctness tests/hip/moe_grouped_ws_test.cpp)

        yuuka_add_hip_test(yuuka_hip_paged_test hip_paged_graph_correctness tests/hip/paged_test.cpp)

        yuuka_add_hip_test(yuuka_hip_embedding_test hip_embedding_correctness tests/hip/embedding_test.cpp)

        yuuka_add_hip_test(yuuka_hip_moe_test hip_moe_correctness tests/hip/moe_test.cpp)

        yuuka_add_hip_test(yuuka_hip_iq_moe_test hip_iq_moe_correctness tests/hip/iq_moe_test.cpp)

        yuuka_add_hip_test(yuuka_hip_moe_mmq_test hip_moe_mmq_correctness tests/hip/moe_mmq_test.cpp)

        yuuka_add_hip_test(yuuka_hip_moe_f16_test hip_moe_f16_correctness tests/hip/moe_f16_test.cpp)

        yuuka_add_hip_test(yuuka_hip_moe_f16_tile_invariance_test
            hip_moe_f16_tile_invariance tests/hip/moe_f16_tile_invariance_test.cpp)

        yuuka_add_hip_test(yuuka_hip_iq_moe_mmq_test hip_iq_moe_mmq_correctness tests/hip/iq_moe_mmq_test.cpp)

        yuuka_add_hip_test(yuuka_hip_deltanet_test hip_deltanet_correctness tests/hip/deltanet_test.cpp)

        yuuka_add_hip_test(yuuka_hip_hc_test hip_hc_correctness tests/hip/hc_test.cpp)
        if(_yuuka_gfx1151)
            target_compile_definitions(yuuka_hip_hc_test PRIVATE YUUKA_DIRECT_BF16_WMMA)
        endif()

        yuuka_add_hip_test(yuuka_hip_qsa_test hip_qsa_correctness tests/hip/qsa_test.cpp)

        if(_yuuka_gfx1151)
            add_executable(yuuka_hip_qsa_sparse_f16_test
                tests/hip/qsa_sparse_f16_test.hip
                kernels/hip/attention/qsa.hip
                kernels/hip/prefill/attention_wmma.hip
            )
            target_include_directories(yuuka_hip_qsa_sparse_f16_test PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/hip
            )
            target_compile_definitions(yuuka_hip_qsa_sparse_f16_test PRIVATE
                YUUKA_TEST_QSA_SPARSE_F16 YUUKA_QSA_WAVE_SCORES YUUKA_QSA_PACKED)
            target_link_libraries(yuuka_hip_qsa_sparse_f16_test PRIVATE hip::device roc::rocwmma)
            add_test(NAME hip_qsa_sparse_f16_exact COMMAND yuuka_hip_qsa_sparse_f16_test)
            set_tests_properties(hip_qsa_sparse_f16_exact PROPERTIES SKIP_RETURN_CODE 77)
        endif()

        yuuka_add_hip_test(yuuka_hip_ple_test hip_ple_correctness tests/hip/ple_test.cpp)

        yuuka_add_hip_test(yuuka_hip_host_ref_test hip_host_ref tests/hip/host_ref_test.cpp)

        yuuka_add_hip_test(yuuka_hip_plan_validation_test hip_plan_validation tests/hip/plan_validation_test.cpp)

        yuuka_add_hip_test(yuuka_hip_plan_parallel_test hip_plan_parallel tests/hip/plan_parallel_test.cpp)

        yuuka_add_hip_test(yuuka_hip_route_test hip_route_correctness tests/hip/route_test.cpp)
    endif()
endif()
