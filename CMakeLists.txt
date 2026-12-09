cmake_minimum_required(VERSION 3.20)
project(yuuka LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(YUUKA_BUILD_TESTS "Build native tests" ON)
option(YUUKA_BUILD_BENCH "Build native hardware benchmarks" ON)
option(YUUKA_ENABLE_HIP "Build the HIP backend" ON)
option(YUUKA_BENCH_IQ4_LDS_CONTROL "Use the LDS IQ4_NL LUT in the frozen MoE benchmark" OFF)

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
    if(NOT TARGET OpenMP::omp)
        add_library(OpenMP::omp INTERFACE IMPORTED)
        set_target_properties(OpenMP::omp PROPERTIES
            INTERFACE_LINK_LIBRARIES OpenMP::OpenMP_CXX)
    endif()
    enable_language(HIP)
    # Every target in this tree compiles with warnings as errors, including the
    # tests and benchmarks, so a warning in a touched file cannot accumulate.
    add_compile_options(-Wall -Wextra -Werror)
    set_source_files_properties(backend/hip/bridge/bridge.cpp PROPERTIES LANGUAGE HIP)
    if(CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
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
        backend/hip/bridge/bridge.cpp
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

    # The native benchmarks and tests share the host reference and harness
    # headers under tests/hip.
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/tests/hip
                        ${CMAKE_CURRENT_SOURCE_DIR}/bench/hip)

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
        if(CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
            target_compile_definitions(yuuka_hc_down_isolation PRIVATE YUUKA_BENCH_HC_DOWN_PACKED)
        endif()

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
        if(YUUKA_BENCH_IQ4_LDS_CONTROL OR NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
            target_compile_definitions(yuuka_moe_bf16_proto_gate PRIVATE YUUKA_BENCH_IQ4_LDS_CONTROL)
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

    if(YUUKA_BUILD_TESTS)
        enable_testing()
        add_executable(yuuka_hip_abi_test tests/hip/abi_smoke.cpp)
        target_link_libraries(yuuka_hip_abi_test PRIVATE yuuka_hip)
        if(CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
            target_compile_definitions(yuuka_hip_abi_test PRIVATE YUUKA_TEST_PACKED_HC_DOWN)
        endif()
        add_test(NAME hip_abi_smoke COMMAND yuuka_hip_abi_test)
        set_tests_properties(hip_abi_smoke PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_gemv_test tests/hip/gemv_test.cpp)
        target_link_libraries(yuuka_hip_gemv_test PRIVATE yuuka_hip)
        add_test(NAME hip_gemv_correctness COMMAND yuuka_hip_gemv_test)
        set_tests_properties(hip_gemv_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_ops_test tests/hip/ops_test.cpp)
        target_link_libraries(yuuka_hip_ops_test PRIVATE yuuka_hip)
        add_test(NAME hip_ops_correctness COMMAND yuuka_hip_ops_test)
        set_tests_properties(hip_ops_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_argmax_test tests/hip/argmax_test.cpp)
        target_link_libraries(yuuka_hip_argmax_test PRIVATE yuuka_hip)
        add_test(NAME hip_argmax_correctness COMMAND yuuka_hip_argmax_test)
        set_tests_properties(hip_argmax_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_gemm_test tests/hip/gemm_test.cpp)
        target_link_libraries(yuuka_hip_gemm_test PRIVATE yuuka_hip)
        add_test(NAME hip_gemm_correctness COMMAND yuuka_hip_gemm_test)
        set_tests_properties(hip_gemm_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_gemm_f16_test tests/hip/gemm_f16_test.cpp)
        target_link_libraries(yuuka_hip_gemm_f16_test PRIVATE yuuka_hip)
        add_test(NAME hip_gemm_f16_correctness COMMAND yuuka_hip_gemm_f16_test)
        set_tests_properties(hip_gemm_f16_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_gemm_f16_tile_invariance_test
            tests/hip/gemm_f16_tile_invariance_test.cpp)
        target_link_libraries(yuuka_hip_gemm_f16_tile_invariance_test PRIVATE yuuka_hip)
        add_test(NAME hip_gemm_f16_tile_invariance
            COMMAND yuuka_hip_gemm_f16_tile_invariance_test)
        set_tests_properties(hip_gemm_f16_tile_invariance PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_ssm_conv_f16_test tests/hip/ssm_conv_f16_test.cpp)
        target_link_libraries(yuuka_hip_ssm_conv_f16_test PRIVATE yuuka_hip)
        add_test(NAME hip_ssm_conv_f16_exact COMMAND yuuka_hip_ssm_conv_f16_test)
        set_tests_properties(hip_ssm_conv_f16_exact PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_prefill_wmma_test tests/hip/prefill_wmma_test.cpp)
        target_link_libraries(yuuka_hip_prefill_wmma_test PRIVATE yuuka_hip)
        add_test(NAME hip_prefill_wmma COMMAND yuuka_hip_prefill_wmma_test)
        set_tests_properties(hip_prefill_wmma PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_prefill_mmq_test tests/hip/prefill_mmq_test.cpp)
        target_link_libraries(yuuka_hip_prefill_mmq_test PRIVATE yuuka_hip)
        add_test(NAME hip_prefill_mmq COMMAND yuuka_hip_prefill_mmq_test)
        set_tests_properties(hip_prefill_mmq PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_prefill_blas_bf16_test
            tests/hip/prefill_blas_bf16_test.cpp)
        target_link_libraries(yuuka_hip_prefill_blas_bf16_test PRIVATE yuuka_hip)
        if(CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
            target_compile_definitions(yuuka_hip_prefill_blas_bf16_test PRIVATE
                                       YUUKA_DIRECT_BF16_WMMA)
        endif()
        add_test(NAME hip_prefill_blas_bf16 COMMAND yuuka_hip_prefill_blas_bf16_test)
        set_tests_properties(hip_prefill_blas_bf16 PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_prefill_attention_recurrent_test
            tests/hip/prefill_attention_recurrent_test.cpp)
        target_link_libraries(yuuka_hip_prefill_attention_recurrent_test PRIVATE yuuka_hip)
        add_test(NAME hip_prefill_attention_recurrent
                 COMMAND yuuka_hip_prefill_attention_recurrent_test)
        set_tests_properties(hip_prefill_attention_recurrent PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_lm_head_ws_test tests/hip/lm_head_ws_test.cpp)
        target_link_libraries(yuuka_hip_lm_head_ws_test PRIVATE yuuka_hip)
        add_test(NAME hip_lm_head_ws_correctness COMMAND yuuka_hip_lm_head_ws_test)
        set_tests_properties(hip_lm_head_ws_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_moe_grouped_ws_test tests/hip/moe_grouped_ws_test.cpp)
        target_link_libraries(yuuka_hip_moe_grouped_ws_test PRIVATE yuuka_hip)
        add_test(NAME hip_moe_grouped_ws_correctness COMMAND yuuka_hip_moe_grouped_ws_test)
        set_tests_properties(hip_moe_grouped_ws_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_paged_test tests/hip/paged_test.cpp)
        target_link_libraries(yuuka_hip_paged_test PRIVATE yuuka_hip)
        add_test(NAME hip_paged_graph_correctness COMMAND yuuka_hip_paged_test)
        set_tests_properties(hip_paged_graph_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_embedding_test tests/hip/embedding_test.cpp)
        target_link_libraries(yuuka_hip_embedding_test PRIVATE yuuka_hip)
        add_test(NAME hip_embedding_correctness COMMAND yuuka_hip_embedding_test)
        set_tests_properties(hip_embedding_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_moe_test tests/hip/moe_test.cpp)
        target_link_libraries(yuuka_hip_moe_test PRIVATE yuuka_hip)
        add_test(NAME hip_moe_correctness COMMAND yuuka_hip_moe_test)
        set_tests_properties(hip_moe_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_iq_moe_test tests/hip/iq_moe_test.cpp)
        target_link_libraries(yuuka_hip_iq_moe_test PRIVATE yuuka_hip)
        add_test(NAME hip_iq_moe_correctness COMMAND yuuka_hip_iq_moe_test)
        set_tests_properties(hip_iq_moe_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_moe_mmq_test tests/hip/moe_mmq_test.cpp)
        target_link_libraries(yuuka_hip_moe_mmq_test PRIVATE yuuka_hip)
        add_test(NAME hip_moe_mmq_correctness COMMAND yuuka_hip_moe_mmq_test)
        set_tests_properties(hip_moe_mmq_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_moe_f16_test tests/hip/moe_f16_test.cpp)
        target_link_libraries(yuuka_hip_moe_f16_test PRIVATE yuuka_hip)
        add_test(NAME hip_moe_f16_correctness COMMAND yuuka_hip_moe_f16_test)
        set_tests_properties(hip_moe_f16_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_moe_f16_tile_invariance_test
            tests/hip/moe_f16_tile_invariance_test.cpp)
        target_link_libraries(yuuka_hip_moe_f16_tile_invariance_test PRIVATE yuuka_hip)
        add_test(NAME hip_moe_f16_tile_invariance
            COMMAND yuuka_hip_moe_f16_tile_invariance_test)
        set_tests_properties(hip_moe_f16_tile_invariance PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_iq_moe_mmq_test tests/hip/iq_moe_mmq_test.cpp)
        target_link_libraries(yuuka_hip_iq_moe_mmq_test PRIVATE yuuka_hip)
        add_test(NAME hip_iq_moe_mmq_correctness COMMAND yuuka_hip_iq_moe_mmq_test)
        set_tests_properties(hip_iq_moe_mmq_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_deltanet_test tests/hip/deltanet_test.cpp)
        target_link_libraries(yuuka_hip_deltanet_test PRIVATE yuuka_hip)
        add_test(NAME hip_deltanet_correctness COMMAND yuuka_hip_deltanet_test)
        set_tests_properties(hip_deltanet_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_hc_test tests/hip/hc_test.cpp)
        target_link_libraries(yuuka_hip_hc_test PRIVATE yuuka_hip)
        if(CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
            target_compile_definitions(yuuka_hip_hc_test PRIVATE YUUKA_DIRECT_BF16_WMMA)
        endif()
        add_test(NAME hip_hc_correctness COMMAND yuuka_hip_hc_test)
        set_tests_properties(hip_hc_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_qsa_test tests/hip/qsa_test.cpp)
        target_link_libraries(yuuka_hip_qsa_test PRIVATE yuuka_hip)
        add_test(NAME hip_qsa_correctness COMMAND yuuka_hip_qsa_test)
        set_tests_properties(hip_qsa_correctness PROPERTIES SKIP_RETURN_CODE 77)

        if(CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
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

        add_executable(yuuka_hip_ple_test tests/hip/ple_test.cpp)
        target_link_libraries(yuuka_hip_ple_test PRIVATE yuuka_hip)
        add_test(NAME hip_ple_correctness COMMAND yuuka_hip_ple_test)
        set_tests_properties(hip_ple_correctness PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(yuuka_hip_host_ref_test tests/hip/host_ref_test.cpp)
        target_link_libraries(yuuka_hip_host_ref_test PRIVATE yuuka_hip)
        add_test(NAME hip_host_ref COMMAND yuuka_hip_host_ref_test)

        add_executable(yuuka_hip_plan_validation_test tests/hip/plan_validation_test.cpp)
        target_link_libraries(yuuka_hip_plan_validation_test PRIVATE yuuka_hip)
        add_test(NAME hip_plan_validation COMMAND yuuka_hip_plan_validation_test)
        set_tests_properties(hip_plan_validation PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
