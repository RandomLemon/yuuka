cmake_minimum_required(VERSION 3.20)
project(yuuka LANGUAGES C CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(YUUKA_BUILD_TESTS "Build native tests" ON)
option(YUUKA_BUILD_BENCH "Build native hardware benchmarks" ON)
option(YUUKA_BUILD_PROTOTYPES "Build one-off prototype and isolation gates" OFF)
option(YUUKA_ENABLE_HIP "Build the HIP backend" ON)

if(YUUKA_ENABLE_HIP)
    # Use an explicitly selected ROCm installation (ROCM_PATH or
    # CMAKE_PREFIX_PATH) instead of globbing /opt/rocm/*; a host may have
    # several side-by-side installs and discovery order must not choose one.
    if(DEFINED ENV{ROCM_PATH})
        list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
    elseif(EXISTS "/opt/rocm/lib/cmake/hip")
        # Conventional single-layout install; an explicit ROCM_PATH or
        # CMAKE_PREFIX_PATH entry still takes precedence.
        list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
    endif()
    find_package(hip REQUIRED)
    find_package(rocblas REQUIRED)
    find_package(rocwmma REQUIRED)
    # Pin the toolchain version the numerics and performance measurements are
    # bound to (docs/hardware.md: ROCm 10.1 layout, HIP 7.16.26385).
    set(YUUKA_REQUIRED_HIP_VERSION "7.16.26385")
    if(DEFINED hip_VERSION)
        set(_yuuka_hip_version "${hip_VERSION}")
    elseif(DEFINED HIP_VERSION)
        set(_yuuka_hip_version "${HIP_VERSION}")
    else()
        message(FATAL_ERROR
                "yuuka: hip package did not report hip_VERSION/HIP_VERSION; requiring HIP ${YUUKA_REQUIRED_HIP_VERSION} (ROCm 10.1). Point ROCM_PATH or CMAKE_PREFIX_PATH at the pinned ROCm installation.")
    endif()
    if(_yuuka_hip_version VERSION_LESS YUUKA_REQUIRED_HIP_VERSION)
        message(FATAL_ERROR
                "yuuka: resolved HIP version ${_yuuka_hip_version} is older than the required ${YUUKA_REQUIRED_HIP_VERSION} (ROCm 10.1); point ROCM_PATH or CMAKE_PREFIX_PATH at the pinned ROCm installation")
    endif()
    message(STATUS "yuuka: HIP version ${_yuuka_hip_version} (minimum ${YUUKA_REQUIRED_HIP_VERSION})")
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
    # lifecycle, plan, graph, and schema assertion units carry the device/plan
    # C ABI and its compile-time layout checks.
    set(_yuuka_bridge_sources
        backend/hip/bridge/bridge_lifecycle.cpp
        backend/hip/bridge/bridge_plan.cpp
        backend/hip/bridge/bridge_graph.cpp
        backend/hip/bridge/bridge_schema_asserts.cpp
        backend/hip/bridge/bridge_common.cpp
        backend/hip/bridge/bridge_gemv.cpp
        backend/hip/bridge/bridge_gemm.cpp
        backend/hip/bridge/bridge_batch.cpp
        backend/hip/bridge/bridge_ops.cpp
        backend/hip/bridge/bridge_attention.cpp
        backend/hip/bridge/bridge_moe.cpp
        backend/hip/bridge/bridge_hc.cpp
        backend/hip/bridge/quant_traits.cpp
    )
    set_source_files_properties(${_yuuka_bridge_sources} PROPERTIES LANGUAGE HIP)

    # The five measured feature paths below are gfx1151-only. The architecture
    # list may be a list, `native`, or unset; resolve native/unset host agents via
    # rocm_agent_enumerator so membership testing works for all three forms.
    set(_yuuka_arch_list "${CMAKE_HIP_ARCHITECTURES}")
    if(NOT _yuuka_arch_list OR _yuuka_arch_list STREQUAL "native")
        find_program(YUUKA_ROCM_AGENT_ENUMERATOR rocm_agent_enumerator
                     HINTS "${CMAKE_HIP_COMPILER_ROCM_ROOT}/bin" "/opt/rocm/bin" "$ENV{ROCM_PATH}/bin")
        if(YUUKA_ROCM_AGENT_ENUMERATOR)
            execute_process(COMMAND "${YUUKA_ROCM_AGENT_ENUMERATOR}"
                            OUTPUT_VARIABLE _yuuka_agents
                            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            string(STRIP "${_yuuka_agents}" _yuuka_agents)
            string(REGEX REPLACE "[\r\n]+" ";" _yuuka_arch_list "${_yuuka_agents}")
        endif()
    endif()
    set(_yuuka_gfx1151 OFF)
    if("${_yuuka_arch_list}" MATCHES "(^|;)gfx1151(;|$)")
        set(_yuuka_gfx1151 ON)
    endif()
    # A portable HIP build is an explicit opt-out. Without gfx1151 the measured
    # feature paths below are compiled out, and the native suite then validates
    # the portable kernels instead of the ones the reference part ships, so a
    # build that is not the reference part has to say so instead of warning.
    option(YUUKA_ALLOW_PORTABLE_HIP
           "Build HIP without the gfx1151 measured feature paths" OFF)
    if(NOT _yuuka_gfx1151)
        set(_yuuka_missing_gfx1151
            "yuuka: gfx1151 is not in resolved HIP architectures '${_yuuka_arch_list}' (CMAKE_HIP_ARCHITECTURES='${CMAKE_HIP_ARCHITECTURES}'); compiled out: packed HC down, direct FP16 WMMA, direct BF16 WMMA, the QSA packed tile, the GDN K4 row tile, and the MoE J16 split waves")
        if(YUUKA_ALLOW_PORTABLE_HIP)
            message(WARNING "${_yuuka_missing_gfx1151}")
        else()
            message(FATAL_ERROR
                    "${_yuuka_missing_gfx1151}. Configure with -DCMAKE_HIP_ARCHITECTURES=gfx1151, or -DYUUKA_ALLOW_PORTABLE_HIP=ON to accept a portable build.")
        endif()
    endif()
    # Target-scoped interface definition set shared by the library and any
    # target that compiles the same kernel sources directly, avoiding
    # source-file COMPILE_DEFINITIONS property overwrites.
    if(_yuuka_gfx1151)
        add_library(yuuka_gfx1151_features INTERFACE)
        target_compile_definitions(yuuka_gfx1151_features INTERFACE
            YUUKA_MOE_J16_SPLIT_WAVES
            YUUKA_QSA_WAVE_SCORES
            YUUKA_QSA_PACKED
            YUUKA_DIRECT_FP16_WMMA
            YUUKA_DIRECT_BF16_WMMA
            YUUKA_GDN_K4_ROW_TILE)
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
    if(_yuuka_gfx1151)
        target_link_libraries(yuuka_hip PRIVATE yuuka_gfx1151_features)
    endif()
    # Hide internal C++ launchers across both bridge and HIP-compiled sources.
    # HIP still emits default-visibility kernel-handle and __hip_cuid data
    # objects, so the linker version script is the authoritative C ABI export
    # filter and keeps only yuuka_* functions dynamic.
    target_compile_options(yuuka_hip PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
    target_link_options(yuuka_hip PRIVATE
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge/yuuka_hip.map")
    set_target_properties(yuuka_hip PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge/yuuka_hip.map"
    )
    install(TARGETS yuuka_hip LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    # yuuka_hip.h includes yuuka_types.h, so both are installed together under
    # include/yuuka/. Installed library rpath never embeds source/build paths.
    install(FILES backend/hip/bridge/yuuka_hip.h backend/hip/bridge/yuuka_types.h
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/yuuka)
    set_target_properties(yuuka_hip PROPERTIES INSTALL_RPATH_USE_LINK_PATH FALSE)

    # Generate both an installable pkg-config file (relocatable via pcfiledir)
    # and a build-tree pkg-config file for custom build directories.
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge/yuuka_hip.h" _yuuka_hdr_text)
    string(REGEX MATCH "#define YUUKA_HIP_ABI_VERSION ([0-9]+)" _yuuka_abi_match "${_yuuka_hdr_text}")
    set(YUUKA_PC_VERSION "${CMAKE_MATCH_1}")
    if(CMAKE_INSTALL_LIBDIR STREQUAL "lib64")
        set(YUUKA_PC_REL_LIBDIR "lib64")
    else()
        set(YUUKA_PC_REL_LIBDIR "lib")
    endif()
    set(YUUKA_PC_LIBDIR "\${prefix}/${YUUKA_PC_REL_LIBDIR}")
    set(YUUKA_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    set(YUUKA_PC_LIBS "-L\${libdir} -lyuuka_hip")
    set(YUUKA_PC_CFLAGS "-I\${includedir} -I\${includedir}/yuuka")
    set(YUUKA_PC_PREFIX_REL "\${pcfiledir}/../..")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/yuuka_hip.pc.in"
                   "${CMAKE_BINARY_DIR}/pkgconfig-install/yuuka_hip.pc" @ONLY)
    install(FILES "${CMAKE_BINARY_DIR}/pkgconfig-install/yuuka_hip.pc"
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

    set(YUUKA_PC_PREFIX_REL "${CMAKE_CURRENT_SOURCE_DIR}")
    set(YUUKA_PC_LIBDIR "${CMAKE_BINARY_DIR}")
    set(YUUKA_PC_INCLUDEDIR "${CMAKE_CURRENT_SOURCE_DIR}/backend/hip/bridge")
    set(YUUKA_PC_LIBS "-L\${libdir} -lyuuka_hip -Wl,-rpath,\${libdir}")
    set(YUUKA_PC_CFLAGS "-I\${includedir}")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/yuuka_hip.pc.in"
                   "${CMAKE_BINARY_DIR}/pkgconfig/yuuka_hip.pc" @ONLY)

    # The native benchmarks and tests share the host reference and harness
    # headers under tests/hip.
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/tests/hip)

    if(YUUKA_BUILD_BENCH)
        add_executable(yuuka_hardware_probe bench/hip/hardware_probe.hip)
        target_link_libraries(yuuka_hardware_probe PRIVATE hip::device roc::rocblas roc::rocwmma)

        add_executable(yuuka_prefill_sweep bench/hip/prefill_sweep.cpp)
        target_link_libraries(yuuka_prefill_sweep PRIVATE yuuka_hip)

        add_executable(yuuka_moe_sweep bench/hip/moe_sweep.cpp)
        target_link_libraries(yuuka_moe_sweep PRIVATE yuuka_hip)

        add_executable(yuuka_gemv_decode_sweep bench/hip/gemv_decode_sweep.cpp)
        target_link_libraries(yuuka_gemv_decode_sweep PRIVATE yuuka_hip)

        add_executable(yuuka_deltanet_sweep bench/hip/deltanet_sweep.hip)
        target_link_libraries(yuuka_deltanet_sweep PRIVATE hip::device)

        # One-off instruction and HC-down isolation probes are not part of the
        # runtime or default CI build; pass -DYUUKA_BUILD_PROTOTYPES=ON to build
        # them explicitly.
        if(YUUKA_BUILD_PROTOTYPES)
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
                target_link_libraries(yuuka_hc_down_isolation PRIVATE yuuka_gfx1151_features)
            endif()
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

        yuuka_add_hip_test(yuuka_hip_gemv_test hip_gemv_correctness tests/hip/gemv_test.cpp)

        yuuka_add_hip_test(yuuka_hip_ops_test hip_ops_correctness tests/hip/ops_test.cpp)

        yuuka_add_hip_test(yuuka_hip_dequant_f16_plan_test hip_dequant_f16_plan
                           tests/hip/dequant_f16_plan_test.cpp)

        yuuka_add_hip_test(yuuka_hip_validator_field_coverage_test
                           hip_validator_field_coverage
                           tests/hip/validator_field_coverage_test.cpp)

        yuuka_add_hip_test(yuuka_hip_op_field_attr_test hip_op_field_attr
                           tests/hip/op_field_attr_test.cpp)

        yuuka_add_hip_test(yuuka_hip_attention_wmma_eligibility_test
                           hip_attention_wmma_eligibility
                           tests/hip/attention_wmma_eligibility_test.cpp)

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
                YUUKA_TEST_QSA_SPARSE_F16)
            target_link_libraries(yuuka_hip_qsa_sparse_f16_test PRIVATE hip::device roc::rocwmma yuuka_gfx1151_features)
            add_test(NAME hip_qsa_sparse_f16_exact COMMAND yuuka_hip_qsa_sparse_f16_test)
            set_tests_properties(hip_qsa_sparse_f16_exact PROPERTIES SKIP_RETURN_CODE 77)
        endif()

        yuuka_add_hip_test(yuuka_hip_ple_test hip_ple_correctness tests/hip/ple_test.cpp)

        yuuka_add_hip_test(yuuka_hip_host_ref_test hip_host_ref tests/hip/host_ref_test.cpp)

        yuuka_add_hip_test(yuuka_hip_plan_validation_test hip_plan_validation tests/hip/plan_validation_test.cpp)

        yuuka_add_hip_test(yuuka_hip_plan_parallel_test hip_plan_parallel tests/hip/plan_parallel_test.cpp)
        yuuka_add_hip_test(yuuka_hip_plan_lifetime_test hip_plan_lifetime tests/hip/plan_lifetime_test.cpp)
        target_link_libraries(yuuka_hip_plan_lifetime_test PRIVATE hip::host)
        yuuka_add_hip_test(yuuka_hip_plan_span_validation_test hip_plan_span_validation
            tests/hip/plan_span_validation_test.cpp)
        target_link_libraries(yuuka_hip_plan_span_validation_test PRIVATE hip::host)

        yuuka_add_hip_test(yuuka_hip_route_test hip_route_correctness tests/hip/route_test.cpp)

        # GPU tiering for PR CI: label the slowest prefill/QSA kernels suites so
        # PR runs can execute the fast tier (-LE slow) while nightly/manual and
        # release gates run the complete unfiltered set.
        foreach(slow_test IN ITEMS
            hip_prefill_mmq
            hip_qsa_sparse_f16_exact
            hip_prefill_blas_bf16
            hip_moe_f16_correctness
            hip_prefill_wmma
            hip_qsa_correctness
            hip_gemm_f16_correctness)
            if(TEST ${slow_test})
                set_tests_properties(${slow_test} PROPERTIES LABELS slow)
            endif()
        endforeach()
    endif()
endif()
