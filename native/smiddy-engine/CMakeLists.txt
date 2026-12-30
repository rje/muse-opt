cmake_minimum_required(VERSION 3.22)
project(smiddy_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SMIDDY_ENABLE_CUDA "Build CUDA kernels and GPU runtime" ON)
option(SMIDDY_ENABLE_PDL "Enable Hopper/Blackwell Programmatic Dependent Launch (PDL)" ON)
option(SMIDDY_BUILD_TOOLS "Build CLI inspection and benchmark tools" ON)

add_library(smiddy_core STATIC
    src/ptd_loader.cpp
    src/weight_archive.cpp
)
set_target_properties(smiddy_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(smiddy_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(MSVC)
    target_compile_options(smiddy_core PRIVATE /W4 /EHsc)
    target_compile_definitions(smiddy_core PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX)
else()
    target_compile_options(smiddy_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(SMIDDY_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    # Consumer Blackwell (RTX 5080/5090) requires explicit `sm_120a` so
    # `mxf4nvf4` block-scale MMA instructions compile cleanly without plain
    # `sm_120` `__trap()` stubs.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "120a")
    endif()

    add_library(smiddy_cuda STATIC
        src/marlin_sm120.cu
        src/marlin_repack.cu
        src/ops_sm120.cu
        src/dflash_sm120.cu
        src/vision_encoder.cu
        src/generic_ops.cu
    )
    target_include_directories(smiddy_cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(smiddy_cuda PUBLIC
        smiddy_core
        CUDA::cudart_static
    )
    set_target_properties(smiddy_cuda PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
    )
    if(SMIDDY_ENABLE_PDL)
        target_compile_definitions(smiddy_cuda PUBLIC SMIDDY_ENABLE_PDL=1)
    endif()
    target_compile_options(smiddy_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    )
    if(NOT MSVC)
        target_compile_options(smiddy_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
        )
    endif()
endif()

if(SMIDDY_BUILD_TOOLS)
    add_executable(ptd_inspect tools/ptd_inspect.cpp)
    target_link_libraries(ptd_inspect PRIVATE smiddy_core)

    add_executable(weight_archive_test tools/weight_archive_test.cpp)
    target_link_libraries(weight_archive_test PRIVATE smiddy_core)

    if(SMIDDY_ENABLE_CUDA)
        add_executable(marlin_repack_bench tools/marlin_repack_bench.cpp)
        target_link_libraries(marlin_repack_bench PRIVATE smiddy_cuda)

        add_executable(smiddy_phase0_cli tools/smiddy_phase0_cli.cpp)
        target_link_libraries(smiddy_phase0_cli PRIVATE smiddy_cuda)

        add_library(smiddy_engine SHARED
            src/engine.cpp
            src/generic_engine.cpp
            src/runtime/weights.cpp
            src/runtime/kv_store.cpp
            src/runtime/mixers.cpp
            src/runtime/ffn.cpp
            src/runtime/hyper_conn.cpp
            src/runtime/ple.cpp
            src/runtime/drafters.cpp
            src/runtime/model_builder.cpp
            src/cpu_nvfp4.cpp
        )
        target_compile_definitions(smiddy_engine PRIVATE SMIDDY_ENGINE_BUILD_SHARED=1)
        target_include_directories(smiddy_engine PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_include_directories(smiddy_engine PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(smiddy_engine PRIVATE
            smiddy_cuda
        )
        if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(smiddy_engine PRIVATE -mavx2 -mfma)
        endif()

        add_executable(smiddy_spec_cli tools/smiddy_spec_cli.cpp)
        target_link_libraries(smiddy_spec_cli PRIVATE smiddy_cuda)

        add_executable(smiddy_c_api_test tools/smiddy_c_api_test.cpp)
        target_link_libraries(smiddy_c_api_test PRIVATE smiddy_engine)

        add_executable(vision_verify_cli tools/vision_verify_cli.cpp)
        target_link_libraries(vision_verify_cli PRIVATE smiddy_cuda)

        add_executable(generic_ops_test tools/generic_ops_test.cu)
        target_link_libraries(generic_ops_test PRIVATE smiddy_cuda)
    endif()
endif()
