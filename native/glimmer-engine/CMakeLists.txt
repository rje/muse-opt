cmake_minimum_required(VERSION 3.22)
project(glimmer_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GLIMMER_ENABLE_CUDA "Build CUDA kernels and GPU runtime" ON)
option(GLIMMER_ENABLE_PDL "Enable Hopper/Blackwell Programmatic Dependent Launch (PDL)" ON)
option(GLIMMER_BUILD_TOOLS "Build CLI inspection and benchmark tools" ON)

add_library(glimmer_core STATIC
    src/ptd_loader.cpp
    src/weight_archive.cpp
)
set_target_properties(glimmer_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(glimmer_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(MSVC)
    target_compile_options(glimmer_core PRIVATE /W4 /EHsc)
    target_compile_definitions(glimmer_core PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX)
else()
    target_compile_options(glimmer_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(GLIMMER_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    # Consumer Blackwell (RTX 5080/5090) requires explicit `sm_120a` so
    # `mxf4nvf4` block-scale MMA instructions compile cleanly without plain
    # `sm_120` `__trap()` stubs.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "120a")
    endif()

    add_library(glimmer_cuda STATIC
        src/marlin_sm120.cu
        src/marlin_repack.cu
        src/ops_sm120.cu
        src/dflash_sm120.cu
        src/vision_encoder.cu
    )
    target_include_directories(glimmer_cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(glimmer_cuda PUBLIC
        glimmer_core
        CUDA::cudart_static
    )
    set_target_properties(glimmer_cuda PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
    )
    if(GLIMMER_ENABLE_PDL)
        target_compile_definitions(glimmer_cuda PUBLIC GLIMMER_ENABLE_PDL=1)
    endif()
    target_compile_options(glimmer_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    )
    if(NOT MSVC)
        target_compile_options(glimmer_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
        )
    endif()
endif()

if(GLIMMER_BUILD_TOOLS)
    add_executable(ptd_inspect tools/ptd_inspect.cpp)
    target_link_libraries(ptd_inspect PRIVATE glimmer_core)

    if(GLIMMER_ENABLE_CUDA)
        add_executable(marlin_repack_bench tools/marlin_repack_bench.cpp)
        target_link_libraries(marlin_repack_bench PRIVATE glimmer_cuda)

        add_executable(glimmer_phase0_cli tools/glimmer_phase0_cli.cpp)
        target_link_libraries(glimmer_phase0_cli PRIVATE glimmer_cuda)

        add_library(glimmer_engine SHARED
            src/engine.cpp
        )
        target_compile_definitions(glimmer_engine PRIVATE GLIMMER_ENGINE_BUILD_SHARED=1)
        target_include_directories(glimmer_engine PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_link_libraries(glimmer_engine PRIVATE
            glimmer_cuda
        )
        if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(glimmer_engine PRIVATE -mavx2 -mfma)
        endif()

        add_executable(glimmer_spec_cli tools/glimmer_spec_cli.cpp)
        target_link_libraries(glimmer_spec_cli PRIVATE glimmer_cuda)

        add_executable(glimmer_c_api_test tools/glimmer_c_api_test.cpp)
        target_link_libraries(glimmer_c_api_test PRIVATE glimmer_engine)

        add_executable(vision_verify_cli tools/vision_verify_cli.cpp)
        target_link_libraries(vision_verify_cli PRIVATE glimmer_cuda)
    endif()
endif()
