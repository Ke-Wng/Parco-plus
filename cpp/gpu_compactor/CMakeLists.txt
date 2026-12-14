cmake_minimum_required(VERSION 3.30.4)
project(gpu_compactor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(_gpu_compactor_cuda_architectures "")
set(_gpu_compactor_explicit_architectures OFF)
if(DEFINED ENV{GPU_COMPACTOR_CUDA_ARCHITECTURES} AND NOT "$ENV{GPU_COMPACTOR_CUDA_ARCHITECTURES}" STREQUAL "")
    set(_gpu_compactor_cuda_architectures "$ENV{GPU_COMPACTOR_CUDA_ARCHITECTURES}")
    set(_gpu_compactor_explicit_architectures ON)
elseif(DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    set(_gpu_compactor_cuda_architectures "$ENV{CUDAARCHS}")
    set(_gpu_compactor_explicit_architectures ON)
else()
    set(_gpu_compactor_cuda_architectures native)
endif()

# CMake may otherwise default to an old architecture (for example sm_52),
# which forces PTX JIT on newer GPUs and can fail at runtime.
# Explicit environment selections must also replace a cached native selection.
if(_gpu_compactor_explicit_architectures
   OR NOT DEFINED CMAKE_CUDA_ARCHITECTURES
   OR CMAKE_CUDA_ARCHITECTURES STREQUAL ""
   OR CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
    set(CMAKE_CUDA_ARCHITECTURES "${_gpu_compactor_cuda_architectures}" CACHE STRING "CUDA architectures for gpu_compactor" FORCE)
endif()
message(STATUS "gpu_compactor CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
unset(_gpu_compactor_cuda_architectures)
unset(_gpu_compactor_explicit_architectures)

find_package(cudf CONFIG REQUIRED)
find_package(Arrow CONFIG REQUIRED)
find_package(kvikio CONFIG REQUIRED)
set(GPU_COMPACTOR_SOURCES
    src/gpu_compactor.cpp
    src/gds_io.hpp
    src/gds_read.cpp
    src/gds_write.cpp
    src/gpu_compactor_internal.hpp
    src/partition_executor.cpp
    src/job_executor.cpp
    src/merge_and_dedup.cu
    src/decode_memcomparable.cu
    src/fused_postings_builder.cu
)

add_library(gpu_compactor SHARED ${GPU_COMPACTOR_SOURCES})

target_include_directories(gpu_compactor PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(gpu_compactor PRIVATE cudf::cudf Arrow::arrow_shared kvikio::kvikio)
target_compile_definitions(
    gpu_compactor
    PRIVATE
        GPU_COMPACTOR_ENABLE_CUDF=1
        THRUST_FORCE_64_BIT_OFFSET_TYPE=1
)
target_compile_options(gpu_compactor PRIVATE -U THRUST_FORCE_32_BIT_OFFSET_TYPE)

if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(gpu_compactor PROPERTIES
        BUILD_RPATH "$ENV{CONDA_PREFIX}/lib"
        INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib"
    )
endif()

install(TARGETS gpu_compactor DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)

option(GPU_COMPACTOR_BUILD_TESTS "Build focused compaction correctness tests" OFF)
if(GPU_COMPACTOR_BUILD_TESTS)
    enable_testing()
    add_executable(gpu_compactor_merge_test tests/merge_test.cpp)
    target_include_directories(gpu_compactor_merge_test PRIVATE src)
    target_link_libraries(gpu_compactor_merge_test PRIVATE gpu_compactor cudf::cudf Arrow::arrow_shared)
    if(DEFINED ENV{CONDA_PREFIX})
        target_link_directories(gpu_compactor_merge_test PRIVATE "$ENV{CONDA_PREFIX}/lib")
    endif()
    add_test(NAME gpu_compactor_merge_test COMMAND gpu_compactor_merge_test)
endif()

option(GPU_COMPACTOR_BUILD_KEY_ORDERING_BENCHMARK "Build the E7 GPU computation benchmark" OFF)
if(GPU_COMPACTOR_BUILD_KEY_ORDERING_BENCHMARK)
    find_package(OpenSSL REQUIRED)
    add_executable(gpu_key_ordering_benchmark
        benchmarks/key_ordering.cpp
        src/merge_and_dedup.cu
        src/decode_memcomparable.cu
    )
    target_include_directories(gpu_key_ordering_benchmark PRIVATE src)
    target_compile_definitions(gpu_key_ordering_benchmark PRIVATE
        GPU_COMPACTOR_KEY_ORDERING_BENCHMARK=1 THRUST_FORCE_64_BIT_OFFSET_TYPE=1)
    target_compile_options(gpu_key_ordering_benchmark PRIVATE -U THRUST_FORCE_32_BIT_OFFSET_TYPE)
    target_link_libraries(gpu_key_ordering_benchmark PRIVATE cudf::cudf Arrow::arrow_shared OpenSSL::Crypto)
    if(DEFINED ENV{CONDA_PREFIX})
        target_link_directories(gpu_key_ordering_benchmark PRIVATE "$ENV{CONDA_PREFIX}/lib")
        set_target_properties(gpu_key_ordering_benchmark PROPERTIES BUILD_RPATH "$ENV{CONDA_PREFIX}/lib")
    endif()
endif()
