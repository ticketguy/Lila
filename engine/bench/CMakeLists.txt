cmake_minimum_required(VERSION 3.18)
project(lila_native_benchmark LANGUAGES C CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Native benchmark telemetry currently requires Linux /proc and POSIX dlopen.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_BUILD_RPATH "$ORIGIN;$ORIGIN/../lib")

set(LLAMA_CPP_SOURCE "" CACHE PATH "Unmodified upstream llama.cpp checkout")
set(LILA_LLAMA_CPP_COMMIT "d998c676ff463b1b8ad94ad7c0b905e281422fad" CACHE STRING "Pinned upstream revision")
if(NOT EXISTS "${LLAMA_CPP_SOURCE}/include/llama.h")
    message(FATAL_ERROR "Set LLAMA_CPP_SOURCE to the pinned upstream checkout; run build_native.py --fetch.")
endif()
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE}" rev-parse HEAD
    OUTPUT_VARIABLE LLAMA_ACTUAL_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE GIT_RESULT)
if(NOT GIT_RESULT EQUAL 0 OR NOT LLAMA_ACTUAL_COMMIT STREQUAL LILA_LLAMA_CPP_COMMIT)
    message(FATAL_ERROR "Upstream revision ${LLAMA_ACTUAL_COMMIT} does not match pin ${LILA_LLAMA_CPP_COMMIT}.")
endif()
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE}" diff --quiet HEAD
    RESULT_VARIABLE LLAMA_SOURCE_DIRTY)
if(NOT LLAMA_SOURCE_DIRTY EQUAL 0)
    message(FATAL_ERROR "Upstream llama.cpp has tracked edits; benchmark an unmodified checkout.")
endif()

# CPU-only native upstream backend; retain upstream repacking optimizations.
set(BUILD_SHARED_LIBS ON CACHE BOOL "Shared upstream libraries" FORCE)
set(GGML_NATIVE ON CACHE BOOL "Optimize for this CPU")
set(GGML_CPU_REPACK ON CACHE BOOL "Enable upstream CPU weight repacking")
set(GGML_BLAS OFF CACHE BOOL "External BLAS backend")
set(GGML_CUDA OFF CACHE BOOL "CUDA backend" FORCE)
set(GGML_HIP OFF CACHE BOOL "HIP backend" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "Vulkan backend" FORCE)
set(GGML_METAL OFF CACHE BOOL "Metal backend" FORCE)
set(GGML_SYCL OFF CACHE BOOL "SYCL backend" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "OpenCL backend" FORCE)
set(GGML_RPC OFF CACHE BOOL "RPC backend" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "Runtime backend modules" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Upstream test suite" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Upstream examples" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "Build upstream llama-bench" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Common code for upstream tools" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Server tool" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "Unified app" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "HTTP downloads" FORCE)
add_subdirectory("${LLAMA_CPP_SOURCE}" llama_cpp)

# Upstream assigns its own library output directory. Set target properties
# without changing any upstream source so the bundle is relocatable.
function(lila_library_outputs directory)
    get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        get_target_property(type "${target}" TYPE)
        if(type STREQUAL "SHARED_LIBRARY" OR type STREQUAL "MODULE_LIBRARY")
            set_target_properties("${target}" PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
        elseif(type STREQUAL "STATIC_LIBRARY")
            set_target_properties("${target}" PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
        endif()
    endforeach()
    get_property(children DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
    foreach(child IN LISTS children)
        lila_library_outputs("${child}")
    endforeach()
endfunction()
lila_library_outputs("${LLAMA_CPP_SOURCE}")

add_library(lila_native_bench SHARED native_bench.cpp)
target_include_directories(lila_native_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../asi")
target_link_libraries(lila_native_bench PRIVATE llama llama-common vendor::nlohmann ${CMAKE_DL_LIBS})
target_compile_options(lila_native_bench PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(lila_native_bench PRIVATE
    LILA_LLAMA_CPP_COMMIT="${LLAMA_ACTUAL_COMMIT}"
    LILA_NATIVE_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    LILA_GGML_NATIVE="$<BOOL:${GGML_NATIVE}>"
    LILA_GGML_BLAS="$<BOOL:${GGML_BLAS}>"
    LILA_GGML_REPACK="$<BOOL:${GGML_CPU_REPACK}>")
set_target_properties(lila_native_bench PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

add_executable(lila-bench-worker native_worker.cpp)
target_link_libraries(lila-bench-worker PRIVATE lila_native_bench)
target_compile_options(lila-bench-worker PRIVATE -Wall -Wextra -Wpedantic)

# Independent semantic check: compile the upstream example without edits.
# Its timings are not substituted for the monotonic-clock benchmark worker.
add_executable(lila-upstream-speculative-simple
    "${LLAMA_CPP_SOURCE}/examples/speculative-simple/speculative-simple.cpp")
target_link_libraries(lila-upstream-speculative-simple PRIVATE llama-common llama)
