cmake_minimum_required(VERSION 3.20)
project(VectorForge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VECTORFORGE_BUILD_TESTS "Build the test executable" ON)
option(VECTORFORGE_ENABLE_SANITIZERS "Enable address and undefined behaviour sanitizers" OFF)

add_library(vectorforge
    src/metrics.cpp
    src/storage.cpp
    src/exact_search.cpp
    src/ivf_index.cpp
    src/hnsw_index.cpp
    src/lsh_index.cpp
    src/persistence.cpp
)

target_include_directories(vectorforge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(vectorforge PRIVATE -Wall -Wextra -Wpedantic)

if(VECTORFORGE_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vectorforge PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(vectorforge PUBLIC -fsanitize=address,undefined)
endif()

add_executable(vectorforge_demo examples/demo.cpp)
target_link_libraries(vectorforge_demo PRIVATE vectorforge)

add_executable(vf_cli src/cli.cpp)
target_link_libraries(vf_cli PRIVATE vectorforge)

add_executable(vf_benchmark benchmarks/benchmark.cpp)
target_link_libraries(vf_benchmark PRIVATE vectorforge)

add_executable(vf_sweep benchmarks/sweep.cpp)
target_link_libraries(vf_sweep PRIVATE vectorforge)

if(VECTORFORGE_BUILD_TESTS)
    enable_testing()

    add_executable(vectorforge_tests tests/test_core.cpp)
    target_link_libraries(vectorforge_tests PRIVATE vectorforge)

    # Keep CHECK-style tests active even in Release builds.
    if(MSVC)
        target_compile_options(vectorforge_tests PRIVATE /UNDEBUG)
    else()
        target_compile_options(vectorforge_tests PRIVATE -UNDEBUG)
    endif()

    add_test(NAME vectorforge_tests COMMAND vectorforge_tests)
endif()
