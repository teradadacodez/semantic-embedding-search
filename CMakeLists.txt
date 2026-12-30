cmake_minimum_required(VERSION 3.20)
project(vectorforge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VF_NATIVE "Tune the build for this computer's CPU" OFF)
option(VF_SANITIZE "Check memory and undefined-behaviour errors (GCC/Clang)" OFF)

add_library(vf_options INTERFACE)
if(MSVC)
  target_compile_options(vf_options INTERFACE /W4)
  if(VF_NATIVE)
    target_compile_options(vf_options INTERFACE /arch:AVX2)
  endif()
  if(VF_SANITIZE)
    message(FATAL_ERROR "VF_SANITIZE is only supported with GCC or Clang")
  endif()
else()
  target_compile_options(vf_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow)
  if(VF_NATIVE)
    target_compile_options(vf_options INTERFACE -march=native)
  endif()
  if(VF_SANITIZE)
    target_compile_options(vf_options INTERFACE
      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
    target_link_options(vf_options INTERFACE -fsanitize=address,undefined)
  endif()
endif()

add_library(vectorforge STATIC
  src/dataset_io.cpp
  src/distance.cpp
  src/flat_index.cpp
  src/input_checks.cpp
  src/ivf_index.cpp
  src/kmeans.cpp
  src/serialization.cpp
  src/topk.cpp
  src/vector_store.cpp
)
target_include_directories(vectorforge PUBLIC src)
target_link_libraries(vectorforge PUBLIC vf_options)

add_library(vf_commands STATIC cli/commands.cpp cli/options.cpp)
target_include_directories(vf_commands PUBLIC cli)
target_link_libraries(vf_commands PUBLIC vectorforge)

add_executable(vf cli/main.cpp)
target_link_libraries(vf PRIVATE vf_commands)

include(CTest)
if(BUILD_TESTING)
  foreach(name test_distance test_vector_store test_topk test_flat_index test_dataset_io test_kmeans test_ivf_index
               test_serialization)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE vectorforge)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
  add_executable(test_cli tests/test_cli.cpp)
  target_link_libraries(test_cli PRIVATE vf_commands)
  add_test(NAME test_cli COMMAND test_cli)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                    RESULT_VARIABLE numpy_missing OUTPUT_QUIET ERROR_QUIET)
    if(numpy_missing)
      message(STATUS "NumPy was not found, so test_app is left out")
    else()
      add_test(NAME test_app COMMAND ${Python3_EXECUTABLE} -B
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_app.py $<TARGET_FILE_DIR:vf>)
    endif()
  endif()
  add_executable(check_ground_truth tests/check_ground_truth.cpp)
  target_link_libraries(check_ground_truth PRIVATE vectorforge)
  add_executable(check_ivf_recall tests/check_ivf_recall.cpp)
  target_link_libraries(check_ivf_recall PRIVATE vectorforge)
endif()

option(VF_BENCHMARKS "Build the benchmark programs" ON)
if(VF_BENCHMARKS)
  add_library(vf_build_info INTERFACE)
  target_include_directories(vf_build_info INTERFACE benchmarks)
  target_compile_definitions(vf_build_info INTERFACE
    VF_BUILD_TYPE="$<CONFIG>" VF_NATIVE_BUILD="$<IF:$<BOOL:${VF_NATIVE}>,on,off>")

  add_executable(bench_distance benchmarks/bench_distance.cpp benchmarks/plain_distance.cpp)
  target_link_libraries(bench_distance PRIVATE vectorforge vf_build_info)

  add_library(vf_benchmark STATIC benchmarks/benchmark.cpp)
  target_link_libraries(vf_benchmark PUBLIC vf_commands vf_build_info)
  add_executable(bench_main benchmarks/bench_main.cpp)
  target_link_libraries(bench_main PRIVATE vf_benchmark)

  add_library(vf_design_checks STATIC benchmarks/design_checks.cpp)
  target_link_libraries(vf_design_checks PUBLIC vf_benchmark)
  add_executable(bench_design benchmarks/bench_design.cpp)
  target_link_libraries(bench_design PRIVATE vf_design_checks)

  if(BUILD_TESTING)
    add_executable(test_benchmark tests/test_benchmark.cpp)
    target_link_libraries(test_benchmark PRIVATE vf_benchmark)
    add_test(NAME test_benchmark COMMAND test_benchmark)
    add_executable(test_design_checks tests/test_design_checks.cpp)
    target_link_libraries(test_design_checks PRIVATE vf_design_checks)
    add_test(NAME test_design_checks COMMAND test_design_checks)
  endif()
endif()
