cmake_minimum_required(VERSION 3.20)
project(vectorforge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Timings from an unoptimised build are meaningless, so default to Release.
# Visual Studio picks its configuration at build time (--config) instead.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VF_NATIVE "Tune the build for this computer's CPU" OFF)
option(VF_SANITIZE "Check memory and undefined-behaviour errors (GCC/Clang)" OFF)

# Settings shared by the library and everything linked to it.
add_library(vf_options INTERFACE)
if(MSVC)
  target_compile_options(vf_options INTERFACE /W4)
  if(VF_NATIVE)
    # MSVC has no "this CPU" switch. AVX2 needs a CPU that supports it.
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
  src/distance.cpp
  src/vector_store.cpp
)
target_include_directories(vectorforge PUBLIC src)
target_link_libraries(vectorforge PUBLIC vf_options)

include(CTest)
if(BUILD_TESTING)
  foreach(name test_distance test_vector_store)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE vectorforge)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
endif()
