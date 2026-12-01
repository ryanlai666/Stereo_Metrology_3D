cmake_minimum_required(VERSION 3.24)
project(stereo3d_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)  # std::popcount
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  # dynamic CRT so the pybind11 module and gtest agree; C++ exceptions on; AVX2 auto-vectorisation
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  add_compile_options(/EHsc /W3 /arch:AVX2 /fp:precise)
else()
  add_compile_options(-Wall -Wextra -O3 -march=native)
endif()

option(STEREO3D_BUILD_TESTS "GoogleTest suite" ON)
option(STEREO3D_BUILD_PYTHON "pybind11 module stereo3d_cpp" ON)

find_package(OpenMP)

add_library(sgmcore STATIC src/sgm.cpp)
target_include_directories(sgmcore PUBLIC include)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sgmcore PUBLIC OpenMP::OpenMP_CXX)
endif()

if(STEREO3D_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(sgm_tests tests/test_sgm.cpp)
  target_link_libraries(sgm_tests PRIVATE sgmcore GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(sgm_tests DISCOVERY_TIMEOUT 60)
endif()

if(STEREO3D_BUILD_PYTHON)
  find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(stereo3d_cpp python/bindings.cpp)
  target_link_libraries(stereo3d_cpp PRIVATE sgmcore)
  # drop the module next to the Python package: `from stereo3d import stereo3d_cpp`
  add_custom_command(TARGET stereo3d_cpp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:stereo3d_cpp> ${CMAKE_CURRENT_SOURCE_DIR}/../src/stereo3d/)
endif()
