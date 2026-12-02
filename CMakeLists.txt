cmake_minimum_required(VERSION 3.16)

project(autonomous_prediction_pipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED)

add_library(prediction_lib INTERFACE)
target_include_directories(prediction_lib INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(prediction_lib INTERFACE Eigen3::Eigen)

# Keep warning flags on project-owned targets so fetched third-party targets
# such as GoogleTest are not compiled under -Wconversion / -Wshadow.
if(MSVC)
  target_compile_options(prediction_lib INTERFACE /W4)
else()
  target_compile_options(prediction_lib INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wshadow
  )
endif()

option(PREDICTION_BUILD_EXAMPLES "Build demo and scenario executables" OFF)
option(PREDICTION_ENABLE_ONNX "Build the optional C++ ONNX Runtime predictor" OFF)

# OFF must not search for, include, link, or require ONNX Runtime. prediction_lib
# stays header-only with Eigen only. When ON, headers and the shared library are
# taken together from one SDK prefix: ONNXRUNTIME_ROOT (CMake or environment),
# then each CMAKE_PREFIX_PATH entry. A header from one prefix is never paired
# with a library from another. This project does not download binaries and does
# not treat a Python wheel as the C++ SDK.
if(PREDICTION_ENABLE_ONNX)
  if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime C/C++ SDK root")
  endif()
  set(_prediction_onnx_prefixes)
  if(ONNXRUNTIME_ROOT)
    list(APPEND _prediction_onnx_prefixes "${ONNXRUNTIME_ROOT}")
  endif()
  if(CMAKE_PREFIX_PATH)
    list(APPEND _prediction_onnx_prefixes ${CMAKE_PREFIX_PATH})
  endif()
  if(NOT _prediction_onnx_prefixes)
    message(FATAL_ERROR
      "PREDICTION_ENABLE_ONNX=ON but neither ONNXRUNTIME_ROOT nor CMAKE_PREFIX_PATH is set.\n"
      "Set -DONNXRUNTIME_ROOT=<sdk> to one ONNX Runtime C/C++ SDK that contains "
      "include/onnxruntime_cxx_api.h and lib/libonnxruntime.so.\n"
      "A Python onnxruntime wheel is not a C++ SDK. Configuration does not "
      "download binaries and does not silently disable ONNX.")
  endif()

  # Drop a previous mixed find_path/find_library cache if this tree was configured
  # before the single-prefix rule.
  unset(onnxruntime_INCLUDE_DIR CACHE)
  unset(onnxruntime_LIBRARY CACHE)

  set(_prediction_onnx_root "")
  set(_prediction_onnx_include "")
  set(_prediction_onnx_library "")
  set(_prediction_onnx_probes "")
  foreach(_prediction_onnx_prefix IN LISTS _prediction_onnx_prefixes)
    set(_prediction_onnx_header "${_prediction_onnx_prefix}/include/onnxruntime_cxx_api.h")
    set(_prediction_onnx_shared "")
    if(EXISTS "${_prediction_onnx_prefix}/lib/libonnxruntime.so")
      set(_prediction_onnx_shared "${_prediction_onnx_prefix}/lib/libonnxruntime.so")
    elseif(EXISTS "${_prediction_onnx_prefix}/lib64/libonnxruntime.so")
      set(_prediction_onnx_shared "${_prediction_onnx_prefix}/lib64/libonnxruntime.so")
    endif()
    set(_prediction_onnx_header_found FALSE)
    if(EXISTS "${_prediction_onnx_header}")
      set(_prediction_onnx_header_found TRUE)
    endif()
    if(_prediction_onnx_header_found AND _prediction_onnx_shared)
      set(_prediction_onnx_root "${_prediction_onnx_prefix}")
      set(_prediction_onnx_include "${_prediction_onnx_prefix}/include")
      set(_prediction_onnx_library "${_prediction_onnx_shared}")
      break()
    endif()
    if(NOT _prediction_onnx_shared)
      set(_prediction_onnx_shared "<missing lib/libonnxruntime.so and lib64/libonnxruntime.so>")
    endif()
    string(APPEND _prediction_onnx_probes
      "  ${_prediction_onnx_prefix}: header_exists=${_prediction_onnx_header_found}, "
      "library=${_prediction_onnx_shared}\n")
  endforeach()
  if(NOT _prediction_onnx_library)
    message(FATAL_ERROR
      "PREDICTION_ENABLE_ONNX=ON but no single SDK prefix contained both "
      "include/onnxruntime_cxx_api.h and lib/libonnxruntime.so (or lib64/).\n"
      "Searched, in order:\n${_prediction_onnx_probes}"
      "ONNXRUNTIME_ROOT='${ONNXRUNTIME_ROOT}' CMAKE_PREFIX_PATH='${CMAKE_PREFIX_PATH}'.\n"
      "Headers and the shared library are not combined across prefixes.\n"
      "A Python onnxruntime wheel is not a C++ SDK. Configuration does not "
      "download binaries and does not silently disable ONNX.")
  endif()
  message(STATUS "ONNX Runtime SDK: ${_prediction_onnx_root}")
  message(STATUS "ONNX Runtime include: ${_prediction_onnx_include}")
  message(STATUS "ONNX Runtime library: ${_prediction_onnx_library}")

  if(NOT TARGET onnxruntime::onnxruntime)
    add_library(onnxruntime::onnxruntime SHARED IMPORTED GLOBAL)
  endif()
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    IMPORTED_LOCATION "${_prediction_onnx_library}"
    INTERFACE_INCLUDE_DIRECTORIES "${_prediction_onnx_include}"
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_prediction_onnx_include}")

  add_library(prediction_onnx STATIC src/onnx_predictor.cpp)
  target_link_libraries(prediction_onnx PUBLIC prediction_lib)
  target_link_libraries(prediction_onnx PRIVATE onnxruntime::onnxruntime)
  target_compile_features(prediction_onnx PUBLIC cxx_std_17)
endif()

if(PREDICTION_BUILD_EXAMPLES)
  add_executable(bev_demo tools/run_bev_scenario.cpp)
  target_link_libraries(bev_demo PRIVATE prediction_lib Eigen3::Eigen)

  add_executable(waymo_benchmark tools/run_benchmark.cpp)
  target_link_libraries(waymo_benchmark PRIVATE prediction_lib Eigen3::Eigen)
  target_compile_definitions(waymo_benchmark PRIVATE
    PREDICTION_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
  if(PREDICTION_ENABLE_ONNX)
    target_link_libraries(waymo_benchmark PRIVATE prediction_onnx)
    target_compile_definitions(waymo_benchmark PRIVATE PREDICTION_ENABLE_ONNX=1)
  else()
    target_compile_definitions(waymo_benchmark PRIVATE PREDICTION_ENABLE_ONNX=0)
  endif()
endif()

enable_testing()
add_subdirectory(tests)
