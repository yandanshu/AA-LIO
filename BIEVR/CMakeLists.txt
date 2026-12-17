cmake_minimum_required(VERSION 3.16)
project(bievr_lio VERSION 0.0.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BUILD_SHARED_LIBS "Build bievr_lio as a shared library" ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# Core dependencies ONLY: Eigen3, TBB, GTSAM (LIORF backend), Ceres (ablation backend), ONNX Runtime.
# No PCL, no OpenMP, no libpng, no libtiff in the core LIO library.
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(GTSAM REQUIRED)
find_package(TBB REQUIRED)
find_package(glog QUIET)

set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime C++ release root")
if(NOT ONNXRUNTIME_ROOT)
  foreach(_ort_cand
      "${CMAKE_CURRENT_SOURCE_DIR}/../../../.deps/onnxruntime-linux-x64-1.19.2"
      "${CMAKE_BINARY_DIR}/../../.deps/onnxruntime-linux-x64-1.19.2")
    if(EXISTS "${_ort_cand}/include/onnxruntime_cxx_api.h")
      set(ONNXRUNTIME_ROOT "${_ort_cand}")
      break()
    endif()
  endforeach()
endif()
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h" OR
   NOT EXISTS "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
  message(FATAL_ERROR "ONNX Runtime C++ release missing: set ONNXRUNTIME_ROOT")
endif()

add_library(${PROJECT_NAME}
  src/axis_estimator.cpp
  src/bievr_map.cpp
  src/ceres_backend.cpp
  src/common.cpp
  src/imu_integrator.cpp
  src/inertial_factor.cpp
  src/intensity.cpp
  src/liorf_backend.cpp
  src/ls_optimizer.cpp
  src/onnx_context.cpp
  src/pipeline.cpp
  src/preprocess.cpp
  src/prior_factor.cpp
  src/semantic_filter.cpp
  src/synchronizer.cpp
  src/timing.cpp
  src/tunnel_classifier.cpp
  src/undistort.cpp
  src/utils.cpp
)
add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})

target_include_directories(${PROJECT_NAME} PRIVATE "${ONNXRUNTIME_ROOT}/include")
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

set_target_properties(${PROJECT_NAME} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
  INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib"
)
target_compile_options(${PROJECT_NAME} PUBLIC
  $<$<CXX_COMPILER_ID:GNU>:-fconcepts>
)
target_compile_options(${PROJECT_NAME} PRIVATE
  $<$<CONFIG:Release>:-O3>
)
target_compile_definitions(${PROJECT_NAME} PUBLIC MODE_LPP)

target_link_libraries(${PROJECT_NAME} PUBLIC
  Eigen3::Eigen
  Ceres::ceres
  gtsam
  TBB::tbb
  "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so"
)
if(glog_FOUND)
  target_link_libraries(${PROJECT_NAME} PUBLIC glog::glog)
endif()

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
option(BIEVR_BUILD_TESTS "Build core C++ unit tests" ON)
if(BIEVR_BUILD_TESTS)
  enable_testing()
  add_executable(bievr_core_tests tests/bievr_core_tests.cpp)
  target_link_libraries(bievr_core_tests PRIVATE ${PROJECT_NAME})
  set_target_properties(bievr_core_tests PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
  )
  add_test(NAME bievr_core_tests COMMAND bievr_core_tests)
endif()

# ---------------------------------------------------------------------------
# Install & export
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}Targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT ${PROJECT_NAME}Targets
  FILE ${PROJECT_NAME}Targets.cmake
  NAMESPACE ${PROJECT_NAME}::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)

set(BIEVR_LIO_HAS_GLOG ${glog_FOUND})
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/${PROJECT_NAME}Config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)
