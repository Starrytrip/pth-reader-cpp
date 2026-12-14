cmake_minimum_required(VERSION 3.24)
project(pth_reader VERSION 0.1.0 LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
  if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

option(PTH_READER_BUILD_TESTS "Build standalone pth_reader unit tests" ${PROJECT_IS_TOP_LEVEL})

add_library(pth_reader STATIC
  src/zip_archive.cpp
  src/tensor_materialize.cpp
  src/pickle_vm.cpp
  src/pth_reader.cpp
)
add_library(pth_reader::pth_reader ALIAS pth_reader)

target_compile_features(pth_reader PUBLIC cxx_std_23)
set_target_properties(pth_reader PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)

target_include_directories(pth_reader
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
  target_compile_options(pth_reader PRIVATE /utf-8 /permissive- /EHsc /W4 /wd4100 /wd4244 /wd4267 /wd4996)
  target_compile_definitions(pth_reader PRIVATE NOMINMAX)
else()
  target_compile_options(pth_reader PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(PTH_READER_BUILD_TESTS)
  if(PROJECT_IS_TOP_LEVEL)
    enable_testing()
  endif()
  add_executable(pth_reader_tests
    tests/pth_reader_tests.cpp
  )
  target_link_libraries(pth_reader_tests PRIVATE pth_reader::pth_reader)
  if(MSVC)
    target_compile_options(pth_reader_tests PRIVATE /utf-8 /permissive- /EHsc /W4 /wd4100 /wd4244 /wd4267 /wd4996)
    target_compile_definitions(pth_reader_tests PRIVATE NOMINMAX)
  else()
    target_compile_options(pth_reader_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME pth_reader_tests COMMAND pth_reader_tests)
endif()
