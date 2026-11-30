cmake_minimum_required(VERSION 3.20)
project(PixelScaleHPC VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (MSVC)
    add_compile_options(/W4 /EHsc /utf-8 /O2)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)
endif()

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED)
find_package(OpenCV REQUIRED)

set(CORE_SOURCES
    src/core/ImageBuffer.cpp
    src/core/BatchProcessor.cpp
    src/filters/Kernel.cpp
    src/filters/ConvolutionEngine.cpp
    src/openmp/OpenMPEngine.cpp
    src/mpi/MPIEngine.cpp
    src/mpi/AdvancedMPIEngine.cpp
    src/io/MPIIOEngine.cpp
    src/utils/MemoryMonitor.cpp
    src/utils/CLIParser.cpp
)

add_library(pixelscale_core STATIC ${CORE_SOURCES})

target_include_directories(pixelscale_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MPI_CXX_INCLUDE_PATH}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(pixelscale_core PUBLIC
    MPI::MPI_CXX
    OpenMP::OpenMP_CXX
    ${OpenCV_LIBS}
)

if (WIN32)
    target_link_libraries(pixelscale_core PUBLIC psapi)
endif()

add_executable(pixelscale_engine src/main.cpp)
target_link_libraries(pixelscale_engine PRIVATE pixelscale_core)
set_target_properties(pixelscale_engine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(pixelscale_tests tests/unit/test_suite.cpp)
target_link_libraries(pixelscale_tests PRIVATE pixelscale_core)
set_target_properties(pixelscale_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

enable_testing()
add_test(NAME PixelScaleUnitAndParallelTests COMMAND pixelscale_tests)
