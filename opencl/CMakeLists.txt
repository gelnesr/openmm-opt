# openmm-opt's OpenCL library. pip builds it via the top-level CMakeLists.txt; on its own:
#   cmake -S opencl -B opencl/build -DCMAKE_BUILD_TYPE=Release && cmake --build opencl/build
# Build it against the OpenMM (8.3 or later) it runs with: from Python's openmm, or OPENMM_DIR.
cmake_minimum_required(VERSION 3.18)
project(openmm_opt_opencl LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT DEFINED OpenCL_ROOT AND DEFINED ENV{CONDA_PREFIX})
    set(OpenCL_ROOT $ENV{CONDA_PREFIX})   # a conda env's OpenCL first
endif()
find_package(OpenCL REQUIRED)
if(NOT OPENMM_DIR)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import openmm.version as v, os; print(os.path.dirname(v.openmm_library_path))"
                    OUTPUT_VARIABLE OPENMM_DIR OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "openmm-opt OpenCL: could not import openmm with ${Python3_EXECUTABLE}; set OPENMM_DIR")
    endif()
endif()
find_path(OPENMM_INCLUDE_DIR openmm/opencl/OpenCLContext.h HINTS ${OPENMM_DIR}/include ${OPENMM_DIR}/../include NO_DEFAULT_PATH)
find_library(OPENMM_LIB OpenMM HINTS ${OPENMM_DIR}/lib ${OPENMM_DIR} NO_DEFAULT_PATH)
find_library(OPENMM_OPENCL_LIB OpenMMOpenCL HINTS ${OPENMM_DIR}/lib/plugins ${OPENMM_DIR}/plugins NO_DEFAULT_PATH)
if(NOT OPENMM_INCLUDE_DIR OR NOT OPENMM_LIB OR NOT OPENMM_OPENCL_LIB)
    message(FATAL_ERROR "openmm-opt OpenCL: OpenMM's OpenCL platform headers, libOpenMM or libOpenMMOpenCL not found under ${OPENMM_DIR}")
endif()
# ComputeContext::createFFT and createSort: OpenMM 8.3
file(READ ${OPENMM_INCLUDE_DIR}/openmm/common/ComputeContext.h OMMCL_COMPUTE_CONTEXT_H)
string(FIND "${OMMCL_COMPUTE_CONTEXT_H}" "createFFT" OMMCL_HAS_FFT)
if(OMMCL_HAS_FFT EQUAL -1)
    message(FATAL_ERROR "openmm-opt OpenCL needs OpenMM 8.3 or later (ComputeContext::createFFT); found an older OpenMM under ${OPENMM_DIR}")
endif()
get_filename_component(OPENMM_LIB_DIR ${OPENMM_LIB} DIRECTORY)
get_filename_component(OPENMM_OPENCL_LIB_DIR ${OPENMM_OPENCL_LIB} DIRECTORY)
add_library(OpenMMOptOpenCL SHARED OmmOpenCL.cpp)
set_target_properties(OpenMMOptOpenCL PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
                      BUILD_RPATH "${OPENMM_LIB_DIR};${OPENMM_OPENCL_LIB_DIR}")
target_include_directories(OpenMMOptOpenCL PRIVATE ${OPENMM_INCLUDE_DIR} ${OPENMM_INCLUDE_DIR}/openmm/opencl)
target_compile_definitions(OpenMMOptOpenCL PRIVATE CL_TARGET_OPENCL_VERSION=120 CL_HPP_TARGET_OPENCL_VERSION=120
                           CL_HPP_MINIMUM_OPENCL_VERSION=120)
target_link_libraries(OpenMMOptOpenCL PRIVATE ${OPENMM_LIB} ${OPENMM_OPENCL_LIB} OpenCL::OpenCL)
target_compile_options(OpenMMOptOpenCL PRIVATE -O2 -Wno-deprecated-declarations)
