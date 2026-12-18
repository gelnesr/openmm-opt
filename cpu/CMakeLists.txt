# openmm-opt's CPU library (libOpenMMOptCPU), on its own while it is a prototype: C++ only, no CUDA.
#   cmake -S cpu -B cpu/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpu/build
# OpenMM (headers with openmm/cpu/CpuPlatform.h, libOpenMM, its CPU platform libOpenMMCPU) from Python's openmm, or
# OPENMM_DIR. The library uses the CPU platform's own classes, so it must be built against the OpenMM it runs with.
cmake_minimum_required(VERSION 3.18)
project(openmm_opt_cpu LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT OPENMM_DIR)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import openmm.version as v, os; print(os.path.dirname(v.openmm_library_path))"
                    OUTPUT_VARIABLE OPENMM_DIR OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "openmm-opt CPU: could not import openmm with ${Python3_EXECUTABLE}; set OPENMM_DIR")
    endif()
endif()
find_path(OPENMM_INCLUDE_DIR openmm/cpu/CpuPlatform.h HINTS ${OPENMM_DIR}/include ${OPENMM_DIR}/../include NO_DEFAULT_PATH)
find_library(OPENMM_LIB OpenMM HINTS ${OPENMM_DIR}/lib ${OPENMM_DIR} NO_DEFAULT_PATH)
find_library(OPENMM_CPU_LIB OpenMMCPU HINTS ${OPENMM_DIR}/lib/plugins ${OPENMM_DIR}/plugins NO_DEFAULT_PATH)
if(NOT OPENMM_INCLUDE_DIR OR NOT OPENMM_LIB OR NOT OPENMM_CPU_LIB)
    message(FATAL_ERROR "openmm-opt CPU: OpenMM's CPU platform headers (openmm/cpu/CpuPlatform.h), libOpenMM or libOpenMMCPU "
                        "not found under ${OPENMM_DIR}")
endif()
get_filename_component(OPENMM_LIB_DIR ${OPENMM_LIB} DIRECTORY)
get_filename_component(OPENMM_CPU_LIB_DIR ${OPENMM_CPU_LIB} DIRECTORY)
message(STATUS "openmm-opt CPU: OpenMM ${OPENMM_DIR} (headers ${OPENMM_INCLUDE_DIR})")
add_library(OpenMMOptCPU SHARED OmmCpu.cpp OmmCpuProlate.cpp OmmCpuIntegrate.cpp)
set_target_properties(OpenMMOptCPU PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON
                      BUILD_RPATH "${OPENMM_LIB_DIR};${OPENMM_CPU_LIB_DIR}")
target_include_directories(OpenMMOptCPU PRIVATE ${OPENMM_INCLUDE_DIR} ${OPENMM_INCLUDE_DIR}/openmm/reference ${OPENMM_INCLUDE_DIR}/openmm/cpu)
target_link_libraries(OpenMMOptCPU PRIVATE ${OPENMM_LIB} ${OPENMM_CPU_LIB})
target_compile_options(OpenMMOptCPU PRIVATE -O3 -Wno-deprecated-declarations)
# OpenMM's vector types (openmm/internal/vectorize.h) choose NEON on __ARM__/__ARM64__, which OpenMM's own build defines
# and compilers do not (without it they fall back to the portable emulation)
# OpenMM 8.2 on passes copyParametersToContext the range of changed particles and exceptions; 8.1 does not
file(READ ${OPENMM_INCLUDE_DIR}/openmm/kernels.h OPENMM_KERNELS_H)
string(FIND "${OPENMM_KERNELS_H}" "const NonbondedForce& force, int firstParticle" OMMCPU_RANGES_AT)
if(OMMCPU_RANGES_AT GREATER -1)
    target_compile_definitions(OpenMMOptCPU PRIVATE OMMCPU_COPY_RANGES)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    target_compile_definitions(OpenMMOptCPU PRIVATE __ARM64__)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86)$")
    # ... and SSE 4.1 on x86 (vectorize_sse.h's rounding and blends), as OpenMM's own build compiles its CPU platform
    target_compile_options(OpenMMOptCPU PRIVATE -msse4.1)
endif()
