# openmm-opt: the plugin library (libOpenMMOpt.so), built against the OpenMM installed in the Python environment
# (pip or conda) and installed into the openmm_opt package. Built by pip (scikit-build-core, pyproject.toml):
#   pip install --no-build-isolation .   # needs nvcc (CUDA 11.7 or later) and OpenMM in the same environment
# Settings (-C cmake.define.X=... with pip, -DX=... with cmake):
#   OPENMM_DIR                 OpenMM's prefix (its lib/ and include/); default: found from Python's openmm
#   CMAKE_CUDA_ARCHITECTURES   default: every GPU from Pascal (P100, TITAN Xp) on, PTX for newer ones
cmake_minimum_required(VERSION 3.24)
# (whether the GPU targets were chosen by whoever builds: read before project(), which sets CMAKE_CUDA_ARCHITECTURES to the
# compiler's default - sm_52 up to CUDA 12, sm_75 from CUDA 13 - so its value afterwards cannot tell a choice from a default)
if(DEFINED CMAKE_CUDA_ARCHITECTURES OR DEFINED ENV{CUDAARCHS})
    set(OMMOPT_ARCHS_GIVEN TRUE)
endif()
project(openmm_opt LANGUAGES CXX CUDA)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(CUDAToolkit REQUIRED)

# ---- OpenMM: its libraries and headers, from the openmm Python package's install
if(NOT OPENMM_DIR)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import openmm.version as v, os; print(os.path.dirname(v.openmm_library_path))"
                    OUTPUT_VARIABLE OPENMM_DIR OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "openmm-opt: could not import openmm with ${Python3_EXECUTABLE}; install OpenMM first or set OPENMM_DIR")
    endif()
endif()
find_path(OPENMM_INCLUDE_DIR openmm/cuda/CudaContext.h HINTS ${OPENMM_DIR}/include ${OPENMM_DIR}/../include NO_DEFAULT_PATH)
find_library(OPENMM_LIB OpenMM HINTS ${OPENMM_DIR}/lib ${OPENMM_DIR} NO_DEFAULT_PATH)
find_library(OPENMM_CUDA_LIB OpenMMCUDA HINTS ${OPENMM_DIR}/lib/plugins ${OPENMM_DIR}/plugins NO_DEFAULT_PATH)
if(NOT OPENMM_INCLUDE_DIR OR NOT OPENMM_LIB OR NOT OPENMM_CUDA_LIB)
    message(FATAL_ERROR "openmm-opt: OpenMM's headers (openmm/cuda/CudaContext.h), libOpenMM or its CUDA platform (libOpenMMCUDA) "
                        "not found under ${OPENMM_DIR}. Install an OpenMM with its CUDA platform and headers (conda-forge's openmm has both), or set OPENMM_DIR")
endif()
get_filename_component(OPENMM_LIB_DIR ${OPENMM_LIB} DIRECTORY)
get_filename_component(OPENMM_CUDA_LIB_DIR ${OPENMM_CUDA_LIB} DIRECTORY)
message(STATUS "openmm-opt: OpenMM ${OPENMM_DIR} (headers ${OPENMM_INCLUDE_DIR}), CUDA ${CUDAToolkit_VERSION}")
# the plugin links cuFFT from this toolkit, and OpenMM's environment carries its own: their major versions must agree
# (cuFFT's SONAME is the CUDA major less one: libcufft.so.10 is CUDA 11's, .11 CUDA 12's), or the plugin either fails to
# load or brings a second CUDA stack into the process. A conda env's runtime is found beside libOpenMM
file(GLOB env_cufft "${OPENMM_LIB_DIR}/libcufft.so.*")
if(env_cufft)
    list(GET env_cufft 0 env_cufft0)
    get_filename_component(env_cufft_name ${env_cufft0} NAME)
    string(REGEX MATCH "libcufft\\.so\\.([0-9]+)" _m ${env_cufft_name})
    math(EXPR want_cufft "${CUDAToolkit_VERSION_MAJOR} - 1")
    if(CMAKE_MATCH_1 AND NOT CMAKE_MATCH_1 EQUAL want_cufft)
        math(EXPR env_cuda "${CMAKE_MATCH_1} + 1")
        message(WARNING "openmm-opt: this nvcc is CUDA ${CUDAToolkit_VERSION} but OpenMM's environment has CUDA ${env_cuda}'s "
                        "cuFFT (${env_cufft_name} in ${OPENMM_LIB_DIR}). Build with a CUDA ${env_cuda}.x toolkit (on a cluster, "
                        "load a cuda/${env_cuda}.x module) so the plugin uses the environment's own CUDA libraries")
    endif()
endif()

# what this OpenMM has: the step hook (patches/openmm-step-hook.patch) and 8.6's barostat shears
file(READ ${OPENMM_INCLUDE_DIR}/openmm/kernels.h KERNELS_H)
string(FIND "${KERNELS_H}" "executeSteps" has_hook)
string(FIND "${KERNELS_H}" "scaleXY" has_shears)

# Older OpenMM (8.1, 8.2) lacks some of the API omm was written against.
# Each piece is detected and its fallback compiled in: no compute queues (CudaQueue.h) -> CudaContext::setCurrentStream
# for the graph capture; no ranged NonbondedForce copyParametersToContext; no barostat component count; no SymmetrySite.
set(OMMOPT_COMPAT "")
if(NOT EXISTS ${OPENMM_INCLUDE_DIR}/openmm/cuda/CudaQueue.h)
    list(APPEND OMMOPT_COMPAT OMMOPT_NO_QUEUE)
endif()
file(READ ${OPENMM_INCLUDE_DIR}/openmm/VirtualSite.h VSITE_H)
if(NOT VSITE_H MATCHES "class OPENMM_EXPORT SymmetrySite")
    list(APPEND OMMOPT_COMPAT OMMOPT_NO_SYMSITE)
endif()
if(NOT KERNELS_H MATCHES "const NonbondedForce& force, int firstParticle")
    list(APPEND OMMOPT_COMPAT OMMOPT_NO_RANGE_COPY)
endif()
if(NOT KERNELS_H MATCHES "const Force& barostat, int components")
    list(APPEND OMMOPT_COMPAT OMMOPT_NO_BARO_COMPONENTS)
endif()
if(OMMOPT_COMPAT)
    message(STATUS "openmm-opt: older OpenMM API, building with ${OMMOPT_COMPAT}")
endif()

# ---- GPU targets: machine code for Pascal..Hopper (P100, TITAN Xp and GTX 10, V100, RTX 20/30/40, A100, H100), PTX
# for anything newer (RTX 50: the driver compiles it on first use); with CUDA 12.8 or later, machine code for Blackwell
# too, and from CUDA 13 (which compiles nothing older than Turing) none for Pascal or Volta. A GPU a build has no code
# for runs OpenMM's own kernels (ommNoGpuCode, OmmForce.cu)
if(NOT OMMOPT_ARCHS_GIVEN)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
        set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
        set(CMAKE_CUDA_ARCHITECTURES
            60-real 61-real 70-real 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 11.8)
        set(CMAKE_CUDA_ARCHITECTURES 60-real 61-real 70-real 75-real 80-real 86-real 89-real 90-real 90-virtual)
    else()   # (CUDA 11.1-11.7: no Ada/Hopper machine code; their driver JIT-compiles the PTX)
        set(CMAKE_CUDA_ARCHITECTURES 60-real 61-real 70-real 75-real 80-real 86-real 86-virtual)
    endif()
endif()

# where the library finds OpenMM: first relative to itself (site-packages/openmm_opt/lib) - conda's $PREFIX/lib and
# lib/plugins, or a pip OpenMM's OpenMM.libs - so an environment moved or cloned (conda create --clone, conda-pack) still
# loads its own OpenMM; then the paths it was built against
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(ommopt_origin "@loader_path")
else()
    set(ommopt_origin "$ORIGIN")
endif()
set(OMMOPT_RPATH "${ommopt_origin}/../../../..;${ommopt_origin}/../../../../plugins;${ommopt_origin}/../../OpenMM.libs/lib;${ommopt_origin}/../../OpenMM.libs/lib/plugins;${OPENMM_LIB_DIR};${OPENMM_CUDA_LIB_DIR};${CUDAToolkit_LIBRARY_DIR}")
add_library(OpenMMOpt SHARED plugin/OmmForce.cu)
set_target_properties(OpenMMOpt PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17
                      CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON
                      INSTALL_RPATH "${OMMOPT_RPATH}")
target_include_directories(OpenMMOpt PRIVATE ${OPENMM_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/plugin ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(OpenMMOpt PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=-Wno-deprecated-declarations>)
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 11.2)   # (one GPU architecture per thread: one large source file)
    target_compile_options(OpenMMOpt PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>)
endif()
if(NOT has_hook EQUAL -1)
    target_compile_definitions(OpenMMOpt PRIVATE OMMOPT_HOOKS)
    message(STATUS "openmm-opt: OpenMM has the step hook: LangevinMiddleIntegrator runs omm's graphs too")
endif()
if(OMMOPT_COMPAT)
    target_compile_definitions(OpenMMOpt PRIVATE ${OMMOPT_COMPAT})
endif()
if(NOT has_shears EQUAL -1)
    target_compile_definitions(OpenMMOpt PRIVATE OMM_BAROSTAT_SHEARS)
endif()
target_link_libraries(OpenMMOpt PRIVATE ${OPENMM_LIB} ${OPENMM_CUDA_LIB} CUDA::cufft CUDA::cuda_driver)   # (cuda_driver: cuLaunchKernel, cuGetErrorName)
# a symbol left undefined fails the link (--no-undefined), and the library binds every symbol when loaded (-z now): a
# missing one is then an error OpenMM's plugin loader reports, not a crash at the first call
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(OpenMMOpt PRIVATE "LINKER:--no-undefined" "LINKER:-z,now")
endif()

if(DEFINED SKBUILD_PLATLIB_DIR)
    set(PY_DEST ${SKBUILD_PLATLIB_DIR})
else()
    set(PY_DEST ${CMAKE_INSTALL_PREFIX})
endif()
install(TARGETS OpenMMOpt LIBRARY DESTINATION ${PY_DEST}/openmm_opt/lib)
# the loader (python/openmm_opt_autoload.py) and the .pth that runs it at Python's start, beside the package
install(FILES python/openmm_opt_autoload.py python/openmm_opt.pth DESTINATION ${PY_DEST})
