# Installing openmm-opt

[← back to the README](../README.md)

## What you need

| | |
|---|---|
| **GPU** | NVIDIA, Pascal (P100, TITAN Xp, GTX 10: sm_60) or newer. Tested on P100, TITAN Xp, V100, A100 and H100. |
| **OpenMM** | 8.1 or later, with its CUDA platform and C++ headers (conda-forge's `openmm` has both). |
| **CUDA toolkit** | `nvcc` 11.7 or later, the same major version as your environment's CUDA runtime (the build checks). |
| **Host compiler** | a gcc that your `nvcc` accepts: gcc 11 or older for CUDA 11.x, up to 12 for CUDA 12.0. |
| **Build tools** | CMake 3.24+ and `scikit-build-core`. |

OpenMM must be installed **before** openmm-opt: the plugin is compiled against the OpenMM in your environment, the
one it will load into.

There's no need to upgrade an existing OpenMM. The build checks which API your OpenMM has and compiles the matching
code (on 8.1/8.2: OpenMM's stream in place of the newer compute queues, no `SymmetrySite`, the older barostat and, on
8.1, the older `copyParametersToContext` signature).

## Install

```bash
conda install -c conda-forge openmm                  # OpenMM, if you don't have it (8.1 or later)
pip install scikit-build-core "cmake>=3.24"          # needed to compile the plugin
pip install --no-build-isolation git+https://github.com/gelnesr/openmm-opt.git
```

`--no-build-isolation` makes the plugin build against the OpenMM in your environment.

conda-forge's `cudatoolkit` has no `nvcc`: on a cluster, load a CUDA module of the same major version as the
environment's runtime. The compiler is only needed to build; the plugin then runs on the environment's own CUDA
libraries.

## Reinstall or update

```bash
pip install --no-build-isolation --no-cache-dir --force-reinstall --no-deps git+https://github.com/gelnesr/openmm-opt.git@main
```

`--no-cache-dir` stops pip from reusing a wheel built from an older commit, and `--no-deps` leaves your OpenMM alone.

## Building from a clone

To change the code, clone the repository and install from it:

```bash
pip install --no-build-isolation .
```

A full build compiles one large file for several GPU architectures and takes a few minutes. For a quicker build for
one GPU, name its architecture (80 = A100, 90 = H100):

```bash
pip install --no-build-isolation . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80-real
```

## Which GPUs one build covers

One build covers every GPU from Pascal on:
- machine code for P100, TITAN Xp and GTX 10, V100, RTX 20/30/40, A100 and H100 (CUDA 13 no longer compiles for
  Pascal or Volta: build with CUDA 11 or 12 for those);
- PTX for newer GPUs, which the driver compiles the first time it runs. RTX 50 is covered this way, or gets machine
  code when built with CUDA 12.8+.

## Troubleshooting

- **`cmake: command not found`:** `pip install "cmake>=3.24"` in the environment, or load a CMake module on a
  cluster (`ml cmake`).
- **No `make`, only Ninja:** the pip build already uses Ninja. For the [CPU library](cpu.md), pass `-G Ninja` to
  CMake (and delete an old build folder first: CMake won't switch generators in one).
- **`nvcc` rejects the host compiler:** load an older gcc (gcc 11 or older for CUDA 11.x).
- **Checking that it loaded:** `python -c "import openmm, openmm_opt; print(openmm_opt.loaded())"`.
