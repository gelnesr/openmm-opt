# On a CPU (experimental)

[← back to the README](../README.md)

openmm-opt also has a library for OpenMM's CPU platform, for runs without a GPU. It is separate from the CUDA plugin
(C++ only, built and loaded on its own) and changes nothing on the GPU.

It runs **2.5–2.9× faster than stock OpenMM's CPU platform**, at every thread count:

<img alt="DHFR on OpenMM's CPU platform, NPT and NVT: ns/day against the number of threads for stock OpenMM and openmm-opt (top), and openmm-opt's speedup over stock at each thread count, 2.5x to 2.9x (bottom)" src="speed_cpu.svg">

## What it replaces

It replaces three of the CPU platform's kernels:

- **The neighbor list:** a faster build of the same list (the same pairs, so OpenMM's own forces, to rounding).
- **Electrostatics:** the same prolate split the GPU engine uses by default, in the same cases (PME, a cutoff of
  0.9 nm or more, Ewald tolerance 4e-4 to 6e-4, a rectangular box), with its pairs pruned every few steps to those
  near the cutoff. Anything else stays with OpenMM's kernel, as does everything with `OPENMM_OPT_ELECTROSTATICS=pme`
  (then only the list is openmm-opt's).
- **`LangevinMiddleIntegrator`'s step:** the same update and OpenMM's own constraint solvers (CCMA and SETTLE), run
  in one pass over the threads instead of several. Its random numbers are made as OpenMM's are, so a trajectory is
  the same in distribution as OpenMM's, not to the bit.

## Build and use

Build it against the OpenMM it will run with (it uses the CPU platform's own classes). It builds against OpenMM 8.1
to 8.4 and needs CMake 3.18+ and a C++17 compiler:

```bash
cmake -S cpu -B cpu/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpu/build
```

Add `-G Ninja` if you have Ninja but no `make`. Then load it before making the Context:

```python
import openmm
openmm.Platform.loadPluginLibrary('cpu/build/libOpenMMOptCPU.so')   # .dylib on macOS
context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName('CPU'))
```

## Speed

Time per step in ms for DHFR (23,558 atoms) with OpenMM 8.4, on a 14-core ARM CPU (10 performance cores and 4
efficiency cores; the hatched bars add the efficiency cores, which slow both down). Speedup is stock / openmm-opt.

| threads | NPT stock | NPT openmm-opt | speedup | NVT stock | NVT openmm-opt | speedup |
|---|---|---|---|---|---|---|
| 1 | 39.32 | 15.11 | **2.60×** | 36.25 | 13.84 | **2.62×** |
| 2 | 21.79 | 8.06 | **2.70×** | 19.98 | 7.37 | **2.71×** |
| 4 | 12.80 | 4.40 | **2.91×** | 11.77 | 4.12 | **2.86×** |
| 8 | 7.94 | 2.77 | **2.87×** | 7.53 | 2.59 | **2.90×** |
| 10 | 7.41 | 2.59 | **2.86×** | 7.02 | 2.41 | **2.91×** |
| 14 | 7.65 | 2.85 | 2.68× | 6.95 | 2.80 | 2.48× |

The settings and timing are `benchmarks/benchmark.py`'s ([OpenMM's benchmark settings](benchmarks.md#how-it-was-measured)),
on the CPU platform: `benchmarks/benchmark_cpu.py`. Stock runs without `DeterministicForces`, at its fastest.

## Accuracy

Relative RMS force error against OpenMM's PME converged (tolerance 1e-6), on an x86 CPU with OpenMM 8.2:

| system | openmm-opt | stock PME at 5e-4 |
|---|---|---|
| DHFR | 2.61e-4 | 5.97e-4 |
| DHFR, NPT | 2.66e-4 | 6.13e-4 |
| ApoA1 | 2.17e-4 | 5.23e-4 |

The ARM CPU above gives the same to two digits (DHFR 2.7e-4, ApoA1 2.2e-4).

## Status

It has been checked on Apple silicon (ARM) with OpenMM 8.4, and on x86 with OpenMM 8.2. Its speed on x86 is not yet
measured: OpenMM's own pair loop there is 8 wide (AVX) and openmm-opt's is 4 wide.

## Checks

- `cpu/prolate_check.py` checks the split (forces and energy against converged PME, energy against the work of the
  forces, the force groups) and times it. A system the split does not take (a triclinic box, for one) is checked to
  match stock PME instead.
- `cpu/fastlist_check.py` checks the list against OpenMM's.

```bash
python cpu/prolate_check.py --lib cpu/build/libOpenMMOptCPU.so --systems dhfr,dhfr-npt,apoa1 --check-only
python cpu/fastlist_check.py --lib cpu/build/libOpenMMOptCPU.so --check-only
```
