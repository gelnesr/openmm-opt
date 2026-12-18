# Benchmarks (GPU)

[← back to the README](../README.md)

With its integrator, openmm-opt runs **2.2–3.5× faster than stock OpenMM** (8.2 and 8.4) on an A100 and an H100.

<img alt="Speedup over stock OpenMM for openmm-opt on DHFR, JAC, ApoA1, Cellulose and STMV, NPT and NVT: on an A100 (blue) and an H100 (orange), each with OpenMM 8.4 and with OpenMM 8.2 (hatched)" src="speed.svg">

For the CPU platform, see [cpu.md](cpu.md).

## A100

Time per step in µs, each OpenMM version against its own stock build; speedup is stock / openmm-opt.

| system | ensemble | 8.4 stock | 8.4 openmm-opt | 8.4 speedup | 8.2 stock | 8.2 openmm-opt | 8.2 speedup |
|---|---|---|---|---|---|---|---|
| DHFR (23,558 atoms) | NPT | 335.9 | 113.6 | **2.96×** | 355.3 | 111.4 | **3.19×** |
| DHFR | NVT | 279.4 | 104.1 | **2.68×** | 282.1 | 101.4 | **2.78×** |
| JAC (23,558 atoms) | NPT | 340.7 | 109.6 | **3.11×** | 342.8 | 105.9 | **3.24×** |
| JAC | NVT | 278.4 | 100.7 | **2.76×** | 276.1 | 97.8 | **2.82×** |
| ApoA1 (92,224 atoms) | NPT | 910.5 | 340.4 | **2.67×** | 936.8 | 336.9 | **2.78×** |
| ApoA1 | NVT | 770.4 | 317.0 | **2.43×** | 771.5 | 312.3 | **2.47×** |
| Cellulose (408,609 atoms) | NPT | 3330.0 | 1257.0 | **2.65×** | 3361.3 | 1233.7 | **2.72×** |
| Cellulose | NVT | 2884.2 | 1173.2 | **2.46×** | 2819.5 | 1154.1 | **2.44×** |
| STMV (1,067,095 atoms) | NPT | 10113.1 | 3203.7 | **3.16×** | 10421.0 | 3166.4 | **3.29×** |
| STMV | NVT | 8229.4 | 3015.9 | **2.73×** | 8269.1 | 2973.1 | **2.78×** |

## H100 SXM

Time per step in µs, each OpenMM version against its own stock build.

| system | ensemble | 8.4 stock | 8.4 openmm-opt | 8.4 speedup | 8.2 stock | 8.2 openmm-opt | 8.2 speedup |
|---|---|---|---|---|---|---|---|
| DHFR (23,558 atoms) | NPT | 279.0 | 84.1 | **3.32×** | 261.7 | 83.5 | **3.13×** |
| DHFR | NVT | 215.6 | 76.6 | **2.81×** | 208.2 | 76.5 | **2.72×** |
| JAC (23,558 atoms) | NPT | 267.2 | 80.3 | **3.33×** | 262.9 | 80.5 | **3.27×** |
| JAC | NVT | 219.4 | 74.7 | **2.94×** | 208.2 | 74.4 | **2.80×** |
| ApoA1 (92,224 atoms) | NPT | 639.8 | 234.8 | **2.72×** | 636.0 | 238.2 | **2.67×** |
| ApoA1 | NVT | 510.0 | 219.6 | **2.32×** | 485.1 | 221.0 | **2.20×** |
| Cellulose (408,609 atoms) | NPT | 2350.8 | 818.3 | **2.87×** | 2203.8 | 820.4 | **2.69×** |
| Cellulose | NVT | 1814.3 | 770.4 | **2.35×** | 1688.7 | 774.7 | **2.18×** |
| STMV (1,067,095 atoms) | NPT | 7139.0 | 2020.9 | **3.53×** | 6962.1 | 2033.7 | **3.42×** |
| STMV | NVT | 5743.6 | 1915.2 | **3.00×** | 5330.3 | 1926.1 | **2.77×** |

Stock's time varies from session to session: on the A100, against the slowest stock time measured in two sweeps,
openmm-opt's speedup reaches up to **3.4×** (JAC NPT on 8.2: 362.3 µs against 105.9). Each table pairs times from one
session.

## How it was measured

OpenMM's standard benchmarking, with the systems and settings of OpenMM's own benchmark script
(`examples/benchmark.py`). `benchmarks/benchmark.py` runs it (the loop over every system is in its header).

- **Systems:** DHFR (amber99sb) and ApoA1 (amber14) from OpenMM's benchmark files; JAC (Joint AMBER–CHARMM, the same
  DHFR system, lighter in the figure), Cellulose and STMV (satellite tobacco mosaic virus) from the Amber20 benchmark
  suite's prmtop/inpcrd files.
- **Settings:** PME with a 0.9 nm cutoff and Ewald tolerance 5e-4, HBonds, hydrogen mass 1.5 amu, 4 fs, Langevin
  middle at 300 K and 1/ps, the CMMotionRemover every step, mixed precision. NPT adds a Monte Carlo barostat at 1 bar
  every 25 steps.
- **Timing:** velocities from zero, 3,000 steps timed after 500, repeated until two runs agree within 5%. openmm-opt
  is timed after its pair-list timing finishes. Stock runs with `DeterministicForces` (about 1% of its speed).
- **Hardware and builds:** A100-SXM4-80GB and H100 SXM; OpenMM 8.4 from pip (CUDA 13 runtime), OpenMM 8.2 from
  conda-forge (CUDA 11.8).

## Other benchmark scripts

`benchmarks/` holds the speed and profiling scripts, which time rather than pass or fail:

| script | what it times |
|---|---|
| `benchmark.py` | the tables above |
| `benchmark_cpu.py` | the same on OpenMM's CPU platform ([cpu.md](cpu.md)) |
| `bench.py` | stock, drop-in and openmm-opt at `test_dropin.py`'s settings |
| `time_xml.py` | a serialized System of your own |
| `cutoff_accuracy.py` | force error at shorter cutoffs, the tolerance kept, against stock |
| `profile_omm.py`, `profile_stats.py` | an nsys profile and its summary |
