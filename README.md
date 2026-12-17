# openmm-opt

// Disclaimer: Claude and Gemini Neon were used in the building of this plug-in. 

Faster OpenMM on NVIDIA GPUs, as a plugin for a stock OpenMM. Install it next to OpenMM and existing scripts run
faster without changes. To get the full speedup, change one line to use its integrator.

openmm-opt was inspired by the [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) effort and its
implementation of omm, a CUDA MD engine for OpenMM systems, on which it is built.

**Quick install:**

```bash
conda install -c conda-forge openmm                  # OpenMM, if you don't have it (8.1 or later)
pip install scikit-build-core "cmake>=3.24"          # needed to compile the plugin
pip install --no-build-isolation git+https://github.com/gelnesr/openmm-opt.git
```

Compiling needs a CUDA toolkit with `nvcc` (11.7 or later, the same major version as your OpenMM's CUDA) and a host
compiler that `nvcc` accepts (GCC 9-11 for CUDA 11, up to 12 for CUDA 12.0); see [Install](#install) for the details.

What it does:
- computes OpenMM's own `NonbondedForce` with prolate electrostatics (Ewald summation with prolate spheroidal windows,
  arXiv:2505.09727) in place of PME, with its own pair list, so scripts run unchanged (the drop-in);
- offers a `LangevinMiddleIntegrator` that replays whole runs of steps, forces included, as CUDA graphs;
- makes Monte Carlo barostat moves on the GPU.

It was built to bring that speed to the OpenMM installs people already have: the versions on university clusters and
HPC systems, and older environments (OpenMM 8.1 or later, CUDA 11.7 or later), without rewriting simulation code.

Everything is included in this repository: `pip install` compiles the GPU code into an OpenMM plugin and installs
the `openmm_opt` Python package, so there is nothing else to install.

**Requirements:** an NVIDIA GPU from Pascal (P100, TITAN Xp, GTX 10: sm_60) onward, OpenMM 8.1 or later with its CUDA
platform, and a CUDA toolkit 11.7 or later to build it (see [Install](#install)). Tested on P100, TITAN Xp, V100, A100 and
H100.

## Speed

With its integrator, openmm-opt runs **2.2–3.5× faster than stock OpenMM** (8.2 and 8.4) on an A100 and an H100:

<img alt="Speedup over stock OpenMM for openmm-opt on DHFR, JAC, ApoA1, Cellulose and STMV, NPT and NVT: on an A100 (blue) and an H100 (orange), each with OpenMM 8.4 and with OpenMM 8.2 (hatched)" src="docs/speed.svg">

Time per step in µs on an A100, each OpenMM version against its own stock build; speedup is stock / openmm-opt.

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

On an H100 SXM, the same (time per step in µs, each OpenMM version against its own stock build):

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
openmm-opt's speedup reaches up to **3.4×** (JAC NPT on 8.2: 362.3 µs against 105.9). Each table pairs times from one session.

How it was measured: OpenMM's standard benchmarking, with the systems and settings of OpenMM's own benchmark script
(`examples/benchmark.py`). `benchmarks/benchmark.py` runs it (the loop over every system is in its header).
- **Systems:** DHFR (amber99sb) and ApoA1 (amber14) from OpenMM's benchmark files; JAC (Joint AMBER–CHARMM, the same
  DHFR system, lighter in the figure), Cellulose and STMV (satellite tobacco mosaic virus) from the Amber20 benchmark
  suite's prmtop/inpcrd files.
- **Settings:** PME with a 0.9 nm cutoff and Ewald tolerance 5e-4, HBonds, hydrogen mass 1.5 amu, 4 fs, Langevin middle
  at 300 K and 1/ps, the CMMotionRemover every step, mixed precision. NPT adds a Monte Carlo barostat at 1 bar every
  25 steps.
- **Timing:** velocities from zero, 3,000 steps timed after 500, repeated until two runs agree within 5%. openmm-opt is
  timed after its pair-list timing finishes. Stock runs with `DeterministicForces` (about 1% of its speed).
- **Hardware and builds:** A100-SXM4-80GB and H100 SXM; OpenMM 8.4 from pip (CUDA 13 runtime), OpenMM 8.2 from
  conda-forge (CUDA 11.8).

## Install

You need a CUDA toolkit with `nvcc` (11.7 or later; the same major version as the environment's CUDA runtime, which
the build checks), and OpenMM **8.1 or later** with its CUDA platform and C++ headers. conda-forge's `openmm` has
both. There's no need to upgrade an existing install: the build checks which API your OpenMM has and compiles the
matching code (on 8.1/8.2: OpenMM's stream in place of the newer compute queues, no `SymmetrySite`, the older barostat
and, on 8.1, `copyParametersToContext` signatures).

The build also needs CMake 3.24+ (`pip install cmake`, or a cluster module) and `scikit-build-core`, and a host gcc
that your `nvcc` accepts (CUDA 11.x: gcc 11 or older). conda-forge's `cudatoolkit` has no `nvcc`: on a cluster, load
a CUDA module of the same major version as the env's runtime. The compiler is only needed to build; the plugin then
runs on the env's own CUDA libraries.

The commands are the quick install at the top of this page. To change the code, clone the repository and install
from it instead: `pip install --no-build-isolation .`

A full build compiles one large file for several GPU architectures and takes a few minutes. For a quicker test build
for one GPU: `pip install --no-build-isolation . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80-real` (80 = A100).

`--no-build-isolation` makes the plugin build against the OpenMM in your environment, the one it will load into.

One build covers every GPU from Pascal on:
- machine code for P100, TITAN Xp and GTX 10, V100, RTX 20/30/40, A100 and H100 (CUDA 13 no longer compiles for
  Pascal or Volta: build with CUDA 11 or 12 for those);
- PTX for newer GPUs, which the driver compiles the first time it runs. RTX 50 is covered this way, or gets machine
  code when built with CUDA 12.8+.

## Use

**Drop-in (no script changes).** Once it's installed, any script that does `import openmm` loads the plugin. On
the CUDA platform, every `NonbondedForce` is then computed by the plugin's engine.

Where the plugin can't take a force, OpenMM's own kernel computes it and a line on stderr says why. That happens with
several GPUs, or when the accuracy asked for is past its reach (an Ewald tolerance under 1e-7). The same goes for a
GPU the build has no code for: OpenMM's own kernels then run the whole context.

**Full speed (one line).** Step with openmm-opt's integrator, which keeps whole runs of steps on the GPU. Change
one import:

```python
from openmm_opt import LangevinMiddleIntegrator   # in place of: from openmm import LangevinMiddleIntegrator
integrator = LangevinMiddleIntegrator(300 * kelvin, 1 / picosecond, 4 * femtoseconds)
```

It takes the same arguments as OpenMM's (with or without units, OpenMM's keyword names too) and has the same methods:
`getTemperature`/`setTemperature` (a heating ramp works), `getFriction`/`setFriction`, `getRandomNumberSeed`/
`setRandomNumberSeed`, plus everything `openmm.Integrator` has. It never breaks a script: on a platform other than
CUDA, or a System openmm-opt's integrator can't take, OpenMM's own LangevinMiddle kernel steps the context (one line
on stderr says why); if the plugin isn't installed or doesn't load, you get `openmm.LangevinMiddleIntegrator` with a
warning.

It takes OpenMM's force fields, constraints (HBonds, AllBonds, HAngles), `CMMotionRemover` and Monte Carlo
barostats. `openmm_opt.VerletIntegrator` and `openmm_opt.NoseHooverIntegrator` work the same way.

**Checking it's active:**

```python
import openmm, openmm_opt
print(openmm_opt.loaded())
```

`OPENMM_OPT_DISABLE=1` leaves OpenMM stock in that process, for comparisons in the same environment.

**A known limit.** An integrator that comes back from OpenMM rather than from your own variable
(`context.getIntegrator()`, `XmlSerializer.clone()` or `deserialize()`) is OpenMM's base class, not openmm-opt's Python
wrapper. It still steps with openmm-opt, but the wrapper's own methods and unit handling are not on it. Keep a
reference to the integrator you made.

## What changes in the results

- **Electrostatics are prolate by default, not PME.** Forces match OpenMM's PME to within the Ewald error tolerance you set, which
  is the same contract OpenMM's PME has.
  - Results are not bitwise identical to stock OpenMM.
  - Energies follow OpenMM's convention for a system with a net charge: like OpenMM's PME, the reported energy leaves
    out the neutralising background term at the Ewald parameter OpenMM would use. So it matches stock at the same
    settings, and, as in stock, it shifts with the tolerance (e.g. ~6 kJ/mol between 5e-4 and 1e-6 for a protein with
    a net charge of -11). Forces are unaffected.
- **PME, if you need OpenMM's own sum.** `openmm_opt.set_electrostatics('pme')` before making the Context (or
  `OPENMM_OPT_ELECTROSTATICS=pme` in the environment) computes OpenMM's PME instead of the prolate split: the alpha and
  mesh OpenMM's CUDA platform would choose (or those you set with `setPMEParameters`), its order-5 B-spline window and
  influence function, and its single cutoff. Forces then agree with stock at the same settings to rounding, not to the
  tolerance: in double precision openmm-opt's Coulomb forces are 2.7e-9 to 4.1e-9 relative RMS from OpenMM's Reference
  platform on DHFR to STMV, against stock CUDA's 2.5e-8 to 1.2e-7. It costs speed: on an A100 with OpenMM 8.2, 1.4–2.4× stock instead of 2.4–3.3×, because
  the whole Coulomb sum runs in the pair kernel to your cutoff. It does not combine with LJPME.
  `openmm_opt.set_electrostatics('prolate')` switches back; `get_electrostatics()` says which is on.
- **Smooth at the cutoff.** The split between the pair kernel and the mesh is built so that both a pair's energy and
  its force go continuously to zero at the cutoff (the force's jump there is ~1e-8 of qq/rc^2; OpenMM's PME at its default
  tolerance jumps by 3.2e-3 in force and 2.0e-4 in energy). This helps energy conservation in long runs, and costs ~4% in
  force error (still under the tolerance).
- **Coulomb's real space is shorter than your cutoff.** At a cutoff of 0.9 nm or more and the default tolerance,
  electrostatics are split at 0.7 nm between the pair kernel and a finer mesh. Lennard-Jones still runs to your cutoff.
  The Coulomb sum is the same; only where it is split changes. This is both faster and more accurate than splitting at
  the cutoff: on an A100, the relative RMS force error is 2.75e-4 instead of 3.35e-4 on DHFR and 2.22e-4 instead of
  2.78e-4 on ApoA1 (stock PME at 5e-4: 5.71e-4 and 4.93e-4). It is off for LJPME, double precision and reaction field.
- **Pair-list timing.** openmm-opt's integrator tunes its pair-list settings by timing the first graphs of a run (with
  or without a barostat), so the last digits of the forces can differ from run to run. For repeatable runs pass
  `openmm_opt.LangevinMiddleIntegrator(..., tune_list=False)`. In the step-hook build, the CUDA platform's
  `DeterministicForces` property turns the tuning off.

## The step hook (optional)

A plugin can't change how `openmm.LangevinMiddleIntegrator.step()` loops, so drop-in mode gets openmm-opt's force but
takes steps one at a time. `patches/openmm-step-hook.patch` (against OpenMM 8.6.1, API only) adds the hook that lets a
plugin take many steps at once. Build OpenMM with it, and openmm-opt detects it at build time: then the standard
`LangevinMiddleIntegrator` runs openmm-opt's graphs too, with no script changes. The plan is to propose the hook
upstream.

The patch adds virtual methods to two of OpenMM's kernel classes, which changes their binary layout. Every plugin
loaded into a patched OpenMM must be built against the patched headers, openmm-opt included. A plugin built against
stock OpenMM can crash in a patched one.

## On a CPU (experimental)

openmm-opt also has a library for OpenMM's CPU platform, for runs without a GPU. It is separate from the CUDA plugin
(C++ only, built and loaded on its own) and changes nothing on the GPU. It replaces three of the CPU platform's kernels:

- **The neighbor list:** a faster build of the same list (the same pairs, so OpenMM's own forces, to rounding).
- **Electrostatics:** the same prolate split the GPU engine uses by default, in the same cases (PME, a cutoff of
  0.9 nm or more, Ewald tolerance 4e-4 to 6e-4, a rectangular box), with its pairs pruned every few steps to those
  near the cutoff. Anything else stays with OpenMM's kernel, as does everything with `OPENMM_OPT_ELECTROSTATICS=pme`
  (then only the list is openmm-opt's).
- **`LangevinMiddleIntegrator`'s step:** the same update and OpenMM's own constraint solvers (CCMA and SETTLE), run
  in one pass over the threads instead of several. Its random numbers are made as OpenMM's are, so a trajectory is
  the same in distribution as OpenMM's, not to the bit.

It runs **2.5–2.9× faster than stock OpenMM's CPU platform**, at every thread count:

<img alt="DHFR on OpenMM's CPU platform, NPT and NVT: ns/day against the number of threads for stock OpenMM and openmm-opt (top), and openmm-opt's speedup over stock at each thread count, 2.5x to 2.9x (bottom)" src="docs/speed_cpu.svg">

Time per step in ms for DHFR (23,558 atoms) with OpenMM 8.4, on a 14-core ARM CPU (10 performance cores and 4
efficiency cores; the shaded column adds the efficiency cores, which slow both down). Speedup is stock / openmm-opt.

| threads | NPT stock | NPT openmm-opt | speedup | NVT stock | NVT openmm-opt | speedup |
|---|---|---|---|---|---|---|
| 1 | 39.32 | 15.11 | **2.60×** | 36.25 | 13.84 | **2.62×** |
| 2 | 21.79 | 8.06 | **2.70×** | 19.98 | 7.37 | **2.71×** |
| 4 | 12.80 | 4.40 | **2.91×** | 11.77 | 4.12 | **2.86×** |
| 8 | 7.94 | 2.77 | **2.87×** | 7.53 | 2.59 | **2.90×** |
| 10 | 7.41 | 2.59 | **2.86×** | 7.02 | 2.41 | **2.91×** |
| 14 | 7.65 | 2.85 | 2.68× | 6.95 | 2.80 | 2.48× |

The settings and timing are `benchmarks/benchmark.py`'s (OpenMM's benchmark settings, above), on the CPU platform:
`benchmarks/benchmark_cpu.py`. Stock runs without `DeterministicForces`, at its fastest. Forces against OpenMM's PME
converged (tolerance 1e-6) are 2.7e-4 relative RMS on DHFR and 2.2e-4 on ApoA1, against stock PME's 6.0e-4 and 5.2e-4
at the same tolerance (5e-4).

**Status.** So far it has run on Apple silicon (ARM) with OpenMM 8.4 only. On x86 CPUs, OpenMM's own pair loop is
8 wide (AVX) and openmm-opt's is still 4 wide, so the speedup there is not yet known.

**Build and use.** Build it against the OpenMM it will run with (it uses the CPU platform's own classes), then load it
before making the Context:

```bash
cmake -S cpu -B cpu/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpu/build
```

```python
import openmm
openmm.Platform.loadPluginLibrary('cpu/build/libOpenMMOptCPU.so')   # .dylib on macOS
context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName('CPU'))
```

`cpu/prolate_check.py` checks the split (forces and energy against converged PME, energy against the work of the
forces, the force groups) and times it; `cpu/fastlist_check.py` checks the list against OpenMM's.

## Tests

The tests need a CUDA GPU and the installed plugin (they import `openmm_opt`, as your scripts would).

- `test_dropin.py` runs the same production-style script three ways in one process: stock OpenMM, with the plugin
  (drop-in), and with `from openmm_opt import LangevinMiddleIntegrator`. The script loads its System from XML, runs an
  `app.Simulation` with unit arguments, and writes a StateDataReporter CSV and a DCD every 100 ps. It checks forces
  against stock, temperature and volume, and `setTemperature` mid-run, and prints ns/day for each arm.
- `test_parity.py`: forces and energies against stock OpenMM, across cutoff methods, switching, offsets, parameter
  updates, triclinic boxes, LJPME, double precision and large systems.
- `test_integrator.py`: the integrators (Langevin, Verlet, Nose-Hoover) inside OpenMM, and what a script does between
  `step()` calls: positions, checkpoints, seeds, constraints, barostat moves, implicit solvent and other forces.
- `test_npt.py`: the box volume over a run under OpenMM's Monte Carlo barostats, against stock.
- `test_plugin.py`: forces and energy against stock at the starting positions, then a short run's speed.

```bash
python -u tests/test_dropin.py          # NPT; --nvt for no barostat
python -u tests/test_parity.py
python -u tests/test_integrator.py
```

Several of them started as omm's tests.

`benchmarks/` holds the speed and profiling scripts, which time rather than pass or fail: `benchmark.py` (the README's
speed tables), `benchmark_cpu.py` (the same on OpenMM's CPU platform), `bench.py` (stock, drop-in and openmm-opt at `test_dropin.py`'s settings), `time_xml.py` (a serialized
System of your own), `cutoff_accuracy.py`, and `profile_omm.py` with `profile_stats.py` for an nsys profile.

## Acknowledgements

openmm-opt is a plugin for [OpenMM](https://openmm.org), and depends on it throughout: it loads through OpenMM's plugin
API, takes its Systems, force fields and parameters from OpenMM, hands anything it can't compute back to OpenMM's own
kernels, and is tested against them. Please cite OpenMM in work that uses openmm-opt.

openmm-opt is built on **omm**, Sergey Ovchinnikov's CUDA MD engine from
[colabfold-cuda](https://github.com/sokrypton/colabfold-cuda). The engine (`src/`), most of the plugin (`plugin/`)
and several tests started as omm's code (colabfold-cuda commit e401c16). openmm-opt adds:
- the drop-in layer, so OpenMM's own `NonbondedForce` is computed by the engine and existing scripts need no changes,
  and the optional step hook for OpenMM itself (`patches/`);
- builds against OpenMM 8.1 or later (the build detects the API it has) and CUDA 11.7 or later, as a pip package with
  OpenMM-compatible Python integrators (units, OpenMM's keyword names, Verlet and Nose-Hoover too) that fall back to
  OpenMM's own when they can't take a System;
- a split between the pair kernel and the mesh whose force and energy go smoothly to zero at the cutoff;
- speed for the way OpenMM's `Simulation` steps (10 steps a call): graphs chained from one call to the next without
  a re-sort or a wait on the host, barostat moves placed where the list is already fresh, and a constraint and
  integration kernel that runs four threads per unit;
- fixes, among them: GPUs in exclusive-process mode, waters split across the box edge, pairs lost in triclinic boxes,
  the barostat's handling of non-finite energies, Nose-Hoover state in checkpoints, and parameter updates.

## Licence

openmm-opt is under the COFFEE-WARE licence, modelled on colabfold-cuda's Beer-Ware licence, whose notice is kept. OpenMM keeps
its own licences. See
[LICENSE](LICENSE).
