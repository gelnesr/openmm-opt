# openmm-opt

// Disclaimer: Claude and Gemini Neon were used in the building of this plug-in. 

**Faster OpenMM on NVIDIA GPUs, as a plugin for the OpenMM you already have.** Install it next to OpenMM and existing
scripts run faster without changes. Change one line to use its integrator and they run **2.2–3.5× faster** than stock
OpenMM.

openmm-opt was inspired by the [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) effort and its
implementation of omm, a CUDA MD engine for OpenMM systems, on which it is built.

<img alt="Speedup over stock OpenMM for openmm-opt on DHFR, JAC, ApoA1, Cellulose and STMV, NPT and NVT: on an A100 (blue) and an H100 (orange), each with OpenMM 8.4 and with OpenMM 8.2 (hatched)" src="docs/speed.png">

## Install

```bash
conda install -c conda-forge openmm                  # OpenMM, if you don't have it (8.1 or later)
pip install scikit-build-core "cmake>=3.24"          # needed to compile the plugin
pip install --no-build-isolation git+https://github.com/gelnesr/openmm-opt.git
```

**You need:** an NVIDIA GPU from Pascal (P100) onward, OpenMM 8.1 or later, and a CUDA toolkit with `nvcc` 11.7 or
later (the same major version as your OpenMM's CUDA) with a host compiler it accepts. Tested on P100, TITAN Xp, V100,
A100 and H100. Details, reinstalling and troubleshooting: **[docs/install.md](docs/install.md)**.
Without CUDA (Apple, AMD or Intel GPUs), the same commands install the OpenCL library: see below.

## Use

**Drop-in:** once installed, any script that does `import openmm` uses it. Nothing to change.

**Full speed:** change one import, to openmm-opt's integrator:

```python
from openmm_opt import LangevinMiddleIntegrator   # in place of: from openmm import LangevinMiddleIntegrator
integrator = LangevinMiddleIntegrator(300 * kelvin, 1 / picosecond, 4 * femtoseconds)
```

It takes the same arguments and has the same methods as OpenMM's, and never breaks a script: if it can't take a
System, OpenMM's own kernel steps it. Check it's active with `openmm_opt.loaded()`. More, including the options and
the optional step hook for OpenMM itself: **[docs/usage.md](docs/usage.md)**.

## What it does

- Computes OpenMM's own `NonbondedForce` with **prolate electrostatics** (Ewald summation with prolate spheroidal
  windows, arXiv:2505.09727) in place of PME, with its own pair list.
- Offers a `LangevinMiddleIntegrator` that replays whole runs of steps, forces included, as **CUDA graphs**.
- Makes **Monte Carlo barostat** moves on the GPU.

It was built to bring that speed to the OpenMM installs people already have: the versions on university clusters and
HPC systems, and older environments (OpenMM 8.1 or later, CUDA 11.7 or later), without rewriting simulation code.
`pip install` compiles the GPU code into an OpenMM plugin and installs the `openmm_opt` Python package, so there is
nothing else to install.

## What changes in the results

- **Forces match OpenMM's PME to within the Ewald tolerance you set**, the same contract OpenMM's PME has, but they
  are not bitwise identical to stock. Energies follow OpenMM's conventions.
- **OpenMM's own PME is one setting away:** `openmm_opt.set_electrostatics('pme')` (slower, but matches stock to
  rounding).
- **Smooth at the cutoff:** both a pair's energy and its force go to zero there, which helps energy conservation.

Details and numbers: **[docs/accuracy.md](docs/accuracy.md)**.

## On OpenCL (Apple, AMD and Intel GPUs)

With OpenMM 8.3 or later, `pip install` also builds a library for OpenMM's **OpenCL platform**, and builds it alone
where there is no CUDA. It keeps OpenMM's PME (the same alpha, mesh and B-splines) and computes the reciprocal-space
part faster, with the charge grid summed exactly in fixed point:

- **1.09× faster** than stock OpenCL on an Apple M4 Pro (23,568-atom water box, 4 fs, single precision). AMD and Intel
  GPUs are untested.
- On NVIDIA GPUs OpenMM already runs PME alongside the direct-space forces, and the library leaves PME to OpenMM
  there: same speed as stock. With that overlap turned off (`DisablePmeStream`), it is 1.18× faster on an A100. On
  NVIDIA, the CUDA platform is the fast path.
- **Matches stock:** reciprocal-space forces agree to 3×10⁻⁶ of the RMS force in single and mixed precision and to
  10⁻¹⁴ in double, triclinic boxes included; over 3000-step runs it stays as close to stock as stock stays to itself.
- `OPENMM_OPT_OPENCL=0` turns it off.

It needs an OpenCL SDK to build: built in on macOS; on Linux, `conda install -c conda-forge ocl-icd-system
opencl-headers`.

## More

| page | what's in it |
|---|---|
| [docs/benchmarks.md](docs/benchmarks.md) | GPU speed tables (A100 and H100, OpenMM 8.2 and 8.4) and how they were measured |
| [docs/cpu.md](docs/cpu.md) | the experimental CPU library: 2.5–2.9× faster than stock OpenMM's CPU platform |
| [docs/testing.md](docs/testing.md) | the test suite |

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

openmm-opt is under the MIT licence. colabfold-cuda's Beer-Ware notice is kept, and OpenMM keeps its own licences. See
[LICENSE](LICENSE). If you find openmm-opt useful, please acknowledge it, and if we meet some day, a coffee is always welcome ☕
