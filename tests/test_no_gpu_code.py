"""A GPU the build has no code for: every context falls back to OpenMM's own kernels, in the same Context, and the GPU
stays usable for the rest of the process.
  python tests/test_no_gpu_code.py --expect=fallback   # a build without this GPU's code, e.g. on an A100 (sm_80):
                                                       #   pip install --no-build-isolation . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=75-real
  python tests/test_no_gpu_code.py --expect=native     # a build with it (the default build, on its GPUs)
DHFR at production settings (1.0 nm cutoff, PME 5e-4, HBonds, hydrogen mass 1.5 amu, 4 fs, MonteCarloBarostat every 25
steps, CUDA mixed precision, DeterministicForces). Arms, one after another in one process:
  stock      openmm.LangevinMiddleIntegrator with the drop-in off: the reference forces
  drop-in    openmm.LangevinMiddleIntegrator, drop-in on
  opt        openmm_opt.LangevinMiddleIntegrator
Checks, for drop-in and opt:
  the Context is made (no exception), minimizeEnergy and 2000 steps run without NaN, temperature within 300 +- 15 K
  forces on the stock positions: --expect=fallback bitwise equal to stock's (OpenMM's own kernels computed them);
         --expect=native not bitwise equal and relative RMS under 1e-3 (openmm-opt's computed them)
and last, a stock Context made after them all: the GPU is still there for OpenMM.
"""
import argparse, os, sys
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import openmm_opt, systems

ap = argparse.ArgumentParser()
ap.add_argument('--expect', choices=('fallback', 'native'), required=True)
ap.add_argument('--steps', type=int, default=2000)
a = ap.parse_args()
openmm_opt.load()

system, pos, box = systems.make('dhfr', 1.0, 5e-4, hmass=1.5)
system.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
platform = mm.Platform.getPlatformByName('CUDA')
props = {'Precision': 'mixed', 'DeterministicForces': 'true'}

def context(integ):
    c = mm.Context(mm.XmlSerializer.clone(system), integ, platform, props)
    c.setPositions(pos); c.setPeriodicBoxVectors(*box)
    return c

def forces(c):
    return c.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)

openmm_opt.set_drop_in(False)
c = context(mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds))
ref = forces(c); del c
openmm_opt.set_drop_in(True)

fails = []
arms = {'drop-in': lambda: mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds),
        'opt': lambda: openmm_opt.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds)}
dof = 3 * system.getNumParticles() - system.getNumConstraints() - 3
for name, make in arms.items():
    try:
        c = context(make())
    except Exception as e:
        fails.append(f'{name}: no Context ({e})'); continue
    f = forces(c)
    same = np.array_equal(f, ref)
    rel = float(np.sqrt(np.mean((f - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    if a.expect == 'fallback' and not same:
        fails.append(f'{name}: forces differ from stock (rel RMS {rel:.2e}): openmm-opt computed them on a GPU it has no code for')
    if a.expect == 'native' and (same or rel > 1e-3):
        fails.append(f'{name}: forces ' + ('bitwise equal to stock: openmm-opt did not take the force' if same else f'rel RMS {rel:.2e} > 1e-3'))
    mm.LocalEnergyMinimizer.minimize(c, 10, 200)
    c.setVelocitiesToTemperature(300 * u.kelvin)
    c.getIntegrator().step(a.steps)
    st = c.getState(getEnergy=True, getPositions=True)
    ke = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
    T = 2 * ke / (dof * 0.00831446261815324)
    finite = bool(np.isfinite(st.getPositions(asNumpy=True)._value).all())
    print(f'{name:8s} forces {"bitwise = stock" if same else f"rel RMS {rel:.2e}"}   T after {a.steps} steps {T:.1f} K', flush=True)
    if not finite: fails.append(f'{name}: NaN positions')
    elif abs(T - 300) > 15: fails.append(f'{name}: T {T:.1f} K')
    del c

openmm_opt.set_drop_in(False)
try:
    c = context(mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds)); c.getIntegrator().step(10); del c
    print('stock Context after them: made and stepped')
except Exception as e:
    fails.append(f'stock Context after them: {e}')

print('FAIL\n  ' + '\n  '.join(fails) if fails else 'PASS')
sys.exit(1 if fails else 0)
