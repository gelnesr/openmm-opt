"""OpenMM's CPU platform with the neighbor list's padding set by libOpenMMOptCPU (cpu/OmmCpu.cpp): first a check that
a thinner list still holds every pair, then the speed at each padding.

  python -u cpu/padding_sweep.py --lib=PATH/libOpenMMOptCPU.so [--system=dhfr] [--threads=8]
         [--paddings=0.225,0.15,0.1,0.075,0.05] [--amber-suite=DIR] [--seconds=8]

Run from the openmm-opt checkout (tests/systems.py builds the systems as the benchmarks do: 0.9 nm cutoff, PME at
5e-4, HBonds, hydrogen mass 1.5 amu, LangevinMiddleIntegrator at 4 fs, 300 K). OPENMM_CPU_THREADS is set to --threads
before any Context, so the CPU PME's own thread pool (which otherwise takes every core) uses the same count.

Check: at the thinnest padding, 2000 steps, then the forces against a fresh Context at the same positions and box
(stock padding, a list built there): a pair the thin list lost would show as a force difference far above float
rounding (~1e-7 relative). Speed: each padding on one Context in turn, 300 untimed steps after the change (the
rebuild that takes it up comes within them), then --seconds timed."""
import argparse, ctypes, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--lib', required=True)
ap.add_argument('--system', default='dhfr')
ap.add_argument('--amber-suite', default=None)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--paddings', default='0.225,0.15,0.1,0.075,0.05')
ap.add_argument('--seconds', type=float, default=8.0)
a = ap.parse_args()
os.environ['OPENMM_CPU_THREADS'] = str(a.threads)
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'tests'))
import systems

lib = ctypes.CDLL(os.path.abspath(a.lib))
err = ctypes.create_string_buffer(1024)
def ptr(c): return ctypes.c_void_p(int(c.this))
def set_padding(c, p):
    if lib.ommCpuSetPadding(ptr(c), ctypes.c_double(p), err, len(err)): sys.exit(err.value.decode())
def get_list(c):
    cut, pad = ctypes.c_double(), ctypes.c_double()
    if lib.ommCpuGetList(ptr(c), ctypes.byref(cut), ctypes.byref(pad), err, len(err)): sys.exit(err.value.decode())
    return cut.value, pad.value

paddings = [float(x) for x in a.paddings.split(',')]
system, pos, box = systems.make(a.system, 0.9, 5e-4, 1.5, a.amber_suite)
cpu = mm.Platform.getPlatformByName('CPU')
def context():
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.004 * u.picoseconds)
    integ.setConstraintTolerance(1e-5); integ.setRandomNumberSeed(1)
    c = mm.Context(system, integ, cpu, {'Threads': str(a.threads)})
    c.setPeriodicBoxVectors(*box); c.setPositions(pos)
    return c, integ
KJ = u.kilojoule_per_mole

c, integ = context()
mm.LocalEnergyMinimizer.minimize(c, 10, 200); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
cut, padded = get_list(c)
print(f'{a.system}: {system.getNumParticles()} atoms, OpenMM {mm.__version__} CPU, {a.threads} threads; '
      f'stock list: cutoff {cut:.3f} nm, padding {padded - cut:.3f} nm', flush=True)

# the check
thin = min(paddings)
set_padding(c, thin); integ.step(2000)
st = c.getState(getForces=True, getEnergy=True, getPositions=True)
f = st.getForces(asNumpy=True).value_in_unit(KJ / u.nanometer); e = st.getPotentialEnergy().value_in_unit(KJ)
ref, ri = context(); ref.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); ref.setPositions(st.getPositions())
rs = ref.getState(getForces=True, getEnergy=True)
fr = rs.getForces(asNumpy=True).value_in_unit(KJ / u.nanometer); er = rs.getPotentialEnergy().value_in_unit(KJ)
rel = float(np.sqrt(((f - fr) ** 2).sum() / (fr ** 2).sum()))
ok = rel < 1e-5 and abs(e - er) < 1e-4 * abs(er)
print(f'check, padding {thin:.3f} after 2000 steps: forces rel RMS {rel:.2e}, energy {e:.2f} vs {er:.2f} '
      f'-> {"ok" if ok else "FAIL: the thin list lost pairs"}', flush=True)
del ref, ri
if not ok: sys.exit(1)

# the speed
res = {}
for p in paddings:
    set_padding(c, p); integ.step(300); c.getState(getEnergy=True)
    t0 = time.perf_counter(); integ.step(20); c.getState(getEnergy=True); per = (time.perf_counter() - t0) / 20
    n = max(50, int(a.seconds / per))
    t0 = time.perf_counter(); integ.step(n); c.getState(getEnergy=True); ms = (time.perf_counter() - t0) / n * 1e3
    res[p] = ms
    print(f'  padding {p:.3f} nm: {ms:7.2f} ms/step  {345.6 / ms:6.1f} ns/day  ({n} steps)', flush=True)
base = res.get(0.225, res[paddings[0]]); best = min(res, key=res.get)
print(f'best: padding {best:.3f} nm, {res[best]:.2f} ms/step, {base / res[best]:.2f}x the stock padding\'s speed')
