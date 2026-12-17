"""The CPU neighbor list built by libOpenMMOptCPU (cpu/OmmCpu.cpp) against OpenMM's own build: forces, then speed.

  python -u cpu/fastlist_check.py --lib=PATH/libOpenMMOptCPU.so [--systems=dhfr,dhfr-npt,dhfr-nopbc,dhfr-dodec]
         [--threads=8] [--steps=2000] [--seconds=8] [--amber-suite=DIR] [--speed-only] [--check-only]

Run from the openmm-opt checkout (tests/systems.py builds the systems as the benchmarks do: 0.9 nm cutoff, PME at
5e-4, HBonds, hydrogen mass 1.5 amu, LangevinMiddleIntegrator at 4 fs, 300 K). OPENMM_CPU_THREADS is set to --threads
before any Context, so the CPU PME's own thread pool (which otherwise takes every core) uses the same count.

The library is installed before any Context, so every CPU Context runs its kernel; ommCpuSetFastList(0) makes it
build with OpenMM's code (CpuNeighborList::computeNeighborList) instead, on the same rebuild test. Systems:
  dhfr, apoa1, ... (tests/systems.py)  as built there; NVT
  NAME-npt                             with a MonteCarloBarostat (1 bar, every 25 steps): the box changes
  NAME-nopbc                           NonbondedForce CutoffNonPeriodic, no box: the non-periodic grid
  water-dodec                          TIP3P in a rhombic dodecahedron (triclinic): OpenMM's build (the fallback)
  water-small                          TIP3P in a 3 nm cube, narrower than the build here takes: OpenMM's build

Check, per system: a Context on the list here runs --steps steps in 4 parts; after each, its forces and energy against
a fresh Context built with OpenMM's code at the same positions and box. A pair missing from either list shows as a
force difference far above float rounding (~1e-7 relative: the two lists hold the pairs in different orders, so the
sums round differently).
Speed, per system: one Context, the list here and OpenMM's build in turn (each 300 untimed steps, then --seconds
timed), twice each."""
import argparse, ctypes, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--lib', required=True)
ap.add_argument('--systems', default='dhfr,dhfr-npt,dhfr-nopbc,water-dodec,water-small')
ap.add_argument('--amber-suite', default=None)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--seconds', type=float, default=8.0)
ap.add_argument('--speed-only', action='store_true')
ap.add_argument('--check-only', action='store_true')
a = ap.parse_args()
os.environ['OPENMM_CPU_THREADS'] = str(a.threads)
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'tests'))
import systems

lib = ctypes.CDLL(os.path.abspath(a.lib))
err = ctypes.create_string_buffer(1024)
if lib.ommCpuInstall(err, len(err)): sys.exit(err.value.decode())
lib.ommCpuSetProlate(0)     # OpenMM's own NonbondedForce kernel in both arms: this checks the list, not the split
def fast(on): lib.ommCpuSetFastList(1 if on else 0)
def stats(reset):
    sec, n = ctypes.c_double(), ctypes.c_longlong()
    lib.ommCpuListStats(ctypes.byref(sec), ctypes.byref(n), 1 if reset else 0)
    return sec.value, n.value
cpu = mm.Platform.getPlatformByName('CPU')
KJ = u.kilojoule_per_mole

def build(name):
    if name.startswith('water-'): return water(name)
    base, _, kind = name.partition('-')
    system, pos, box = systems.make(base, 0.9, 5e-4, 1.5, a.amber_suite)
    if kind == 'npt':
        system.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    elif kind == 'nopbc':
        for f in system.getForces():
            if isinstance(f, mm.NonbondedForce): f.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
            elif isinstance(f, mm.MonteCarloBarostat): raise SystemExit('nopbc with a barostat')
        box = None
    elif kind:
        raise SystemExit(f'unknown variant {kind}')
    return system, pos, box

def water(name):
    from openmm import app
    ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')
    m = app.Modeller(app.Topology(), [])
    if name == 'water-dodec':
        m.addSolvent(ff, model='tip3p', boxSize=mm.Vec3(4.0, 4.0, 4.0) * u.nanometer, boxShape='dodecahedron')
    elif name == 'water-small':
        m.addSolvent(ff, model='tip3p', boxSize=mm.Vec3(3.0, 3.0, 3.0) * u.nanometer)
    else:
        raise SystemExit(f'unknown system {name}')
    system = ff.createSystem(m.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, hydrogenMass=1.5 * u.amu, ewaldErrorTolerance=5e-4)
    return system, m.positions, m.topology.getPeriodicBoxVectors()

def context(system, pos, box, seed=1):
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.004 * u.picoseconds)
    integ.setConstraintTolerance(1e-5); integ.setRandomNumberSeed(seed)
    c = mm.Context(system, integ, cpu, {'Threads': str(a.threads)})
    if box is not None: c.setPeriodicBoxVectors(*box)
    c.setPositions(pos)
    return c, integ

def forces(c):
    s = c.getState(getForces=True, getEnergy=True)
    return s.getForces(asNumpy=True).value_in_unit(KJ / u.nanometer), s.getPotentialEnergy().value_in_unit(KJ)

def against_stock(st, system, periodic):
    fast(False)
    ref, ri = context(system, st.getPositions(), st.getPeriodicBoxVectors() if periodic else None)
    fr, er = forces(ref)
    fast(True)
    del ref, ri
    return fr, er

bad = 0
for name in a.systems.split(','):
    system, pos, box = build(name)
    periodic = box is not None
    fast(True)
    c, integ = context(system, pos, box)
    # a freshly built water box is minimized to convergence: after 200 iterations it can still blow up at 4 fs, with
    # OpenMM's own list too (one seed in four within 500 steps)
    mm.LocalEnergyMinimizer.minimize(c, 10, 0 if name.startswith('water-') else 200)
    c.setVelocitiesToTemperature(300 * u.kelvin, 1)
    print(f'{name}: {system.getNumParticles()} atoms, OpenMM {mm.__version__} CPU, {a.threads} threads', flush=True)
    if not a.speed_only:
        part = a.steps // 4
        for k in range(5):
            if k: integ.step(part)
            st = c.getState(getForces=True, getEnergy=True, getPositions=True)
            f = st.getForces(asNumpy=True).value_in_unit(KJ / u.nanometer); e = st.getPotentialEnergy().value_in_unit(KJ)
            fr, er = against_stock(st, system, periodic)
            rel = float(np.sqrt(((f - fr) ** 2).sum() / (fr ** 2).sum()))
            worst = float(np.abs(f - fr).max())
            ok = rel < 1e-5 and abs(e - er) < 1e-5 * abs(er)
            bad += not ok
            print(f'  step {k * part:5d}: forces rel RMS {rel:.2e} (largest {worst:.2e} kJ/mol/nm), energy {e:.3f} vs '
                  f'{er:.3f} -> {"ok" if ok else "FAIL"}', flush=True)
    if not a.check_only:
        res = {True: [], False: []}
        for rep in range(2):
            for on in (True, False):
                fast(on); integ.step(300); c.getState(getEnergy=True)
                t0 = time.perf_counter(); integ.step(20); c.getState(getEnergy=True); per = (time.perf_counter() - t0) / 20
                n = max(50, int(a.seconds / per))
                stats(True)
                t0 = time.perf_counter(); integ.step(n); c.getState(getEnergy=True)
                res[on].append((time.perf_counter() - t0) / n * 1e3)
                bt, nb = stats(True)
                print(f'    {"here  " if on else "OpenMM"}: {res[on][-1]:.2f} ms/step; {nb} builds in {n} steps '
                      f'(every {n / max(nb, 1):.1f}), {bt / max(nb, 1) * 1e3:.2f} ms each, '
                      f'{bt / n * 1e3:.2f} ms/step', flush=True)
        fast(True)
        mf, ms = min(res[True]), min(res[False])
        print(f'  speed: list here {mf:.2f} ms/step ({345.6 / mf:.1f} ns/day), OpenMM build {ms:.2f} ms/step '
              f'({345.6 / ms:.1f} ns/day) -> {ms / mf:.2f}x   [runs {", ".join(f"{x:.2f}" for x in res[True])} | '
              f'{", ".join(f"{x:.2f}" for x in res[False])}]', flush=True)
    del c, integ
print('all ok' if not bad else f'{bad} FAILED')
sys.exit(1 if bad else 0)
