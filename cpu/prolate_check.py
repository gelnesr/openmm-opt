"""The prolate split on OpenMM's CPU platform (cpu/OmmCpuProlate.cpp): its forces and energy against OpenMM's PME
converged (tolerance 1e-6), its forces against its own energy's derivative, and its speed against OpenMM's PME.

  python -u cpu/prolate_check.py --lib=PATH/libOpenMMOptCPU.so [--systems=dhfr,dhfr-npt] [--threads=8] [--seconds=8]
         [--amber-suite=DIR] [--check-only] [--speed-only] [--no-stock]

Run from the openmm-opt checkout (tests/systems.py: 0.9 nm cutoff, PME at 5e-4 - the split's default case - HBonds,
hydrogen mass 1.5 amu; LangevinMiddleIntegrator 4 fs, 300 K).

Accuracy: after 500 steps, at the same positions - the split; OpenMM's CPU PME at the system's tolerance (5e-4); and
OpenMM's CPU PME at 1e-6, the reference. The GPU engine's split measured 2.75e-4 force rel RMS on DHFR against it
(plugin/OmmForce.cu); stock PME at 5e-4 sits near 3e-4. Consistency: along a path moving every atom 0.02 nm RMS in a
random direction, the energy change against the integral of -F.dx (within 1e-4): the forces are the energy's gradient. Groups: the direct and
reciprocal parts (setReciprocalSpaceForceGroup) add to the whole."""
import argparse, ctypes, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--lib', required=True)
ap.add_argument('--systems', default='dhfr,dhfr-npt')
ap.add_argument('--amber-suite', default=None)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--seconds', type=float, default=8.0)
ap.add_argument('--check-only', action='store_true')
ap.add_argument('--speed-only', action='store_true')
ap.add_argument('--no-stock', action='store_true', help="time the split only (compare with stock times already measured by this script)")
a = ap.parse_args()
os.environ['OPENMM_CPU_THREADS'] = str(a.threads)
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'tests'))
import systems

lib = ctypes.CDLL(os.path.abspath(a.lib))
err = ctypes.create_string_buffer(1024)
if lib.ommCpuInstall(err, len(err)): sys.exit(err.value.decode())
cpu = mm.Platform.getPlatformByName('CPU')
KJ = u.kilojoule_per_mole; NM = u.nanometer

def build(name, tol=5e-4):
    base, _, kind = name.partition('-')
    if name in systems.NAMES: base, kind = name, ''
    system, pos, box = systems.make(base, 0.9, tol, 1.5, a.amber_suite)
    if kind == 'npt': system.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    elif kind: raise SystemExit(f'unknown variant {kind}')
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce): f.setReciprocalSpaceForceGroup(1)
    return system, pos, box

def context(system, pos, box, prolate, seed=1):
    lib.ommCpuSetProlate(1 if prolate else 0)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.004 * u.picoseconds)
    integ.setConstraintTolerance(1e-5); integ.setRandomNumberSeed(seed)
    c = mm.Context(system, integ, cpu, {'Threads': str(a.threads)})
    c.setPeriodicBoxVectors(*box); c.setPositions(pos)
    lib.ommCpuSetProlate(-1)
    return c, integ

def fe(c, groups=-1):
    s = c.getState(getForces=True, getEnergy=True, groups=groups)
    return s.getForces(asNumpy=True).value_in_unit(KJ / NM), s.getPotentialEnergy().value_in_unit(KJ)

def rel(f, r): return float(np.sqrt(((f - r) ** 2).sum() / (r ** 2).sum()))

bad = 0
for name in a.systems.split(','):
    system, pos, box = build(name)
    c, integ = context(system, pos, box, True)
    print(f'{name}: {system.getNumParticles()} atoms, OpenMM {mm.__version__} CPU, {a.threads} threads; '
          f'mesh {c.getSystem().getForce([isinstance(f, mm.NonbondedForce) for f in system.getForces()].index(True)).getPMEParametersInContext(c)[1:]}',
          flush=True)
    mm.LocalEnergyMinimizer.minimize(c, 10, 200); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
    if not a.speed_only:
        integ.step(500)
        st = c.getState(getPositions=True)
        P, B = st.getPositions(asNumpy=True), st.getPeriodicBoxVectors()
        prof = (ctypes.c_double * 12)()
        lib.ommCpuProlateStats(prof, 1)
        f, e = fe(c)
        lib.ommCpuProlateStats(prof, 1)
        taken = prof[9] > 0       # the split's kernel ran (it times each of its steps), or OpenMM's own did
        fd, ed = fe(c, {0}); fr_, er_ = fe(c, {1})
        sref, _, _ = build(name, 1e-6)
        r, ri = context(sref, P, B, False); fref, eref = fe(r); del r, ri
        s5, _, _ = build(name)
        p5, pi5 = context(s5, P, B, False); f5, e5 = fe(p5)
        ra, rs = rel(f, fref), rel(f5, fref)
        print(f'  against PME at 1e-6: split forces rel RMS {ra:.2e}, energy {e - eref:+.2f} kJ/mol;  '
              f'stock PME 5e-4: {rs:.2e}, {e5 - eref:+.2f}', flush=True)
        if taken:
            ok1 = ra < 4e-4 and abs(e - eref) < max(25.0, 3 * abs(e5 - eref))
        else:   # a case the split leaves to OpenMM (a triclinic box, ...): then it must be OpenMM's PME, as stock
            ok1 = rel(f, f5) < 1e-5 and abs(e - e5) < 1e-5 * abs(e5)
            print(f'  not the split\'s case: OpenMM\'s own PME ran; against stock PME 5e-4: forces {rel(f, f5):.1e}, '
                  f'energy {e - e5:+.2e} kJ/mol', flush=True)
        # the forces as the energy's gradient: the energy change along a path (every atom moved 0.02 nm RMS along a
        # random direction, 40 intervals) against the integral of -F.dx (Simpson). A two-point finite difference can't
        # tell: the CPU platform sums energy in float, and stock PME misses it by 1e-2 at any step size.
        x0 = np.asarray(P.value_in_unit(NM))
        rng = np.random.default_rng(1); d = rng.normal(size=x0.shape); d /= np.linalg.norm(d); D = 0.02 * np.sqrt(len(x0))
        def work(cc, n=40):
            E, W = [], []
            for t in np.linspace(0, 1, n + 1):
                cc.setPositions((x0 + t * D * d) * NM)
                ff, ee = fe(cc); E.append(ee); W.append(-float((ff * d).sum()) * D)
            cc.setPositions(P)
            return E[-1] - E[0], (W[0] + W[-1] + 4 * sum(W[1:-1:2]) + 2 * sum(W[2:-1:2])) / (3 * n)
        dE, wk = work(c); dE5, wk5 = work(p5); del p5, pi5
        ok2 = abs(dE - wk) < 1e-4 * abs(dE)
        print(f'  work: dE {dE:.2f} against integral of -F.dx {wk:.2f} kJ/mol ({abs(dE - wk) / abs(dE):.1e}); '
              f'stock PME 5e-4: {abs(dE5 - wk5) / abs(dE5):.1e}', flush=True)
        ok3 = abs(ed + er_ - e) < 1e-3 * abs(e) and rel(fd + fr_, f) < 1e-6
        print(f'  groups: direct {ed:.2f} + reciprocal {er_:.2f} = {ed + er_:.2f} against {e:.2f}', flush=True)
        ok = ok1 and ok2 and ok3
        bad += not ok
        print(f'  -> {"ok" if ok else "FAIL"}', flush=True)
    if not a.check_only:
        res = {}
        arms = [('split', (c, integ))]
        if not a.no_stock:
            p, pi = context(system, pos, box, False)
            st = c.getState(getPositions=True, getVelocities=True)
            p.setPositions(st.getPositions()); p.setVelocities(st.getVelocities()); p.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
            arms.append(('PME', (p, pi)))
        for rep in range(2):
            for key, (cc, ii) in arms:
                ii.step(200); cc.getState(getEnergy=True)
                t0 = time.perf_counter(); ii.step(20); cc.getState(getEnergy=True); per = (time.perf_counter() - t0) / 20
                n = max(50, int(a.seconds / per))
                t0 = time.perf_counter(); ii.step(n); cc.getState(getEnergy=True)
                res.setdefault(key, []).append((time.perf_counter() - t0) / n * 1e3)
        ms = min(res['split'])
        if a.no_stock: print(f'  speed: split {ms:.2f} ms/step ({345.6 / ms:.1f} ns/day)', flush=True)
        else:
            mp = min(res['PME'])
            print(f'  speed: split {ms:.2f} ms/step ({345.6 / ms:.1f} ns/day), OpenMM PME {mp:.2f} ms/step '
                  f'({345.6 / mp:.1f} ns/day) -> {mp / ms:.2f}x', flush=True)
            del p, pi
    del c, integ
print('all ok' if not bad else f'{bad} FAILED')
sys.exit(1 if bad else 0)
