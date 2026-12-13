"""The README's speed benchmark: stock OpenMM or openmm-opt on one system, at the settings of OpenMM's own benchmark
script (examples/benchmark.py):

  - dhfr: 5dfr_solv-cube_equil.pdb with amber99sb.xml + tip3p.xml (in tests/data); apoa1: apoa1.pdb with
    amber14-all.xml + amber14/tip3p.xml (from an OpenMM install's share/openmm/examples/benchmarks, or OpenMM's source)
  - jac, cellulose, stmv: the Amber20 benchmark suite's PME systems (https://ambermd.org/Amber20_Benchmark_Suite.tar.gz),
    PME/Topologies/<name>.prmtop and PME/Coordinates/<name>.inpcrd under --amber-suite, as benchmark.py builds
    amber20-dhfr, amber20-cellulose and amber20-stmv
  - createSystem with PME, cutoff 0.9 nm, the default Ewald tolerance (5e-4), HBonds, rigid water, hydrogen mass
    1.5 amu, and createSystem's own CMMotionRemover (every step)
  - LangevinMiddle at 300 K, 1/ps, 4 fs, constraint tolerance 1e-5, mixed precision; velocities start at zero
  - NPT adds a MonteCarloBarostat at 1 bar, 300 K, every 25 steps
  - 500 untimed warm-up steps, then integrator.step(3000) + getState(getEnergy) timed, repeated until two consecutive
    runs agree within 5% (at most 6 runs); the last run is the result
  - stock: OpenMM's own kernels with DeterministicForces on; openmm-opt: its LangevinMiddleIntegrator

One arm per process (the plugin replaces OpenMM's kernels in the process that loads it):
  python -u benchmarks/benchmark.py --arm=stock|openmm-opt --system=dhfr|apoa1|jac|cellulose|stmv --ensemble=nvt|npt \\
      [--wait-tuned] [--amber-suite=DIR]

--wait-tuned (openmm-opt): step until its pair-list timing is done before timing, so the timed runs see the settings it
chose. The README's numbers use it.

The README's tables, every system both ways in one session:
  for s in dhfr jac apoa1 cellulose stmv; do for a in stock openmm-opt; do for e in nvt npt; do
    w=; [ $a = openmm-opt ] && w=--wait-tuned
    python -u benchmarks/benchmark.py --arm=$a --system=$s --ensemble=$e --amber-suite=DIR $w
  done; done; done 2>&1 | tee bench.log
"""
import argparse, json, os, sys, time
import openmm as mm, openmm.app as app, openmm.unit as u

ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['stock', 'openmm-opt'])
ap.add_argument('--system', default='dhfr', choices=['dhfr', 'apoa1', 'jac', 'cellulose', 'stmv'])
ap.add_argument('--ensemble', default='nvt', choices=['nvt', 'npt'])
ap.add_argument('--amber-suite', default=None, help='the unpacked Amber20 benchmark suite (jac, cellulose, stmv)')
ap.add_argument('--wait-tuned', action='store_true')
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests')); import systems

FF = {'dhfr': ('amber99sb.xml', 'tip3p.xml'), 'apoa1': ('amber14-all.xml', 'amber14/tip3p.xml')}
PDB = {'dhfr': '5dfr_solv-cube_equil.pdb', 'apoa1': 'apoa1.pdb'}
AMBER = {'jac': 'JAC', 'cellulose': 'Cellulose', 'stmv': 'STMV'}
npt = a.ensemble == 'npt'

if a.system in AMBER:
    if not a.amber_suite: sys.exit(f'{a.system}: needs --amber-suite (the unpacked Amber20_Benchmark_Suite.tar.gz)')
    prmtop = app.AmberPrmtopFile(os.path.join(a.amber_suite, f'PME/Topologies/{AMBER[a.system]}.prmtop'))
    pdb = app.AmberInpcrdFile(os.path.join(a.amber_suite, f'PME/Coordinates/{AMBER[a.system]}.inpcrd'))
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometers, constraints=app.HBonds,
                            rigidWater=True, hydrogenMass=1.5 * u.amu)
    s.setDefaultPeriodicBoxVectors(*pdb.boxVectors)
else:
    pdb = app.PDBFile(systems.bench(PDB[a.system]))
    s = app.ForceField(*FF[a.system]).createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometers,
                                                   constraints=app.HBonds, rigidWater=True, hydrogenMass=1.5 * u.amu)
T, FRIC, DT = 300 * u.kelvin, 1.0 / u.picosecond, 4.0 * u.femtoseconds
props = {'Precision': 'mixed'}
if npt: s.addForce(mm.MonteCarloBarostat(1.0 * u.bar, T, 25))

if a.arm == 'stock':
    try:
        import openmm_opt; openmm_opt.set_drop_in(False)   # (installed: keep OpenMM's own kernels)
    except ImportError: pass
    integ = mm.LangevinMiddleIntegrator(T, FRIC, DT)
    props['DeterministicForces'] = 'true'
else:
    import openmm_opt; openmm_opt.load(); openmm_opt.set_drop_in(True)
    integ = openmm_opt.LangevinMiddleIntegrator(T, FRIC, DT)
integ.setConstraintTolerance(1e-5)
c = mm.Context(s, integ, mm.Platform.getPlatformByName('CUDA'), props)
c.setPositions(pdb.positions)

integ.step(500); c.getState(getEnergy=True)
tuning = 0
if a.wait_tuned and a.arm == 'openmm-opt':
    while not openmm_opt.list_tuned(c) and tuning < 100000:
        integ.step(500); tuning += 500
    c.getState(getEnergy=True)

def run():
    t0 = time.perf_counter(); integ.step(3000); c.getState(getEnergy=True)
    return (time.perf_counter() - t0) * 1000 / 3000   # ms/step
runs = [run()]
for _ in range(5):
    runs.append(run())
    if abs(runs[-1] - runs[-2]) / runs[-2] <= 0.05: break
ms = runs[-1]
ns_day = 86_400_000.0 / ms * 4.0 / 1e6
print(json.dumps({'arm': a.arm, 'system': a.system, 'ensemble': a.ensemble, 'atoms': s.getNumParticles(),
                  'runs_ms': runs, 'ms_per_step': ms, 'ns_day': ns_day, 'tuning': tuning, 'openmm': mm.__version__}))
print(f'{a.arm:10s} {a.system} {a.ensemble.upper()}: {ms * 1000:.1f} us/step  {ns_day:.1f} ns/day  '
      f'(runs {", ".join(f"{r * 1000:.1f}" for r in runs)}){f"  list timing {tuning} steps" if tuning else ""}', flush=True)
