"""The CPU speed benchmark: stock OpenMM or openmm-opt's CPU library on OpenMM's CPU platform, with the systems,
settings and timing of benchmark.py (OpenMM's own benchmark settings), which stays as it is for the GPU numbers:

  - dhfr, apoa1, jac, cellulose, stmv built as benchmark.py builds them (PME, cutoff 0.9 nm, Ewald tolerance 5e-4,
    HBonds, rigid water, hydrogen mass 1.5 amu, createSystem's CMMotionRemover every step)
  - LangevinMiddle at 300 K, 1/ps, 4 fs, constraint tolerance 1e-5; velocities start at zero
  - NPT adds a MonteCarloBarostat at 1 bar, 300 K, every 25 steps
  - 500 untimed warm-up steps, then integrator.step(3000) + getState(getEnergy) timed, repeated until two consecutive
    runs agree within 5% (at most 6 runs); the last run is the result
  - the CPU platform with --threads threads (both arms the same). Stock runs without DeterministicForces (its fastest)

Arms, one per process (the library replaces OpenMM's CPU kernels in the process that loads it):
  stock       OpenMM's own CPU kernels
  list        openmm-opt's CPU library with the prolate split off (OPENMM_OPT_ELECTROSTATICS=pme): its neighbor list
              alone, with OpenMM's PME
  openmm-opt  openmm-opt's CPU library: its neighbor list and the prolate split

  python -u benchmarks/benchmark_cpu.py --arm=stock|list|openmm-opt --lib=PATH/libOpenMMOptCPU.so \\
      --system=dhfr|apoa1|jac|cellulose|stmv --ensemble=nvt|npt [--threads=N] [--amber-suite=DIR]

Every system and arm, one session:
  for s in dhfr apoa1; do for e in nvt npt; do for a in stock list openmm-opt; do
    python -u benchmarks/benchmark_cpu.py --arm=$a --lib=cpu/build/libOpenMMOptCPU.so --system=$s --ensemble=$e --threads=10
  done; done; done 2>&1 | tee bench_cpu.log
"""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['stock', 'list', 'openmm-opt'])
ap.add_argument('--lib', default=None, help="openmm-opt's CPU library (cpu/: libOpenMMOptCPU.so, or .dylib on macOS)")
ap.add_argument('--system', default='dhfr', choices=['dhfr', 'apoa1', 'jac', 'cellulose', 'stmv'])
ap.add_argument('--ensemble', default='nvt', choices=['nvt', 'npt'])
ap.add_argument('--threads', type=int, default=None, help="the CPU platform's threads (default: OpenMM's, every core)")
ap.add_argument('--amber-suite', default=None, help='the unpacked Amber20 benchmark suite (jac, cellulose, stmv)')
a = ap.parse_args()
if a.arm != 'stock' and not a.lib: sys.exit(f'--arm={a.arm} needs --lib')
if a.arm == 'list': os.environ['OPENMM_OPT_ELECTROSTATICS'] = 'pme'
import openmm as mm, openmm.app as app, openmm.unit as u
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
if npt: s.addForce(mm.MonteCarloBarostat(1.0 * u.bar, T, 25))

if a.arm != 'stock': mm.Platform.loadPluginLibrary(os.path.abspath(a.lib))   # as a user loads it
props = {} if a.threads is None else {'Threads': str(a.threads)}
integ = mm.LangevinMiddleIntegrator(T, FRIC, DT)
integ.setConstraintTolerance(1e-5)
c = mm.Context(s, integ, mm.Platform.getPlatformByName('CPU'), props)
c.setPositions(pdb.positions)
threads = c.getPlatform().getPropertyValue(c, 'Threads')

integ.step(500); c.getState(getEnergy=True)
# each arm times what it says: the split's mesh (no Gaussian, alpha 0) only in openmm-opt; the library's list in both
nb = next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce))
alpha = nb.getPMEParametersInContext(c)[0]
if (a.arm == 'openmm-opt') != (alpha == 0): sys.exit(f'{a.arm}: the prolate split is {"on" if alpha == 0 else "off"} (alpha {alpha})')
if a.arm != 'stock':
    import ctypes
    lib = ctypes.CDLL(os.path.abspath(a.lib))
    secs, builds = ctypes.c_double(0), ctypes.c_longlong(0)
    lib.ommCpuListStats(ctypes.byref(secs), ctypes.byref(builds), 0)
    if a.arm == 'list' and builds.value == 0: sys.exit('list: openmm-opt\'s neighbor list never built')

def run():
    t0 = time.perf_counter(); integ.step(3000); c.getState(getEnergy=True)
    return (time.perf_counter() - t0) * 1000 / 3000   # ms/step
runs = [run()]
for _ in range(5):
    runs.append(run())
    if abs(runs[-1] - runs[-2]) / runs[-2] <= 0.05: break
ms = runs[-1]
ns_day = 86_400_000.0 / ms * 4.0 / 1e6
print(json.dumps({'arm': a.arm, 'system': a.system, 'ensemble': a.ensemble, 'atoms': s.getNumParticles(), 'threads': threads,
                  'runs_ms': runs, 'ms_per_step': ms, 'ns_day': ns_day, 'openmm': mm.__version__}))
print(f'{a.arm:10s} {a.system} {a.ensemble.upper()}: {ms:.2f} ms/step  {ns_day:.1f} ns/day  {threads} threads  '
      f'(runs {", ".join(f"{r:.2f}" for r in runs)})', flush=True)
