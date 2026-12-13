"""Profile openmm_opt.LangevinMiddleIntegrator alone: DHFR at the same settings as test_dropin.py, a warm-up, then a
short window of steps inside an NVTX range named "profile", so nsys records only those steps (an NVTX range needs no
CUDA context: cudaProfilerStart would make the runtime open one of its own, which an exclusive-process GPU refuses):

  NSYS_NVTX_PROFILER_REGISTER_ONLY=0 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \\
       --cuda-graph-trace=node --capture-range=nvtx --nvtx-capture=profile --capture-range-end=stop \\
       -o omm_prof python -u benchmarks/profile_omm.py
  nsys stats --report cuda_gpu_kern_sum omm_prof.nsys-rep

  python benchmarks/profile_omm.py [--steps=2500] [--nvt] [--system=dhfr] [--tol=5e-4]
(--tol: the NonbondedForce's Ewald error tolerance, which picks omm's accuracy tier: 1e-4 gives its most accurate float one)
"""
import argparse, ctypes, ctypes.util, os, sys, time
import openmm as mm, openmm.app as app, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'tests'))   # (systems.py)
import openmm_opt, systems

ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--amber-suite', default=None)
ap.add_argument('--steps', type=int, default=2500, help='steps recorded (4 fs each)')
ap.add_argument('--nvt', action='store_true')
ap.add_argument('--tol', type=float, default=5e-4, help='Ewald error tolerance (omm accuracy tier)')
ap.add_argument('--cutoff', type=float, default=1.0, help='nonbonded cutoff, nm (other than 1.0: a what-if for timing, not the benchmark)')
ap.add_argument('--mesh', default=None, help='P:c:c1 - openmm-opt\'s window points, split shape and window shape by hand (a what-if)')
a = ap.parse_args()
openmm_opt.load()

def nvtx():
    """libnvToolsExt (CUDA's NVTX v2), or None: then nsys records the whole run"""
    import glob
    names = ['libnvToolsExt.so.1', 'libnvToolsExt.so', ctypes.util.find_library('nvToolsExt')]
    names += glob.glob(os.path.join(sys.prefix, 'lib', 'libnvToolsExt.so*'))
    # (the CUDA toolkit nsys came from, where the environment has none: $NSYS is .../bin/nsys)
    if os.environ.get('NSYS'):
        root = os.path.dirname(os.path.dirname(os.path.realpath(os.environ['NSYS'])))
        for r in (root, os.path.dirname(root)):
            for sub in ('lib64', 'targets/*/lib'): names += glob.glob(os.path.join(r, sub, 'libnvToolsExt.so*'))
    for name in names:
        if not name: continue
        try: return ctypes.CDLL(name)
        except OSError: pass
    print('libnvToolsExt not found: no NVTX range (drop --capture-range from the nsys command)', flush=True)
    return None

s, pos, box = systems.make(a.system, a.cutoff, a.tol, 1.5, a.amber_suite)
if a.mesh:
    import openmm_opt as _oo
    _P, _c, _c1 = a.mesh.split(':'); _i, _nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
    s.addForce(_oo.NonbondedForce(_nb, window_points=int(_P), split=float(_c), window_shape=float(_c1))); s.removeForce(_i)
if not a.nvt: s.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
if not any(isinstance(f, mm.CMMotionRemover) for f in s.getForces()): s.addForce(mm.CMMotionRemover(1))   # (createSystem's own, every step, where it has one: not a second)
from openmm_opt import LangevinMiddleIntegrator
integ = LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds)
integ.setRandomNumberSeed(1)
c = mm.Context(s, integ, mm.Platform.getPlatformByName('CUDA'), {'Precision': 'mixed', 'DeterministicForces': 'true'})
c.setPositions(pos); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
integ.step(5000)                                   # warm-up: graphs captured
while not openmm_opt.list_tuned(c): integ.step(500)   # (the pair list's timing done: the settings the benchmark runs)
c.getState(getEnergy=True)
nv = nvtx()
if nv: nv.nvtxRangePushA(b'profile')
t0 = time.time(); integ.step(a.steps); c.getState(getEnergy=True); el = time.time() - t0
if nv: nv.nvtxRangePop()
print(f'{s.getNumParticles()} atoms, {"NVT" if a.nvt else "NPT"}, tolerance {a.tol:g}: {a.steps} steps in {el:.3f} s = '
      f'{el / a.steps * 1e6:.1f} us/step, {a.steps * 0.004 * 86400e-3 / el:.1f} ns/day (under the profiler)')
