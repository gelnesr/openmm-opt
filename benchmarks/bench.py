"""Speed benchmark: stock OpenMM, the drop-in, and openmm_opt.LangevinMiddleIntegrator, each in its own process (one
CUDA context at a time, so it runs on an exclusive-process GPU), at the settings of test_dropin.py: 1.0 nm cutoff, PME
tolerance 5e-4, HBonds, hydrogen mass 1.5 amu, LangevinMiddle 4 fs, 300 K, friction 1/ps, MonteCarloBarostat 1 bar
every 25 steps (NPT), CMMotionRemover, CUDA mixed precision, DeterministicForces.

  python -u benchmarks/bench.py [--system=dhfr] [--ensembles=npt,nvt] [--arms=stock,drop-in,openmm-opt]
                           [--warmup=5000] [--steps=10000] [--block=2500] [--save=bench.json]

Arms:
  stock        openmm.LangevinMiddleIntegrator, plugin off
  drop-in      the same, plugin on (openmm-opt's force, OpenMM's integrator)
  openmm-opt   openmm_opt.LangevinMiddleIntegrator, the one-line change. Without a barostat it times its pair list's settings
               in the run's first graphs (tune_list; DeterministicForces does not turn that off for this integrator):
               the warm-up runs on until that is done, and the steps it took past the warm-up are reported
Each arm: a warm-up (graphs captured, list tuned), then --steps steps timed in blocks of --block, the GPU drained after
each block. Reported: median ns/day over the blocks (min and max beside it), and the speed-up over stock.
--save appends one JSON record per run, to compare before and after a change.
"""
import argparse, json, os, statistics, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--amber-suite', default=None)
ap.add_argument('--ensembles', default='npt,nvt')
ap.add_argument('--arms', default='stock,drop-in,openmm-opt')   # ('omm': openmm-opt's old name)
ap.add_argument('--warmup', type=int, default=5000)
ap.add_argument('--steps', type=int, default=10000)
ap.add_argument('--block', type=int, default=2500)
ap.add_argument('--cmm', type=int, default=None, help='CMMotionRemover frequency in place of the default (createSystem\'s, every step); 0 = none (to set beside an engine that removes it itself)')
ap.add_argument('--save', default=None, help='append the results as JSON lines to this file')
ap.add_argument('--label', default='', help='a note saved with the results (e.g. the commit)')
ap.add_argument('--child', default=None, help=argparse.SUPPRESS)
a = ap.parse_args()
DT_PS = 0.004

def child(arm, ensemble):
    import openmm as mm, openmm.unit as u
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'tests'))   # (systems.py)
    import systems
    if arm != 'stock':   # (the stock arm runs without openmm_opt installed, e.g. beside another OpenMM)
        import openmm_opt
        openmm_opt.load()
        openmm_opt.set_drop_in(True)
    else:
        try:
            import openmm_opt; openmm_opt.load(); openmm_opt.set_drop_in(False)
        except ImportError: pass
    s, pos, box = systems.make(a.system, 1.0, 5e-4, 1.5, a.amber_suite)
    if ensemble == 'npt': s.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    if a.cmm is None:
        if not any(isinstance(f, mm.CMMotionRemover) for f in s.getForces()): s.addForce(mm.CMMotionRemover(1))   # (createSystem's own, every step, where it has one: not a second)
    else:
        for i in reversed(range(s.getNumForces())):
            if isinstance(s.getForce(i), mm.CMMotionRemover): s.removeForce(i)
        if a.cmm: s.addForce(mm.CMMotionRemover(a.cmm))
    if arm in ('stock', 'drop-in'): integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, DT_PS * u.picoseconds)
    else: integ = openmm_opt.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, DT_PS * u.picoseconds)
    integ.setRandomNumberSeed(1)
    c = mm.Context(s, integ, mm.Platform.getPlatformByName('CUDA'), {'Precision': 'mixed', 'DeterministicForces': 'true'})
    c.setPositions(pos); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
    integ.step(a.warmup); c.getState(getEnergy=True)
    tuning = 0   # (openmm-opt's list timing, NVT: ~13k-25k steps on DHFR - its candidates' blocks are not the run's speed)
    while arm == 'openmm-opt' and not openmm_opt.list_tuned(c) and tuning < 100000:
        integ.step(500); tuning += 500
    c.getState(getEnergy=True)
    rates = []
    for _ in range(max(1, a.steps // a.block)):
        t0 = time.perf_counter(); integ.step(a.block); c.getState(getEnergy=True); el = time.perf_counter() - t0
        rates.append(a.block * DT_PS * 86400e-3 / el)
    ke = c.getState(getEnergy=True).getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
    dof = 3 * s.getNumParticles() - s.getNumConstraints() - 3
    print(json.dumps({'arm': arm, 'ensemble': ensemble, 'atoms': s.getNumParticles(), 'rates': rates,
                      'T': 2 * ke / (dof * 0.00831446261815324), 'openmm': mm.__version__, 'tuning': tuning}))

if a.child:
    arm, ensemble = a.child.split(':'); child(arm, ensemble); sys.exit(0)

def gpu():
    try: return subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader', '-i', os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]],
                               capture_output=True, text=True).stdout.strip()
    except Exception: return '?'

info = gpu()
print(f'{a.system}, 4 fs, mixed, DeterministicForces; warm-up {a.warmup} steps, {a.steps} timed in blocks of {a.block}; GPU: {info}', flush=True)
results = []
for ens in a.ensembles.split(','):
    rows = {}
    for arm in ['openmm-opt' if x == 'omm' else x for x in a.arms.split(',')]:
        cmd = [sys.executable, '-u', os.path.abspath(__file__), '--child', f'{arm}:{ens}', '--system', a.system,
               '--warmup', str(a.warmup), '--steps', str(a.steps), '--block', str(a.block)]
        if a.amber_suite: cmd += ['--amber-suite', a.amber_suite]
        if a.cmm is not None: cmd += ['--cmm', str(a.cmm)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith('{')]
        if p.returncode or not line:
            print(f'  {ens.upper()} {arm:11s} FAILED (exit {p.returncode})\n' + p.stderr[-2000:], flush=True); continue
        r = json.loads(line[-1]); rows[arm] = r
        med = statistics.median(r['rates'])
        vs = f"{med / statistics.median(rows['stock']['rates']):5.2f}x stock" if 'stock' in rows else ''
        print(f"  {ens.upper()} {arm:11s} {med:8.1f} ns/day  ({min(r['rates']):.1f}-{max(r['rates']):.1f})  "
              f"{86400e-3 * DT_PS / med * 1e6:6.1f} us/step  {vs}  T {r['T']:.0f} K" + (f"  (list timing: {r['tuning']} steps past the warm-up)" if r.get('tuning') else ''), flush=True)
        results.append(dict(r, median=med, gpu=info, system=a.system, label=a.label, when=time.strftime('%Y-%m-%d %H:%M')))
if a.save:
    with open(a.save, 'a') as f:
        for r in results: f.write(json.dumps(r) + '\n')
    print(f'saved to {a.save}')
