"""Time a serialized System (and its State) as benchmarks/bench.py times its systems, with and without its
CustomExternalForces, to see what one costs a step:
  python -u benchmarks/time_xml.py SYSTEM.xml STATE.xml [--arms stock,openmm-opt] [--warmup 5000] [--steps 10000] [--block 2500]
Each arm runs in its own process (one CUDA context at a time). 4 fs as the State's integrator had it is not assumed:
--dt (fs, default 4). Variants: 'as is', and 'no external' (every CustomExternalForce removed). --chunk 10 takes the
steps in calls of 10, as OpenMM's Simulation.step does (0, the default: one call a block, as benchmarks/bench.py).
"""
import argparse, json, os, statistics, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('system'); ap.add_argument('state')
ap.add_argument('--arms', default='stock,openmm-opt'); ap.add_argument('--dt', type=float, default=4.0)
ap.add_argument('--warmup', type=int, default=5000); ap.add_argument('--steps', type=int, default=10000)
ap.add_argument('--block', type=int, default=2500); ap.add_argument('--chunk', type=int, default=0); ap.add_argument('--child', default=None)
a = ap.parse_args()

if a.child:
    arm, variant = a.child.split(':')
    import openmm as mm
    from openmm import unit as u
    s = mm.XmlSerializer.deserialize(open(a.system).read())
    if variant == 'noext':
        for i in reversed(range(s.getNumForces())):
            if isinstance(s.getForce(i), mm.CustomExternalForce): s.removeForce(i)
    if arm == 'openmm-opt':
        import openmm_opt
        integ = openmm_opt.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, a.dt * u.femtoseconds, tune_list=False)
    else:
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, a.dt * u.femtoseconds)
    c = mm.Context(s, integ, mm.Platform.getPlatformByName('CUDA'), {'Precision': 'mixed', 'DeterministicForces': 'true'})
    st = mm.XmlSerializer.deserialize(open(a.state).read())
    c.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); c.setPositions(st.getPositions()); c.setVelocities(st.getVelocities())
    for p, v in st.getParameters().items():
        try: c.setParameter(p, v)
        except Exception: pass
    integ.step(a.warmup); c.getState(getEnergy=True)
    rates = []
    for _ in range(a.steps // a.block):
        t = time.perf_counter()
        if a.chunk > 0:
            for _ in range(a.block // a.chunk): integ.step(a.chunk)
        else: integ.step(a.block)
        c.getState(getEnergy=True); dt = time.perf_counter() - t
        rates.append(a.block * a.dt * 1e-6 / dt * 86400)
    print(json.dumps(dict(arm=arm, variant=variant, rates=rates, atoms=s.getNumParticles(),
                          ext=sum(isinstance(f, mm.CustomExternalForce) for f in s.getForces()))), flush=True)
    sys.exit(0)

print(f'{os.path.basename(a.system)}, {a.dt:g} fs, mixed, DeterministicForces; warm-up {a.warmup}, {a.steps} timed in blocks of {a.block}'
      + (f', step() {a.chunk} at a time' if a.chunk > 0 else ''), flush=True)
for arm in ['openmm-opt' if x == 'omm' else x for x in a.arms.split(',')]:   # ('omm': openmm-opt's old name)
    for variant in ('asis', 'noext'):
        env = dict(os.environ)
        if arm == 'stock': env['OPENMM_OPT_DISABLE'] = '1'
        cmd = [sys.executable, '-u', os.path.abspath(__file__), a.system, a.state, '--child', f'{arm}:{variant}', '--dt', str(a.dt),
               '--warmup', str(a.warmup), '--steps', str(a.steps), '--block', str(a.block), '--chunk', str(a.chunk)]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith('{')]
        if not line: print(f'  {arm} {variant}: failed\n{out.stdout[-2000:]}{out.stderr[-3000:]}', flush=True); continue
        r = json.loads(line[-1]); med = statistics.median(r['rates']); us = a.dt * 1e-6 / med * 86400 * 1e6
        print(f"  {arm:10} {'as is' if variant == 'asis' else 'no external':12} {med:8.1f} ns/day  {us:6.1f} us/step  "
              f"({r['atoms']} atoms, {r['ext']} CustomExternalForce)", flush=True)
