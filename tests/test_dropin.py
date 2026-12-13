"""openmm-opt's drop-in, run the way a production script runs: the System loaded from XML, an app.Simulation, unit
Quantities for every argument, StateDataReporter and DCDReporter every 100 ps, and steps taken in 10 ps blocks. The
same script runs on stock OpenMM in the same process.
  python tests/test_dropin.py [--system=dhfr] [--seconds=10] [--nvt]
DHFR at production settings: 1.0 nm cutoff, PME tolerance 5e-4, HBonds and rigid water, hydrogen mass 1.5 amu,
LangevinMiddle 4 fs at 300 K with friction 1/ps, MonteCarloBarostat 1 bar every 25 steps (none with --nvt),
CMMotionRemover, CUDA mixed precision, DeterministicForces. Arms:
  stock                  openmm.LangevinMiddleIntegrator, plugin off
  drop-in                the same script, plugin on (openmm-opt's force, OpenMM's integrator)
  openmm-opt integrator  the same script with one line changed: from openmm_opt import LangevinMiddleIntegrator
Checks:
  forces     openmm-opt's against stock's on the same positions: relative RMS under 1e-3, and not bitwise equal (else openmm-opt
             did not take the force)
  dynamics   each arm runs without NaN, temperature within 300 +- 10 K, volume within 1% of stock's (NPT only)
  speed      ns/day of each arm, reporters and all
  setTemperature  the openmm-opt integrator's temperature changed mid-run (as heating does) is the one the system goes to
"""
import argparse, os, sys, tempfile, time
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
from openmm import XmlSerializer
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import openmm_opt, systems

ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--amber-suite', default=None)
ap.add_argument('--seconds', type=float, default=10.0)
ap.add_argument('--nvt', action='store_true', help='no barostat (constant volume)')
a = ap.parse_args()
openmm_opt.load()
CUDA = mm.Platform.getPlatformByName('CUDA')
PROPS = {'Precision': 'mixed', 'DeterministicForces': 'true'}
TIMESTEP = 4 * u.femtoseconds
BLOCK = 2500            # steps per simulation.step() call (10 ps)
REPORT = 25000          # reporter interval (100 ps)
out = tempfile.mkdtemp(prefix='openmm_opt_test_')
fails = []

def check(name, ok, msg):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {msg}"); sys.stdout.flush()
    if not ok: fails.append(name)

def build():
    s, pos, box = systems.make(a.system, 1.0, 5e-4, 1.5, a.amber_suite)
    if not a.nvt: s.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    if not any(isinstance(f, mm.CMMotionRemover) for f in s.getForces()): s.addForce(mm.CMMotionRemover(1))   # (createSystem's own, every step, where it has one: not a second)
    # production loads its System from XML: do the same, so the serialized NonbondedForce is what the plugin sees
    path = os.path.join(out, 'system.xml')
    with open(path, 'w') as f: f.write(XmlSerializer.serialize(s))
    with open(path) as f: s = XmlSerializer.deserialize(f.read())
    return s, pos

def simulation(topology, s, pos, dropIn, ommIntegrator=False, tag=None):
    openmm_opt.set_drop_in(dropIn)
    if ommIntegrator: from openmm_opt import LangevinMiddleIntegrator
    else: from openmm import LangevinMiddleIntegrator
    integ = LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, TIMESTEP)
    integ.setRandomNumberSeed(1)
    sim = app.Simulation(topology, s, integ, CUDA, PROPS)
    sim.context.setPositions(pos); sim.context.setVelocitiesToTemperature(300 * u.kelvin, 1)
    if tag:
        sim.reporters.append(app.StateDataReporter(os.path.join(out, f'{tag}.csv'), REPORT, step=True, time=True,
                             potentialEnergy=True, temperature=True, volume=True, density=True, speed=True))
        sim.reporters.append(app.DCDReporter(os.path.join(out, f'{tag}.dcd'), REPORT))
    return sim

def temperature(sim):
    return 2 * sim.context.getState(getEnergy=True).getKineticEnergy().value_in_unit(u.kilojoule_per_mole) / (dof * 0.00831446261815324)

s, pos = build()
top = app.Topology()   # (DCDReporter needs only the atom count)
top.setPeriodicBoxVectors(s.getDefaultPeriodicBoxVectors())
ch = top.addChain(); res_ = top.addResidue('X', ch)
for i in range(s.getNumParticles()): top.addAtom('X', None, res_)
dof = 3 * s.getNumParticles() - s.getNumConstraints() - 3
dt_ps = TIMESTEP.value_in_unit(u.picosecond)

print(f'== forces ({a.system}, {s.getNumParticles()} atoms, {"NVT" if a.nvt else "NPT"})')
f = {}
for arm in (False, True):
    sim = simulation(top, s, pos, arm)
    f[arm] = sim.context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    del sim
rel = np.sqrt(np.mean(np.sum((f[True] - f[False]) ** 2, 1)) / np.mean(np.sum(f[False] ** 2, 1)))
check('openmm-opt takes the force', not np.array_equal(f[True], f[False]), 'forces differ from stock (openmm-opt computed them)' if not np.array_equal(f[True], f[False]) else 'bitwise equal to stock: openmm-opt did not take the NonbondedForce')
check('force accuracy', rel < 1e-3, f'relative RMS difference from stock {rel:.2e} (limit 1e-3)')

print(f'== dynamics and speed ({a.seconds:.0f} s each after a 10 ps warm-up; reporters every {REPORT * dt_ps:.0f} ps to {out})')
res = {}
for name, dropIn, ommInt in (('stock', False, False), ('drop-in', True, False), ('openmm-opt integrator', True, True)):
    sim = simulation(top, s, pos, dropIn, ommInt, tag=name.replace(' ', '_'))
    sim.step(BLOCK)
    steps, t0, temps, vols = 0, time.time(), [], []
    while time.time() - t0 < a.seconds:
        sim.step(BLOCK); steps += BLOCK
        st = sim.context.getState(getEnergy=True)
        temps.append(temperature(sim))
        vols.append(st.getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3))
    el = time.time() - t0
    res[name] = (steps * dt_ps * 86400e-3 / el, float(np.mean(temps)), float(np.mean(vols)), bool(np.all(np.isfinite(temps))))
    print(f'  {name:21s} {res[name][0]:8.1f} ns/day   T {res[name][1]:6.1f} K   V {res[name][2]:7.2f} nm^3   ({steps} steps)')
    del sim
for name, (nsday, T, V, finite) in res.items():
    check(f'{name} runs', finite and abs(T - 300) < 10, f'T {T:.1f} K' + ('' if finite else ', NaN'))
    if name != 'stock' and not a.nvt: check(f'{name} volume', abs(V / res['stock'][2] - 1) < 0.01, f'{V:.2f} vs stock {res["stock"][2]:.2f} nm^3')
# setTemperature mid-run, as an equilibration's heating does: the openmm-opt integrator's graphs take the new temperature
print('== setTemperature (openmm-opt integrator: 300 K, then 350 K)')
sim = simulation(top, s, pos, True, True)
sim.step(1000)
sim.integrator.setTemperature(350 * u.kelvin)
got = sim.integrator.getTemperature().value_in_unit(u.kelvin)
sim.step(2500)   # (friction 1/ps: ~10 relaxation times)
temps = []
for _ in range(20):
    sim.step(100); temps.append(temperature(sim))
check('setTemperature', got == 350 and abs(np.mean(temps) - 350) < 10, f'getTemperature {got:.0f} K, T after {np.mean(temps):.1f} K (want 350 +- 10)')
del sim
print(f"  speed: drop-in {res['drop-in'][0] / res['stock'][0]:.2f}x stock, openmm-opt integrator {res['openmm-opt integrator'][0] / res['stock'][0]:.2f}x stock")
print('ALL PASS' if not fails else f'FAILED: {", ".join(fails)}')
sys.exit(1 if fails else 0)
