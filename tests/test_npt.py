"""NPT with an OpenMM Monte Carlo barostat, using openmm-opt's NonbondedForce (or stock OpenMM's). Reports the density
(mean and block-averaged error after the first quarter of the run), volume, potential energy and speed. No pass/fail threshold.
  python tests/test_npt.py --system=dhfr --arm=omm|stock [--integrator=openmm|omm] [--steps=20000]"""
import argparse, os, sys, time
import numpy as np
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import openmm_opt as omm_openmm, systems
omm_openmm.load(); omm_openmm.set_drop_in(False)   # keep OpenMM's own NonbondedForce stock
ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--amber-suite', default=None); ap.add_argument('--steps', type=int, default=20000)
ap.add_argument('--arm', default='omm'); ap.add_argument('--integrator', default='openmm'); ap.add_argument('--kind', default='iso', help='the barostat: iso (MonteCarloBarostat), aniso (MonteCarloAnisotropicBarostat), membrane (MonteCarloMembraneBarostat, x and y together, z free, no tension)'); ap.add_argument('--barostat', default='device', help="omm's integrator: the moves on the device, or 'openmm' - OpenMM's barostat's own"); ap.add_argument('--dt', type=float, default=2.0); ap.add_argument('--hmass', type=float, default=None)
a = ap.parse_args()
s, pos, box = systems.make(a.system, 0.9, 5e-4, a.hmass, a.amber_suite)
for f in s.getForces():
    if isinstance(f, mm.NonbondedForce): f.setUseDispersionCorrection(True)
if a.arm == 'omm':
    i, nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
    s.addForce(omm_openmm.NonbondedForce(nb)); s.removeForce(i)
s.addForce({'iso': lambda: mm.MonteCarloBarostat(1*u.bar, 300*u.kelvin, 25),
            'aniso': lambda: mm.MonteCarloAnisotropicBarostat(mm.Vec3(1, 1, 1)*u.bar, 300*u.kelvin, True, True, True, 25),
            'flexible': lambda: mm.MonteCarloFlexibleBarostat(1*u.bar, 300*u.kelvin, 25),
            'membrane': lambda: mm.MonteCarloMembraneBarostat(1*u.bar, 0*u.bar*u.nanometer, 300*u.kelvin, mm.MonteCarloMembraneBarostat.XYIsotropic, mm.MonteCarloMembraneBarostat.ZFree, 25)}[a.kind]())
integ = (omm_openmm.LangevinMiddleIntegrator(300, 1, a.dt * 1e-3, barostat=a.barostat) if a.integrator == 'omm' else
         mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, a.dt*1e-3*u.picoseconds))
c = mm.Context(s, integ, mm.Platform.getPlatformByName('CUDA'), {'Precision': 'mixed'}); c.setPositions(pos); c.setVelocitiesToTemperature(300*u.kelvin)
mass = sum(s.getParticleMass(i).value_in_unit(u.dalton) for i in range(s.getNumParticles()))
vols, pes, t = [], [], time.perf_counter()
for blk in range(a.steps // 500):
    integ.step(500)
    st = c.getState(getEnergy=True)
    v = st.getPeriodicBoxVolume().value_in_unit(u.nanometer**3); vols.append(v); pes.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
dt = time.perf_counter() - t
rho = lambda v: mass * 1.66054 / v   # kg/m^3 (1 Da/nm^3 = 1.66054 kg/m^3)
h = len(vols) // 2
bs = omm_openmm.barostat_state(c) if a.integrator == 'omm' else None
q = len(vols) // 4; d = [rho(v) for v in vols[q:]]
# Standard error of the mean from 8 blocks of the samples after the first quarter.
nb_ = 8; blocks = [np.mean(d[i * len(d) // nb_:(i + 1) * len(d) // nb_]) for i in range(nb_)]
print(f'  density after the first quarter {np.mean(d):.2f} +- {np.std(blocks) / np.sqrt(nb_ - 1):.2f} kg/m^3 (sd {np.std(d):.2f})' + (f"; device barostat: {bs['accepted']} of {bs['tried']} accepted, {bs['tight']} not taken, trial size now {', '.join(f'{v:.3f}' for v in bs['volume_scale'])} nm^3 (an isotropic barostat's the first)" if bs else ''))
print(f'{a.system} {a.arm} ({a.integrator}\'s integrator) NPT {a.kind}: {a.steps} steps {dt:.1f} s -> {a.steps*a.dt*1e-6/dt*86400:.1f} ns/day; volume {vols[0]:.2f} -> {vols[-1]:.2f} nm^3, '
      f'second half mean density {np.mean([rho(v) for v in vols[h:]]):.1f} kg/m^3, potential {np.mean(pes[h:]):.0f} kJ/mol', flush=True)
