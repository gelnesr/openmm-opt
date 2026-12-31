"""Compares openmm-opt's NonbondedForce with stock OpenMM PME (at --ref-tolerance, double precision): energy and force
relative RMS at the starting positions and after a 1.002 box scaling, then a short NVT run's speed.
Reports the numbers only; there is no pass/fail threshold.
  python tests/test_plugin.py --system=dhfr|apoa1|jac|cellulose|stmv [--amber-suite=<dir>] [--steps=2000]"""
import argparse, os, sys, time
import numpy as np
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import openmm_opt as omm_openmm, systems
omm_openmm.load(); omm_openmm.set_drop_in(False)   # keep OpenMM's own NonbondedForce stock as the reference
ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--amber-suite', default=None); ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--ref-tolerance', type=float, default=1e-6); ap.add_argument('--dt', type=float, default=2.0); ap.add_argument('--hmass', type=float, default=None)
a = ap.parse_args()
CUDA = mm.Platform.getPlatformByName('CUDA')

def forces(s, pos, prec):
    c = mm.Context(s, mm.VerletIntegrator(0.001), CUDA, {'Precision': prec}); c.setPositions(pos)
    st = c.getState(getForces=True, getEnergy=True)
    return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), c

ref, pos, _ = systems.make(a.system, 0.9, a.ref_tolerance, a.hmass, a.amber_suite)
Fr, Er, c0 = forces(ref, pos, 'double'); del c0
s, pos, _ = systems.make(a.system, 0.9, 5e-4, a.hmass, a.amber_suite)
i, nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
nb.setUseDispersionCorrection(False)   # compare without the dispersion correction
s.addForce(omm_openmm.NonbondedForce(nb)); s.removeForce(i)
for f in ref.getForces():
    if isinstance(f, mm.NonbondedForce): f.setUseDispersionCorrection(False)
Fr, Er, c0 = forces(ref, pos, 'double'); del c0
F, E, c = forces(s, pos, 'mixed'); del c
rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr)
print(f'{a.system}: {s.getNumParticles()} atoms; omm plugin vs OpenMM PME {a.ref_tolerance:g} (double): energy {E:.2f} vs {Er:.2f} (diff {E-Er:+.2f}), force rel RMS {rel:.2e}', flush=True)
integ = mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, a.dt*1e-3*u.picoseconds)
c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(pos); c.setVelocitiesToTemperature(300*u.kelvin)
# Mimic a barostat move: after 50 steps scale the box and atom positions by 1.002, then compare forces with a fresh
# double-precision reference at the same state.
integ.step(50)
st0 = c.getState(getPositions=True); P0 = st0.getPositions(asNumpy=True).value_in_unit(u.nanometer); B0 = st0.getPeriodicBoxVectors()
ours = []
for sc in (1.002, 1.0):
    B = [v * sc for v in B0]; c.setPeriodicBoxVectors(*B); c.setPositions(P0 * sc)
    sF = c.getState(getForces=True, getEnergy=True)
    ours.append((sc, B, sF.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer), sF.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)))
del c, integ   # one Context at a time: an exclusive-process GPU refuses a second CUDA context in the process
for sc, B, F2, E2 in ours:
    cr = mm.Context(ref, mm.VerletIntegrator(0.001), CUDA, {'Precision': 'double'}); cr.setPeriodicBoxVectors(*B); cr.setPositions(P0 * sc)
    sr = cr.getState(getForces=True, getEnergy=True); del cr
    Fr2 = sr.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer); Er2 = sr.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    print(f'  box scaled by {sc}: energy {E2:.2f} vs {Er2:.2f} (diff {E2-Er2:+.2f}), force rel RMS {np.linalg.norm(F2-Fr2)/np.linalg.norm(Fr2):.2e}', flush=True)

integ = mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, a.dt*1e-3*u.picoseconds)
c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPeriodicBoxVectors(*B0); c.setPositions(P0); c.setVelocitiesToTemperature(300*u.kelvin)
integ.step(200); c.getState(getEnergy=True)
t = time.perf_counter(); integ.step(a.steps); st = c.getState(getEnergy=True); dt = time.perf_counter() - t
print(f'  {a.steps} steps {dt:.2f} s -> {a.steps*a.dt*1e-6/dt*86400:.1f} ns/day (NVT, {a.dt:g} fs); potential {st.getPotentialEnergy()}', flush=True)
