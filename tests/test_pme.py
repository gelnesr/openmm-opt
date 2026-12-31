"""openmm_opt.set_electrostatics('pme') computes OpenMM's own PME (same alpha, mesh and order-5 B-splines), so forces and
energy agree with stock OpenMM at the same settings to rounding.
  python tests/test_pme.py [--amber-suite=DIR (adds jac,cellulose,stmv)] [--systems=a,b,... (exactly these)]
                           [--steps=2000]
Per system, at 1.0 nm cutoff, HBonds and hydrogen mass 1.5 amu, against stock PME in double precision, for
tolerance 5e-4, tolerance 1e-5, and alpha 3.2 /nm given by hand (with OpenMM's mesh for it):
  forces   NonbondedForce only (force group 1), relative RMS: mixed < max(2e-5, 1.5x stock mixed's own error on the
           same frame), double < 4e-7
  energy   |E - E_stock| / |E_stock|: mixed < 2e-6, double < 2e-7
NPT: --steps of openmm_opt.LangevinMiddleIntegrator at 4 fs with a MonteCarloBarostat every 25 steps must stay finite
with T within 300 +- 15 K; then the forces at the final box (mesh kept, box changed) are checked with the mixed bars.
Coulomb only (epsilons zeroed), first system, double: openmm-opt's forces and energy must be no further from OpenMM's
Reference platform than stock CUDA's are.
set_electrostatics('prolate'), first system: force relative RMS against stock must lie between 1e-5 and 1e-3.
Exit status: the number of failures."""
import argparse, os, sys
import numpy as np
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import openmm_opt, systems

ap = argparse.ArgumentParser()
ap.add_argument('--systems', default=None, help='exactly these (default: dhfr,apoa1,dhfr-dodec,dhfr-octa, and jac,cellulose,stmv with --amber-suite)')
ap.add_argument('--amber-suite', default=None)
ap.add_argument('--steps', type=int, default=2000)
a = ap.parse_args()
names = a.systems.split(',') if a.systems else ['dhfr', 'apoa1', 'dhfr-dodec', 'dhfr-octa'] + (['jac', 'cellulose', 'stmv'] if a.amber_suite else [])
openmm_opt.load()
CUDA = mm.Platform.getPlatformByName('CUDA')
# (force rel RMS, energy rel) bars against stock double. The double bars allow about three times stock CUDA's own
# distance from the Reference platform; the Coulomb check against Reference below is the strict one.
BARS = {'mixed': (2e-5, 2e-6), 'double': (4e-7, 2e-7)}
# Float rounding grows with system size, so the mixed force bar is also at least this multiple of stock mixed's own
# error on the same frame.
STOCK_X = 1.5
KJ = u.kilojoule_per_mole
fails = []

def report(name, ok, msg):
    print(f'{name:<38} {"ok  " if ok else "FAIL"} {msg}', flush=True)
    if not ok: fails.append(name)

def nbOf(s): return next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce))

def evaluate(system, pos, box, precision, mode, integ=None):
    """NonbondedForce forces (kJ/mol/nm), energy and the fresh Context. mode: 'stock' (OpenMM CUDA), 'ref' (OpenMM
    Reference), or 'pme' / 'prolate' (openmm-opt)."""
    openmm_opt.set_drop_in(mode in ('pme', 'prolate'))
    if mode in ('pme', 'prolate'): openmm_opt.set_electrostatics(mode)
    s = mm.XmlSerializer.clone(system); nbOf(s).setForceGroup(1)
    plat, props = ((mm.Platform.getPlatformByName('Reference'), {}) if mode == 'ref'
                   else (CUDA, {'Precision': precision, 'DeterministicForces': 'true'}))
    c = mm.Context(s, integ or mm.VerletIntegrator(0.001), plat, props)
    c.setPeriodicBoxVectors(*box); c.setPositions(pos)
    st = c.getState(getForces=True, getEnergy=True, groups={1})   # the NonbondedForce alone
    f = st.getForces(asNumpy=True).value_in_unit(KJ / u.nanometer); e = st.getPotentialEnergy().value_in_unit(KJ)
    return f, e, c

def compare(f, e, fr, er):
    rel = float(np.sqrt(np.mean((f - fr) ** 2)) / np.sqrt(np.mean(fr ** 2)))
    de = abs(e - er) / abs(er)
    if not (np.isfinite(rel) and np.isfinite(de)): return float('inf'), float('inf')
    return rel, de

for name in names:
    for tol, given in ((5e-4, None), (1e-5, None), (5e-4, 3.2)):
        system, pos, box = systems.make(name, 1.0, tol, hmass=1.5, amber_suite=a.amber_suite)
        if given:   # alpha by hand, mesh by OpenMM's rule (NonbondedForceImpl::calcPMEParameters)
            L = [box[k][k].value_in_unit(u.nanometer) for k in range(3)]
            nbOf(system).setPMEParameters(given, *[max(6, int(np.ceil(2 * given * L[k] / (3 * tol ** 0.2)))) for k in range(3)])
        label = f'{name} tol {tol:g}' + (f' alpha {given}' if given else '')
        # The reference is stock in double. Stock mixed computes the reciprocal energy in float, so it is shown only for scale.
        fr, er, c = evaluate(system, pos, box, 'double', 'stock'); del c
        for prec in ('mixed', 'double'):
            try:
                f, e, c = evaluate(system, pos, box, prec, 'pme'); del c
            except Exception as ex:
                report(f'{label} {prec}', False, f'no Context: {ex}'); continue
            rel, de = compare(f, e, fr, er); bf, be = BARS[prec]
            scale = ''
            if prec == 'mixed':
                fs, es, c = evaluate(system, pos, box, 'mixed', 'stock'); del c
                rs, ds = compare(fs, es, fr, er); scale = f'  [stock mixed: {rs:.2e}, {ds:.1e}]'
                bf = max(bf, STOCK_X * rs)
            report(f'{label} {prec}', rel < bf and de < be,
                   f'forces rel RMS {rel:.2e} (< {bf:g}), energy {e:.3f} vs {er:.3f} rel {de:.1e} (< {be:g}){scale}')

    # dynamics with a barostat, then forces at the new box
    system, pos, box = systems.make(name, 1.0, 5e-4, hmass=1.5, amber_suite=a.amber_suite)
    system.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    integ = openmm_opt.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds)
    try:
        _, _, c = evaluate(system, pos, box, 'mixed', 'pme', integ)
        mm.LocalEnergyMinimizer.minimize(c, 10, 200)
        c.setVelocitiesToTemperature(300 * u.kelvin, 1); integ.step(a.steps)
        st = c.getState(getEnergy=True, getPositions=True)
        dof = 3 * system.getNumParticles() - system.getNumConstraints() - 3
        T = 2 * st.getKineticEnergy().value_in_unit(KJ) / (dof * 0.00831446261815324)
        p = st.getPositions(asNumpy=True); b = st.getPeriodicBoxVectors()
        finite = bool(np.isfinite(p._value).all())
        report(f'{name} {a.steps} steps NPT', finite and abs(T - 300) <= 15,
               f'T {T:.1f} K, box {b[0][0].value_in_unit(u.nanometer):.4f} nm (from {box[0][0].value_in_unit(u.nanometer):.4f})')
        del c
        if finite:
            fr, er, c = evaluate(system, p, b, 'double', 'stock'); del c
            f, e, c = evaluate(system, p, b, 'mixed', 'pme'); del c
            fs, es, c = evaluate(system, p, b, 'mixed', 'stock'); del c
            rel, de = compare(f, e, fr, er); rs, ds = compare(fs, es, fr, er); bf, be = BARS['mixed']
            bf = max(bf, STOCK_X * rs)
            report(f'{name} after NPT, new box', rel < bf and de < be,
                   f'forces rel RMS {rel:.2e} (< {bf:.2g}), energy rel {de:.1e} (< {be:g})  [stock mixed: {rs:.2e}, {ds:.1e}]')
    except Exception as ex:
        report(f'{name} {a.steps} steps NPT', False, str(ex))

# Coulomb alone in double against OpenMM's Reference platform: openmm-opt must be no further from it than stock CUDA.
system, pos, box = systems.make(names[0], 1.0, 5e-4, hmass=1.5, amber_suite=a.amber_suite)
nb = nbOf(system)
for i in range(nb.getNumParticles()):
    q, sg, ep = nb.getParticleParameters(i); nb.setParticleParameters(i, q, sg, 0)
for k in range(nb.getNumExceptions()):
    i, j, qq, sg, ep = nb.getExceptionParameters(k); nb.setExceptionParameters(k, i, j, qq, sg, 0)
nb.setUseDispersionCorrection(False)
# Fix all three at stock CUDA's alpha and mesh, since Reference's FFT accepts sizes CUDA's does not and would pick a different mesh.
_, _, c = evaluate(system, pos, box, 'double', 'stock'); nb.setPMEParameters(*nbOf(c.getSystem()).getPMEParametersInContext(c)); del c
fx, ex, c = evaluate(system, pos, box, 'double', 'ref'); del c
fs, es, c = evaluate(system, pos, box, 'double', 'stock'); del c
fo, eo, c = evaluate(system, pos, box, 'double', 'pme'); del c
rs, ds = compare(fs, es, fx, ex); ro, do = compare(fo, eo, fx, ex)
report(f'{names[0]} coulomb vs Reference', ro <= rs and do <= ds,
       f'forces rel RMS opt {ro:.2e} / stock {rs:.2e}, energy rel opt {do:.1e} / stock {ds:.1e} (opt no further)')

# Switching back to the prolate split must give results that differ from PME.
system, pos, box = systems.make(names[0], 1.0, 5e-4, hmass=1.5, amber_suite=a.amber_suite)
fr, er, c = evaluate(system, pos, box, 'mixed', 'stock'); del c
f, e, c = evaluate(system, pos, box, 'mixed', 'prolate'); del c
rel, de = compare(f, e, fr, er)
report(f'{names[0]} prolate', 1e-5 < rel < 1e-3, f'forces rel RMS {rel:.2e} (the prolate split: past 1e-5, under 1e-3)')
openmm_opt.set_drop_in(True); openmm_opt.set_electrostatics('prolate')

print('FAIL: ' + ', '.join(fails) if fails else 'PASS')
sys.exit(len(fails))
