"""openmm_opt.set_electrostatics('pme'): OpenMM's PME itself (its alpha, mesh and order-5 B-spline window, as OpenMM's
kernel chooses them) - the same sum as stock's, so forces and energy against stock OpenMM at the same settings agree to
rounding, not to the prolate split's ~6e-4.
  python tests/test_pme.py [--amber-suite=DIR (adds jac,cellulose,stmv)] [--systems=a,b,... (exactly these)]
                           [--steps=2000]
Per system, at 1.0 nm cutoff, HBonds, hydrogen mass 1.5 amu, and each precision (mixed, double):
  forces   the NonbondedForce's (force group 1), relative RMS against stock PME in double precision at the same
           settings: mixed under 2e-5 or 1.5x stock mixed's own distance on the same frame, whichever is larger (float
           rounding grows with the box: on STMV stock mixed is 2.6e-5), double under 4e-7 (stock CUDA's own double is up to 1.22e-7 from OpenMM's
           Reference platform: Cellulose). Stock's own mixed result's distance from the same reference printed beside
  energy   its |E - E_stock| / |E_stock|, the same reference: mixed under 2e-6, double under 2e-7 (stock's own double:
           up to 6.4e-8 from Reference, DHFR)
at tolerance 5e-4 (OpenMM's default) and 1e-5 (a finer mesh, larger alpha), and with the PME parameters given by hand
(setPMEParameters: alpha 3.2 /nm, OpenMM's mesh for it). Then, mixed, 5e-4, with a MonteCarloBarostat every 25 steps:
--steps of openmm_opt.LangevinMiddleIntegrator at 4 fs - finite, temperature 300 +- 15 K - and the forces again on its
last positions and box against stock's there (the mesh kept, the box changed: the influence function at a new box).
On the first system, its Coulomb alone (epsilons zeroed) in double against OpenMM's Reference platform (CPU, the exact
sum at the same alpha and mesh): openmm-opt no further from it than stock CUDA, in forces and in energy.
Last, set_electrostatics('prolate') on the first system: forces against stock past 1e-5 (the prolate split, not PME - the switch
works both ways). Exit status: the number of failures."""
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
# (double: stock CUDA's own double PME is this far from OpenMM's Reference platform at the same alpha and mesh - DHFR's
# Coulomb 2.6e-8 forces, 6.4e-8 energy; Cellulose's 1.22e-7, 5.5e-8 - where openmm-opt's is 1.2e-8 / 1.1e-8 and 1.3e-8 /
# 1.2e-9. Against stock the bar is stock's own largest distance from the exact sum, three times over; the check against
# Reference itself, below, is the strict one)
BARS = {'mixed': (2e-5, 2e-6), 'double': (4e-7, 2e-7)}
# (mixed forces: float rounding grows with the box and the atom count - stock CUDA's own mixed result is 2.6e-5 from its
# double on STMV (1.07M atoms, 22 nm), past the 2e-5 set on DHFR to Cellulose. So the force bar is also 1.5x stock
# mixed's own distance on the same frame, whichever is larger: openmm-opt measured 1.09-1.32x stock's on DHFR to
# Cellulose, 0.92-0.94x on STMV, so a regression past stock's own float error still fails)
STOCK_X = 1.5
KJ = u.kilojoule_per_mole
fails = []

def report(name, ok, msg):
    print(f'{name:<38} {"ok  " if ok else "FAIL"} {msg}', flush=True)
    if not ok: fails.append(name)

def nbOf(s): return next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce))

def evaluate(system, pos, box, precision, mode, integ=None):
    """the NonbondedForce's forces (kJ/mol/nm) and energy in a fresh Context: mode 'stock' (OpenMM's CUDA kernel), 'ref'
    (OpenMM's Reference platform), 'pme' or 'prolate' (openmm-opt's)"""
    openmm_opt.set_drop_in(mode in ('pme', 'prolate'))
    if mode in ('pme', 'prolate'): openmm_opt.set_electrostatics(mode)
    s = mm.XmlSerializer.clone(system); nbOf(s).setForceGroup(1)
    plat, props = ((mm.Platform.getPlatformByName('Reference'), {}) if mode == 'ref'
                   else (CUDA, {'Precision': precision, 'DeterministicForces': 'true'}))
    c = mm.Context(s, integ or mm.VerletIntegrator(0.001), plat, props)
    c.setPeriodicBoxVectors(*box); c.setPositions(pos)
    st = c.getState(getForces=True, getEnergy=True, groups={1})   # (the NonbondedForce alone)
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
        if given:   # (alpha by hand, and a mesh for it by OpenMM's own rule - NonbondedForceImpl::calcPMEParameters)
            L = [box[k][k].value_in_unit(u.nanometer) for k in range(3)]
            nbOf(system).setPMEParameters(given, *[max(6, int(np.ceil(2 * given * L[k] / (3 * tol ** 0.2)))) for k in range(3)])
        label = f'{name} tol {tol:g}' + (f' alpha {given}' if given else '')
        # (the reference for both precisions: stock in double. Stock's mixed is no reference - OpenMM's mixed PME
        # spreads, transforms and sums its reciprocal energy in float (pme.cc: eterm*|grid|^2 in real), ~1e-6 off its
        # own double on a fine mesh (DHFR at 1e-5: 0.33 kJ/mol) - shown beside openmm-opt's, for scale)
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

# the Coulomb alone in double against OpenMM's Reference platform: openmm-opt no further from the exact sum than stock CUDA
system, pos, box = systems.make(names[0], 1.0, 5e-4, hmass=1.5, amber_suite=a.amber_suite)
nb = nbOf(system)
for i in range(nb.getNumParticles()):
    q, sg, ep = nb.getParticleParameters(i); nb.setParticleParameters(i, q, sg, 0)
for k in range(nb.getNumExceptions()):
    i, j, qq, sg, ep = nb.getExceptionParameters(k); nb.setExceptionParameters(k, i, j, qq, sg, 0)
nb.setUseDispersionCorrection(False)
# (all three at stock CUDA's alpha and mesh, given: Reference's FFT takes sizes CUDA's does not - Cellulose 208x100x99
# there, 210x100x100 on CUDA)
_, _, c = evaluate(system, pos, box, 'double', 'stock'); nb.setPMEParameters(*nbOf(c.getSystem()).getPMEParametersInContext(c)); del c
fx, ex, c = evaluate(system, pos, box, 'double', 'ref'); del c
fs, es, c = evaluate(system, pos, box, 'double', 'stock'); del c
fo, eo, c = evaluate(system, pos, box, 'double', 'pme'); del c
rs, ds = compare(fs, es, fx, ex); ro, do = compare(fo, eo, fx, ex)
report(f'{names[0]} coulomb vs Reference', ro <= rs and do <= ds,
       f'forces rel RMS opt {ro:.2e} / stock {rs:.2e}, energy rel opt {do:.1e} / stock {ds:.1e} (opt no further)')

# the switch back: the prolate split is not PME
system, pos, box = systems.make(names[0], 1.0, 5e-4, hmass=1.5, amber_suite=a.amber_suite)
fr, er, c = evaluate(system, pos, box, 'mixed', 'stock'); del c
f, e, c = evaluate(system, pos, box, 'mixed', 'prolate'); del c
rel, de = compare(f, e, fr, er)
report(f'{names[0]} prolate', 1e-5 < rel < 1e-3, f'forces rel RMS {rel:.2e} (the prolate split: past 1e-5, under 1e-3)')
openmm_opt.set_drop_in(True); openmm_opt.set_electrostatics('prolate')

print('FAIL: ' + ', '.join(fails) if fails else 'PASS')
sys.exit(len(fails))
