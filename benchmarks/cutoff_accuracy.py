"""(a what-if, tests only) openmm-opt's force error at shorter cutoffs, the tolerance kept: does the engine's mesh, sized from
the cutoff and tolerance, hold its accuracy as the cutoff shrinks? Per cutoff: forces against stock OpenMM's PME at
1e-6 in double with the same cutoff (Lennard-Jones the same in both, so the difference is the electrostatics'), for
openmm-opt (mixed) and stock at the same tolerance (mixed). One CUDA context at a time.
  python benchmarks/cutoff_accuracy.py [--system=dhfr] [--cutoffs=1.0,0.9,0.8,0.7] [--tol=5e-4]
"""
import argparse, os, sys
import numpy as np
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'tests'))   # (systems.py)
import openmm_opt as oo, systems
oo.load(); oo.set_drop_in(False)
ap = argparse.ArgumentParser(); ap.add_argument('--system', default='dhfr'); ap.add_argument('--cutoffs', default='1.0,0.9,0.8,0.7')
ap.add_argument('--tol', type=float, default=5e-4)
ap.add_argument('--mesh', default='', help='P:c:c1,... - openmm-opt meshes set by hand (window points, split shape, window shape), each beside the tolerance\'s own')
a = ap.parse_args()
CUDA = mm.Platform.getPlatformByName('CUDA')

def forces(s, pos, prec):
    c = mm.Context(s, mm.VerletIntegrator(0.001), CUDA, {'Precision': prec}); c.setPositions(pos)
    st = c.getState(getForces=True, getEnergy=True); del c
    return np.array(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
# (OpenMM's PME before 8.3 leaves a charged system's background, -k pi Q^2 / (2 V alpha^2), out of its energy at its own
# alpha: the reference at 1e-6 put at the tolerance's alpha, as openmm-opt and stock at it report - test_parity's asStock;
# from 8.3 the term is in the energy, at every alpha alike)
OMITS_BG = tuple(int(x) for x in mm.__version__.split('.')[:2]) < (8, 3)
def bg(nb, V):
    if not OMITS_BG: return 0.0
    Q = sum(nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(nb.getNumParticles()))
    al = np.sqrt(-np.log(2 * nb.getEwaldErrorTolerance())) / nb.getCutoffDistance().value_in_unit(u.nanometer)
    return -138.935456 * np.pi * Q * Q / (2 * V * al * al)
def clone(s): return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(s))
def nbOf(s): return next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
def rel(f, r): return float(np.sqrt(((f - r) ** 2).sum() / (r ** 2).sum()))

for rc in (float(x) for x in a.cutoffs.split(',')):
    s, pos, _ = systems.make(a.system, rc, a.tol, None, None)
    ref = clone(s); nbOf(ref)[1].setEwaldErrorTolerance(1e-6)
    def omm(kw):
        om = clone(s); i, nb = nbOf(om); om.addForce(oo.NonbondedForce(nb, **kw)); om.removeForce(i); return forces(om, pos, 'mixed')   # (forces, energy)
    b = [v.value_in_unit(u.nanometer) for v in s.getDefaultPeriodicBoxVectors()]; V = b[0][0] * b[1][1] * b[2][2]
    (fr, er), (fo, eo), (fs, es) = forces(ref, pos, 'double'), omm({}), forces(s, pos, 'mixed')
    er += bg(nbOf(ref)[1], V) - bg(nbOf(s)[1], V)
    print(f'cutoff {rc:.2f} nm, tolerance {a.tol:g}: openmm-opt {rel(fo, fr):.2e} {eo - er:+.2f} kJ/mol, stock {rel(fs, fr):.2e} {es - er:+.2f} (force rel RMS, energy against stock PME 1e-6 double)', flush=True)
    for m in filter(None, a.mesh.split(',')):
        P, c, c1 = m.split(':')
        fm, em = omm(dict(window_points=int(P), split=float(c), window_shape=float(c1)))
        print(f'    mesh P {P} c {c} c1 {c1}: openmm-opt {rel(fm, fr):.2e} {em - er:+.2f} kJ/mol', flush=True)
