"""The benchmark systems, built the same way for every harness.

  dhfr, apoa1           OpenMM's benchmark PDBs with amber14 + TIP3P (DHFR's is in tests/data, from OpenMM's
                        examples/benchmarks, MIT; ApoA1's is read from an OpenMM install's share/openmm/examples/benchmarks)
  jac, cellulose, stmv  the Amber20 benchmark suite's PME systems (https://ambermd.org/Amber20_Benchmark_Suite.tar.gz,
                        PME/Topologies/<name>.prmtop and PME/Coordinates/<name>.inpcrd under --amber-suite), built as
                        OpenMM's benchmark.py builds them
  dhfr-dodec, dhfr-octa DHFR solvated by OpenMM's Modeller in a rhombic dodecahedron and a truncated octahedron
                        (1 nm padding, 0.15 M NaCl), giving triclinic boxes. Each is built and relaxed once and cached
                        in ~/.cache/omm-systems/<name>.pdb so every run uses the same coordinates.
Every system uses PME and HBonds (or the constraints passed). hmass (amu) repartitions hydrogen mass as benchmark.py does.
"""
import os, sys
import openmm as mm, openmm.app as app, openmm.unit as u

AMBER = {'jac': 'JAC', 'cellulose': 'Cellulose', 'stmv': 'STMV'}

def bench(fname):
    """Path to one of OpenMM's benchmark PDBs: tests/data first, then the OpenMM install."""
    for d in (os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'), os.path.join(sys.prefix, 'share/openmm/examples/benchmarks')):
        if os.path.exists(os.path.join(d, fname)): return os.path.join(d, fname)
    raise SystemExit(f'{fname}: not in tests/data or {sys.prefix}/share/openmm/examples/benchmarks (OpenMM source: examples/benchmarks)')
NAMES = ('dhfr', 'apoa1', 'dhfr-dodec', 'dhfr-octa') + tuple(AMBER)
SHAPES = {'dhfr-dodec': 'dodecahedron', 'dhfr-octa': 'octahedron'}

def make(name, cutoff, tol, hmass=None, amber_suite=None, constraints=app.HBonds):
    """Return (system, positions, box vectors). The dispersion correction is left as built; callers set it."""
    hm = None if hmass is None else hmass * u.amu
    if name in AMBER:
        if amber_suite is None: raise SystemExit(f'{name}: pass --amber-suite (the extracted Amber20_Benchmark_Suite directory)')
        prmtop = app.AmberPrmtopFile(os.path.join(amber_suite, f'PME/Topologies/{AMBER[name]}.prmtop'))
        inpcrd = app.AmberInpcrdFile(os.path.join(amber_suite, f'PME/Coordinates/{AMBER[name]}.inpcrd'))
        s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer, constraints=constraints,
                                ewaldErrorTolerance=tol, hydrogenMass=hm)
        box = inpcrd.boxVectors
        s.setDefaultPeriodicBoxVectors(*box)
        return s, inpcrd.positions, box
    if name in SHAPES:
        ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')
        cache = os.path.expanduser(f'~/.cache/omm-systems/{name}.pdb')
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        if not os.path.exists(cache):
            pdb = app.PDBFile(bench('5dfr_minimized.pdb'))
            m = app.Modeller(pdb.topology, pdb.positions)
            m.addSolvent(ff, boxShape=SHAPES[name], padding=1.0 * u.nanometer, ionicStrength=0.15 * u.molar)
            # Minimise and run 10 ps at 300 K so the cached system is equilibrated like the other benchmarks,
            # without the close contacts of freshly placed water.
            s = ff.createSystem(m.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
            integ = mm.LangevinMiddleIntegrator(300, 1, 0.002); integ.setRandomNumberSeed(1)
            c = mm.Context(s, integ, mm.Platform.getPlatformByName('CUDA'), {'Precision': 'mixed'}); c.setPositions(m.positions)
            mm.LocalEnergyMinimizer.minimize(c, 10, 1000); c.setVelocitiesToTemperature(300 * u.kelvin, 1); integ.step(5000)
            st = c.getState(getPositions=True, enforcePeriodicBox=True)
            with open(cache, 'w') as f: app.PDBFile.writeFile(m.topology, st.getPositions(), f, keepIds=True)
        pdb = app.PDBFile(cache)
        s = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer,
                            constraints=constraints, ewaldErrorTolerance=tol, hydrogenMass=hm)
        return s, pdb.positions, s.getDefaultPeriodicBoxVectors()
    if name not in ('dhfr', 'apoa1'): raise SystemExit(f'unknown system {name}: one of {", ".join(NAMES)}')
    pdb = app.PDBFile(bench({'dhfr': '5dfr_solv-cube_equil.pdb', 'apoa1': 'apoa1.pdb'}[name]))
    ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')
    s = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer,
                        constraints=constraints, ewaldErrorTolerance=tol, hydrogenMass=hm)
    return s, pdb.positions, s.getDefaultPeriodicBoxVectors()
