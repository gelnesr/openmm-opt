"""Correctness of OmmLangevinMiddleIntegrator inside OpenMM: what a user does between step() calls, and the forces OpenMM
asks of the system beside the integrator's own.

  python tests/test_integrator.py [--system=dhfr] [--only=name,...]

Each check prints ok or FAIL with its numbers; the exit status is the number of failures. Deterministic comparisons run
at zero friction (no noise) and measure how far two runs that should be the same dynamics drift apart in 100 steps,
against the same distance for two runs that are the same by construction (the control: atomics' summation order alone).
One CUDA context at a time throughout (a reference's energies are taken after the run's context is closed), so it runs
the same on a GPU in exclusive-process mode, which holds one, as on one in the default mode.
"""
import argparse, os, sys
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import openmm_opt as omm_openmm, systems
omm_openmm.load(); omm_openmm.set_drop_in(False)   # (openmm-opt: OpenMM's own NonbondedForce stays stock here, the reference)
ap = argparse.ArgumentParser(); ap.add_argument('--system', default='dhfr'); ap.add_argument('--only', default='')
a = ap.parse_args()
CUDA = mm.Platform.getPlatformByName('CUDA')
fails = []
import time; _t = [time.time()]
def report(name, ok, msg):
    # (the seconds since the last result: where a run's time goes)
    now = time.time(); print(f'{name:<22} {"ok  " if ok else "FAIL"} {msg} [{now - _t[0]:.0f} s]', flush=True); _t[0] = now
    if not ok: fails.append(name)
def want(name): return not a.only or name in a.only.split(',')

M_ = mm.MonteCarloMembraneBarostat
BAROSTATS = {'iso': lambda: mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25),
             'aniso': lambda: mm.MonteCarloAnisotropicBarostat(mm.Vec3(1, 2, 3) * u.bar, 300 * u.kelvin, True, True, True, 25),
             'aniso-xy': lambda: mm.MonteCarloAnisotropicBarostat(mm.Vec3(1, 1, 1) * u.bar, 300 * u.kelvin, True, True, False, 25),
             'membrane': lambda: M_(1 * u.bar, 0 * u.bar * u.nanometer, 300 * u.kelvin, M_.XYIsotropic, M_.ZFree, 25),
             'membrane-tension': lambda: M_(1 * u.bar, 200 * u.bar * u.nanometer, 300 * u.kelvin, M_.XYAnisotropic, M_.ConstantVolume, 25),
             'membrane-zfixed': lambda: M_(1 * u.bar, -100 * u.bar * u.nanometer, 300 * u.kelvin, M_.XYIsotropic, M_.ZFixed, 25),
             'flexible': lambda: mm.MonteCarloFlexibleBarostat(1 * u.bar, 300 * u.kelvin, 25)}
def build(barostat=False, cm=True, skin=None, overflow=None):
    s, pos, box = systems.make(a.system, 0.9, 5e-4, None, None)
    if not cm:
        for i in reversed(range(s.getNumForces())):
            if isinstance(s.getForce(i), mm.CMMotionRemover): s.removeForce(i)
    i, nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
    s.addForce(omm_openmm.NonbondedForce(nb, skin=skin, skin_h=skin, overflow=overflow)); s.removeForce(i)
    if barostat: s.addForce(BAROSTATS[barostat if isinstance(barostat, str) else 'iso']())
    return s, pos

def ctx(s, friction=1.0, seed=1, prec='mixed', tune=False, barostat='device', dt=0.002, native=True):
    # (tune off: the cases compare runs, and settings chosen by timing differ between them; 'tune' is the case with it on)
    integ = omm_openmm.LangevinMiddleIntegrator(300, friction, dt, seed=seed, tune_list=tune, barostat=barostat, native_loop=native)
    return mm.Context(s, integ, CUDA, {'Precision': prec}), integ

def wmax(v):   # (the largest of a check's errors; inf when there are none, or one is not finite - max() with default=0.0
               # passed a check that compared nothing, and max() of a NaN can come out as a smaller value)
    return float('inf') if len(v) == 0 or not all(np.isfinite(x) for x in v) else max(v)
def arr(q, unit=u.nanometer): return np.array(q.value_in_unit(unit))
def state(c): return c.getState(getPositions=True, getVelocities=True)

S, POS = build()
# an equilibrated starting state, shared
c0, i0 = ctx(S); c0.setPositions(POS); c0.setVelocitiesToTemperature(300 * u.kelvin, 1); i0.step(1000)
ST0 = state(c0); del c0, i0

def run_from(st, steps, box=None, pos=None, prime=0):
    """zero friction from st (or its positions replaced / box changed after `prime` steps there); positions after `steps`"""
    c, integ = ctx(S, friction=0)
    c.setPositions(st.getPositions()); c.setVelocities(st.getVelocities()); c.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
    if prime: integ.step(prime)   # (a graph captured and replayed before the change)
    if box is not None or pos is not None:
        if box is not None: c.setPeriodicBoxVectors(*box)
        c.setPositions(pos if pos is not None else st.getPositions()); c.setVelocities(st.getVelocities())
    integ.step(steps)
    return arr(c.getState(getPositions=True).getPositions(asNumpy=True))

def fresh_from(pos, vel, box, steps, setup=None):
    """setup: a state (box and positions) the context is first evaluated at - its engine, and so its mesh, made there -
    before the box and positions the run starts from: a fresh run on the mesh a running context keeps across a box change"""
    c, integ = ctx(S, friction=0)
    if setup is not None:
        c.setPeriodicBoxVectors(*setup.getPeriodicBoxVectors()); c.setPositions(setup.getPositions()); c.getState(getEnergy=True)
    c.setPeriodicBoxVectors(*box); c.setPositions(pos); c.setVelocities(vel); integ.step(steps)
    return arr(c.getState(getPositions=True).getPositions(asNumpy=True))

def rms(x, y): return float(np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1))))
def vs_two(out):   # (the loop against the nearer of OpenMM's two runs, and their spread: a run of the three can cross a kink in a force
    # (min(), abs(), a table's end) on another side by rounding and part from the others over the steps - OpenMM's as much as ours)
    # (the bar is fixed - 6e-5 nm, 3x the 200-step spread - not the control's: a run off on the other side would loosen it)
    return min(rms(out['loop'], out['arrays']), rms(out['loop'], out['arrays again'])), rms(out['arrays'], out['arrays again'])
import tempfile
def stderr_of(fn):   # (what the plugin writes to the process's stderr while fn runs: its own fd 2, not Python's sys.stderr)
    sys.stderr.flush(); saved = os.dup(2)
    with tempfile.TemporaryFile() as t:
        os.dup2(t.fileno(), 2)
        try: r = fn()
        finally: os.dup2(saved, 2); os.close(saved)
        t.seek(0); return r, t.read().decode(errors='replace')

if want('control'):
    # the same run twice: the floor every deterministic comparison is read against
    x1 = run_from(ST0, 100); x2 = run_from(ST0, 100)
    CTRL = max(rms(x1, x2), 1e-7)
    report('control', True, f'two identical 100-step runs differ by {CTRL:.2e} nm rms')
else: CTRL = 1e-5

if want('vacuum'):
    # a protein in vacuum (OpenMM's own DHFR benchmark structure, amber14, its CMMotionRemover kept): every pair (NoCutoff)
    # and a cutoff without images (CutoffNonPeriodic), 100 steps without friction - in 50-step graphs, a step at a time, and
    # OpenMM's own. The all-pairs kernels add into OpenMM's force buffer as they go: inside a graph they once raced its
    # clearing, and with the remover's kernels at each step's start the clear lost forces - the protein blew up
    pdbv = app.PDBFile(systems.bench('5dfr_minimized.pdb'))
    def vac(method, arm):
        sv = app.ForceField('amber14-all.xml').createSystem(pdbv.topology, constraints=app.HBonds, nonbondedMethod=method, **({'nonbondedCutoff': 1.5 * u.nanometer} if method != app.NoCutoff else {}))
        if arm != 'stock':
            k = next(i for i, f in enumerate(sv.getForces()) if isinstance(f, mm.NonbondedForce)); sv.addForce(omm_openmm.NonbondedForce(sv.getForce(k))); sv.removeForce(k)
        integ = mm.LangevinMiddleIntegrator(300, 0, 0.002) if arm == 'stock' else omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, graph_steps=arm, tune_list=False)
        c = mm.Context(sv, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(pdbv.positions)
        c.setVelocities(np.random.default_rng(5).normal(size=(sv.getNumParticles(), 3)) * 0.3)
        integ.step(1); integ.step(99)
        return arr(c.getState(getPositions=True).getPositions(asNumpy=True))
    for nm, method in (('vacuum', app.NoCutoff), ('vacuum cutoff', app.CutoffNonPeriodic)):
        xs, x1, x50 = vac(method, 'stock'), vac(method, 1), vac(method, 50)
        report(nm, rms(x50, x1) < 3 * max(CTRL, 1e-5) and rms(x50, xs) < 1e-3, f'a protein in vacuum with its CMMotionRemover, 100 steps in graphs against a step at a time: {rms(x50, x1):.2e} nm, against OpenMM\'s own {rms(x50, xs):.2e} (a step at a time {rms(x1, xs):.2e})')

def start_of(st):
    """a State's (positions, box as 6 numbers): a run's start, at_states' prime"""
    a_, b_, c_ = (np.array(v.value_in_unit(u.nanometer)) for v in st.getPeriodicBoxVectors())
    return arr(st.getPositions(asNumpy=True)), np.array([a_[0], b_[1], c_[2], b_[0], c_[0], c_[1]])
def b6vec(b6): return mm.Vec3(b6[0], 0, 0), mm.Vec3(b6[3], b6[1], 0), mm.Vec3(b6[4], b6[5], b6[2])
def scaled_(x, mols, f):
    y = x.copy()
    for m in mols: y[m] += x[m].mean(axis=0) * (np.asarray(f) - 1)
    return y
# (one context at a time: a GPU in exclusive-process mode holds one, so a run's context is closed before its reference's
# opens - the run's states recorded, the reference's energies and forces at them taken after)
def at_states(sys_, pts, forces=False, prec='mixed', prime=None):
    """sys_'s potential energies (forces=True: its forces) at each (positions, box as 6 numbers) in pts, in a context made
    and closed here. prime: a state evaluated first and left out - the run's own start, so the reference's engine is set
    up, its mesh sized, at the box the run's was (openmm-opt sizes the mesh at the first evaluation's box, 1.2 times as
    fine for a triclinic one: a reference first evaluated at a sheared trial box compared another mesh)"""
    c2, i2 = ctx(sys_, friction=0, prec=prec); out = []
    if prime is not None: c2.setPeriodicBoxVectors(*b6vec(prime[1])); c2.setPositions(prime[0]); c2.getState(getEnergy=True)
    for x, b6 in pts:
        c2.setPeriodicBoxVectors(*b6vec(b6)); c2.setPositions(x); st = c2.getState(getEnergy=True, getForces=forces)
        out.append(arr(st.getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer) if forces else st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    del c2, i2; return out
def trials(sys_run, sys_ref, rounds, prec='mixed'):
    """the device barostat's last move after each of `rounds` runs of steps (dt 1e-9: nothing else moves): its trial's
    energy change against sys_ref's at the two states. Returns the worst difference (moves not taken left out: their
    trial was past what the list covers), the largest reference change, native_loop, the last barostat_state, the molecules"""
    integ = omm_openmm.LangevinMiddleIntegrator(300, 0.0, 1e-9, seed=1, tune_list=False)
    c = mm.Context(sys_run, integ, CUDA, {'Precision': prec}); c.setPositions(ST0.getPositions()); mols = [np.array(m) for m in c.getMolecules()]; rec = []
    for rnd in range(rounds):
        integ.step(77 if rnd == 0 else 75)
        st = omm_openmm.barostat_state(c); x = arr(c.getState(getPositions=True).getPositions(asNumpy=True))
        old = np.array(st['last_box_old']); trial = np.array(st['last_box_trial']); V, Vn = old[:3].prod(), trial[:3].prod(); f = np.array(st['last_scale'])
        xo, xn = (scaled_(x, mols, 1 / f), x) if st['last_accepted'] else (x, scaled_(x, mols, f))
        if not st['last_tight']: rec.append((st['last_e_new'] - st['last_e_old'] + st['e_volume'] * (1 / Vn - 1 / V), xn, trial, xo, old))
    nl = omm_openmm.native_loop(c); del c, integ
    E = at_states(sys_ref, [p for r in rec for p in ((r[1], r[2]), (r[3], r[4]))], prec=prec, prime=start_of(ST0))
    worst = wmax([abs(r[0] - (E[2 * k] - E[2 * k + 1])) for k, r in enumerate(rec)])   # (none recorded - every move tight - checks nothing: inf)
    big = max([abs(E[2 * k] - E[2 * k + 1]) for k in range(len(rec))], default=0.0)
    return worst, big, nl, st, mols

if want('gb'):
    # implicit solvent (OpenMM's app: amber14 with a GB model, a CustomGBForce): with omm's force in the System the
    # CustomGBForce is omm's kernels' (OmmGB.cuh), without it OpenMM's own - the same protein both ways. The energy, the
    # forces, a parameter changed in the context, 100 steps without friction in omm's graphs against OpenMM's own; and a
    # shape omm's kernels do not take (exclusions on a pair term) left to OpenMM's, said so
    pdbg = app.PDBFile(systems.bench('5dfr_minimized.pdb'))
    def gbsys(model, method, omm):
        kw = {'nonbondedCutoff': 2.0 * u.nanometer} if method != app.NoCutoff else {}
        sg = app.ForceField(*(model if isinstance(model, tuple) else ('amber14-all.xml', model))).createSystem(pdbg.topology, constraints=app.HBonds, nonbondedMethod=method, **kw)
        if omm:
            k = next(i for i, f in enumerate(sg.getForces()) if isinstance(f, mm.NonbondedForce)); sg.addForce(omm_openmm.NonbondedForce(sg.getForce(k))); sg.removeForce(k)
        return sg
    def gbctx(sg, omm, steps=0):
        integ = omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, tune_list=False) if omm else mm.LangevinMiddleIntegrator(300, 0, 0.002)
        c = mm.Context(sg, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(pdbg.positions)
        c.setVelocities(np.random.default_rng(5).normal(size=(sg.getNumParticles(), 3)) * 0.3)
        return c, integ
    def ef(c):
        st = c.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), arr(st.getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer)
    # (amber99_obc.xml: OpenMM's GBSAOBCForce, which omm's kernels take as the CustomGBForce OpenMM documents for it)
    def gbrun(sg, omm, calls):   # (the energy, forces, positions after the calls' steps and native_loop: the context closed)
        c, integ = gbctx(sg, omm); e, f = ef(c)
        for k in calls: integ.step(k)
        x = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nl = omm_openmm.native_loop(c) if omm else None; del c, integ
        return e, f, x, nl
    for model, mname in (('implicit/gbn2.xml', 'gbn2'), ('implicit/obc2.xml', 'obc2'), (('amber99sb.xml', 'amber99_obc.xml'), 'gbsaobc')):
        for method, tag in ((app.NoCutoff, ''), (app.CutoffNonPeriodic, ' cutoff')):
            so = gbsys(model, method, True)
            (eo, fo, xo, nlo), said = stderr_of(lambda: gbrun(so, True, (1, 99))); es, fs, xs, _ = gbrun(gbsys(model, method, False), False, (100,))
            frel = float(np.sqrt(((fo - fs) ** 2).sum() / (fs ** 2).sum()))
            ours = 'in openmm-opt\'s own kernels' in said and (mname != 'gbsaobc' or any(isinstance(f, mm.GBSAOBCForce) for f in so.getForces()))
            d = rms(xo, xs)
            report(f'gb {mname}{tag}', ours and abs(eo - es) < 0.05 and frel < 2e-6 and d < 1e-3 and nlo is not None,
                   f'a CustomGBForce ({mname}) in omm\'s kernels against OpenMM\'s own: energy {eo - es:+.4f} kJ/mol of {es:.1f}, forces {frel:.2e} rel, 100 steps {d:.2e} nm' + ('' if ours else ' - not omm\'s kernels'))
    # a parameter changed in the context (each atom's charge scaled): updateParametersInContext, both ways
    so, ss = gbsys('implicit/obc2.xml', app.NoCutoff, True), gbsys('implicit/obc2.xml', app.NoCutoff, False)
    efs = []
    for sg, omm in ((so, True), (ss, False)):
        c, _i = gbctx(sg, omm); g = next(f for f in sg.getForces() if isinstance(f, mm.CustomGBForce))
        for i in range(g.getNumParticles()): p = list(g.getParticleParameters(i)); p[0] *= 0.8; g.setParticleParameters(i, p)
        g.updateParametersInContext(c); efs.append(ef(c)); del c, _i
    (eo, fo), (es, fs) = efs
    report('gb parameters', abs(eo - es) < 0.05 and float(np.sqrt(((fo - fs) ** 2).sum() / (fs ** 2).sum())) < 2e-6, f'charges scaled in the context: energy {eo - es:+.4f} kJ/mol of {es:.1f}')
    # a shape omm's kernels leave to OpenMM's: exclusions on a pair term
    so, ss = gbsys('implicit/obc2.xml', app.NoCutoff, True), gbsys('implicit/obc2.xml', app.NoCutoff, False)
    nbx = next(f for f in ss.getForces() if isinstance(f, mm.NonbondedForce))
    pairsx = [tuple(nbx.getExceptionParameters(k)[:2]) for k in range(nbx.getNumExceptions())]   # (OpenMM's rule: a CustomGBForce's exclusions are its NonbondedForce's exceptions)
    for sg in (so, ss):
        g = next(f for f in sg.getForces() if isinstance(f, mm.CustomGBForce))
        for p1, p2 in pairsx: g.addExclusion(p1, p2)
        ex, t = g.getEnergyTermParameters(2); g.setEnergyTermParameters(2, ex, mm.CustomGBForce.ParticlePair)
    (eo, fo, _, _), said = stderr_of(lambda: gbrun(so, True, ())); es, fs, _, _ = gbrun(ss, False, ())
    report('gb fallback', 'OpenMM\'s own kernel\'s (exclusions)' in said and abs(eo - es) < 0.05, f'exclusions on a pair term: OpenMM\'s own kernel, said so; energy {eo - es:+.4f} kJ/mol')

if want('native'):
    # omm-md's loop in the graphs (native_loop, the default: every case here with this System runs it) against the step
    # on OpenMM's arrays: the same scheme and the same noise, so the same run to the forces' rounding
    def go(native, friction, calls, mid=None):
        # (mid(c): run before the second call - a change made to the live Context between calls)
        c, integ = ctx(S, friction=friction, seed=5, native=native)
        c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); c.setPeriodicBoxVectors(*ST0.getPeriodicBoxVectors())
        for k, m in enumerate(calls):
            if mid is not None and k == 1: mid(c)
            integ.step(m)
        st = c.getState(getPositions=True, getVelocities=True, getEnergy=True)
        return arr(st.getPositions(asNumpy=True)), arr(st.getVelocities(asNumpy=True), u.nanometer / u.picosecond), omm_openmm.native_loop(c), st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
    xa, va, na, ka = go(True, 0, [100]); xb, vb, nb_, kb = go(False, 0, [100]); xc, _, _, _ = go(True, 0, [100])
    report('native', na[0] and not nb_[0] and rms(xa, xb) < 5 * max(rms(xa, xc), 5e-7) and abs(ka - kb) < 1e-3 * kb,
           f"omm-md's loop against the step on OpenMM's arrays, 100 steps without noise: {rms(xa, xb):.2e} nm (the loop twice {rms(xa, xc):.2e}), velocities {rms(va, vb):.2e} nm/ps; off: {nb_[1]}")
    xa, _, _, _ = go(True, 1, [30]); xb, _, _, _ = go(False, 1, [30]); xc, _, _, _ = go(True, 1, [30])
    report('native noise', rms(xa, xb) < 5 * max(rms(xa, xc), 5e-7), f'30 steps with the thermostat, one seed: {rms(xa, xb):.2e} nm (the loop twice {rms(xa, xc):.2e})')
    # calls of every length - graphs of the loop, the last steps of a call on OpenMM's arrays - against one call
    xa, _, _, _ = go(True, 0, [100]); xb, _, _, _ = go(True, 0, [50, 7, 3, 1, 1, 2, 36])
    report('native calls', rms(xa, xb) < 5 * max(rms(xa, xc if False else go(True, 0, [100])[0]), 5e-7), f'100 steps in calls of 50, 7, 3, 1, 1, 2, 36 against one call: {rms(xa, xb):.2e} nm')
    # a bonded force's parameters changed between calls (updateParametersInContext): the loop's terms follow. The Context
    # is made with the old parameters and the new ones go in after 50 steps (set on the force, then into the live
    # Context), so the runs differ from the run without the change only by what the change did from step 50
    for F in [mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce]:
        f = next(f for f in S.getForces() if isinstance(f, F))
        getp, setp, num = ((f.getBondParameters, f.setBondParameters, f.getNumBonds) if F is mm.HarmonicBondForce else
                           (f.getAngleParameters, f.setAngleParameters, f.getNumAngles) if F is mm.HarmonicAngleForce else
                           (f.getTorsionParameters, f.setTorsionParameters, f.getNumTorsions))
        old = [(k, getp(k)) for k in range(0, num(), 3)]
        def new(p):
            if F is mm.HarmonicBondForce: return (p[0], p[1], p[2] * 1.02, p[3] * 0.5)
            if F is mm.HarmonicAngleForce: return (p[0], p[1], p[2], p[3] * 1.02, p[4] * 0.5)
            return (p[0], p[1], p[2], p[3], p[4], p[5], p[6] * 3)
        def mid(c):
            for k, p in old: setp(k, *new(p))
            f.updateParametersInContext(c)
        def restore():
            for k, p in old: setp(k, *p)
        runs = []
        for native in (True, False, True):   # (the loop, the step on OpenMM's arrays, the loop again: its own spread)
            try: runs.append(go(native, 0, [50, 50], mid=mid)[0])
            finally: restore()
        (xa, xb, xa2), (x0, _, _, _) = runs, go(True, 0, [50, 50])
        report(f'native {F.__name__}', rms(xa, xb) < 5 * max(rms(xa, xa2), 5e-7) and rms(xa, x0) > 100 * rms(xa, xb),
               f'changed after 50 steps of 100: {rms(xa, xb):.2e} nm from the step on OpenMM\'s arrays (the loop twice {rms(xa, xa2):.2e}; {rms(xa, x0):.2e} from the run without the change)')

    # without a CMMotionRemover (no removal in the loop); a System the loop does not take, said; and a bond without
    # periodic boundary conditions across half the box - which the loop's bonded kernel would take by the nearest image:
    # the loop is left, said, and the run is the step on OpenMM's arrays'
    def other(sys_, native, steps=100):
        c, integ = ctx(sys_, friction=0, seed=5, native=native)
        c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); c.setPeriodicBoxVectors(*ST0.getPeriodicBoxVectors())
        integ.step(steps)
        return arr(c.getState(getPositions=True).getPositions(asNumpy=True)), omm_openmm.native_loop(c)
    Sn, _ = build(cm=False)
    xa, na = other(Sn, True); xb, _ = other(Sn, False); xc, _ = other(Sn, True)
    report('native no-cm', na[0] and rms(xa, xb) < 5 * max(rms(xa, xc), 5e-7), f'no CMMotionRemover, 100 steps: {rms(xa, xb):.2e} nm from the step on OpenMM\'s arrays (the loop twice {rms(xa, xc):.2e})')
    Sc, _ = build(); Sc.addForce(mm.CustomHbondForce('0*distance(d1,a1)'))
    _, nc_ = other(Sc, True, 60)
    report('native other-force', not nc_[0] and 'CustomHbondForce' in nc_[1], f'a CustomHbondForce in the System: {nc_[1]}')
    # a CMAPTorsionForce (two maps, 400 terms on the System's own torsions' atoms, energies of ~10 kJ/mol): the loop's
    # kernel against OpenMM's
    Sm, _ = build(); cmap = mm.CMAPTorsionForce(); rng = np.random.default_rng(3)
    for size in (24, 12):
        g = np.arange(size) * 2 * np.pi / size
        e = sum(rng.normal(0, 4) * np.cos(k * g[:, None] + l * g[None, :] + rng.uniform(0, 6.28)) for k in range(3) for l in range(3))
        cmap.addMap(size, e.T.flatten().tolist())
    tf = next(f for f in Sm.getForces() if isinstance(f, mm.PeriodicTorsionForce)); quads = [tf.getTorsionParameters(k)[:4] for k in range(0, tf.getNumTorsions(), max(1, tf.getNumTorsions() // 401))]
    for k in range(min(400, len(quads) - 1)): cmap.addTorsion(k % 2, *quads[k], *quads[k + 1])
    Sm.addForce(cmap)
    xa, nm = other(Sm, True); xb, _ = other(Sm, False); xc, _ = other(Sm, True); x0, _ = other(S, True)
    report('native cmap', nm[0] and rms(xa, xb) < 5 * max(rms(xa, xc), 5e-7) and rms(xa, x0) > 100 * rms(xa, xb),
           f'{cmap.getNumTorsions()} CMAP terms, 100 steps: {rms(xa, xb):.2e} nm from the step on OpenMM\'s arrays (the loop twice {rms(xa, xc):.2e}; {rms(xa, x0):.2e} from the run without them)')
    Sr, _ = build(); rbf = mm.RBTorsionForce()
    for k in range(min(400, len(quads))): rbf.addTorsion(*quads[k], *[float(v) for v in rng.normal(0, 4, 6)])
    Sr.addForce(rbf)
    xa, nr = other(Sr, True); xb, _ = other(Sr, False); xc, _ = other(Sr, True)
    report('native rb', nr[0] and rms(xa, xb) < 5 * max(rms(xa, xc), 5e-7) and rms(xa, x0) > 100 * rms(xa, xb),
           f'{rbf.getNumTorsions()} RB torsions, 100 steps: {rms(xa, xb):.2e} nm from the step on OpenMM\'s arrays (the loop twice {rms(xa, xc):.2e}; {rms(xa, x0):.2e} from the run without them)')
    p0 = arr(ST0.getPositions(asNumpy=True)); L = arr(ST0.getPeriodicBoxVectors(asNumpy=True)).diagonal()
    far = int(np.argmax(np.abs(p0[:, 0] - p0[0, 0]))); span = abs(p0[far, 0] - p0[0, 0]) / L[0]
    Sf, _ = build(); hb = next(f for f in Sf.getForces() if isinstance(f, mm.HarmonicBondForce)); hb.addBond(0, far, abs(p0[far, 0] - p0[0, 0]), 100.0)
    xa, nf = other(Sf, True); xb, _ = other(Sf, False); xc, _ = other(Sf, False)
    report('native wide-bond', span > 0.5 and not nf[0] and 'wide' in nf[1] and rms(xa, xb) < 5 * max(rms(xb, xc), 5e-7),
           f'a bond {span:.2f} of the box wide: {nf[1]}; 100 steps {rms(xa, xb):.2e} nm from the step on OpenMM\'s arrays (that twice {rms(xb, xc):.2e})')

if want('box'):
    # the box changed between step() calls (graphs already replayed): the run must be the one a fresh context gives
    b = [v * 1.01 for v in ST0.getPeriodicBoxVectors()]
    p = arr(ST0.getPositions(asNumpy=True)) * 1.01
    # (the mesh is fixed when the engine is made, as stock OpenMM's grid: a running context keeps it across the change,
    # while one made at the new box sizes its own - with the split cutoff DHFR's 30 points against 32, a different
    # discretisation ~2.5e-4 nm apart in 100 steps. The test is the box change's, so its reference is a fresh context on
    # the kept mesh; the distance to the freshly sized one is printed, not tested)
    x1 = run_from(ST0, 100, box=b, pos=p, prime=100)
    x2 = fresh_from(p, ST0.getVelocities(), b, 100, setup=ST0)
    x3 = fresh_from(p, ST0.getVelocities(), b, 100)
    d = rms(x1, x2); report('box', d < 20 * CTRL, f'box scaled 1% between step() calls: {d:.2e} nm from a fresh context on the same mesh '
                                                   f'(control {CTRL:.2e}; {rms(x1, x3):.2e} from one whose mesh is sized at the new box)')

if want('positions'):
    # positions set far from the ones the list was built for (another 20 ps on), after graphs replayed
    c, integ = ctx(S); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(10000)
    far = c.getState(getPositions=True).getPositions(asNumpy=True); del c, integ
    x1 = run_from(ST0, 100, pos=far, prime=100)
    x2 = fresh_from(far, ST0.getVelocities(), ST0.getPeriodicBoxVectors(), 100)
    d = rms(x1, x2); report('positions', d < 20 * CTRL, f'positions set 20 ps away between step() calls: {d:.2e} nm from a fresh context (control {CTRL:.2e})')

if want('forces'):
    # forces OpenMM reports after omm's integrator has run against a fresh context's at the same positions (OpenMM's own
    # integrator: omm's force alone, none of what omm's integrator leaves out or forks)
    c, integ = ctx(S); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(500)
    st = c.getState(getPositions=True, getForces=True, getEnergy=True); del c, integ   # (omm: one context a process)
    c2 = mm.Context(S, mm.VerletIntegrator(0.001), CUDA, {'Precision': 'mixed'}); c2.setPositions(st.getPositions())
    st2 = c2.getState(getForces=True, getEnergy=True)
    f1, f2 = arr(st.getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer), arr(st2.getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer)
    r = float(np.sqrt(np.mean((f1 - f2) ** 2) / np.mean(f2 ** 2)))
    de = (st.getPotentialEnergy() - st2.getPotentialEnergy()).value_in_unit(u.kilojoule_per_mole); del c2
    report('forces', r < 1e-5 and abs(de) < 0.05, f'after 500 steps: forces {r:.2e} rel RMS, energy {de:+.4f} kJ/mol from a fresh context')

if want('verlet'):
    # omm_openmm.VerletIntegrator against OpenMM's VerletIntegrator (omm's force under both) from one state, 100 steps;
    # the control: OpenMM's VerletIntegrator twice
    def run(mk, steps):
        integ = mk(); c = mm.Context(S, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities())
        integ.step(steps); x = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); ke = c.getState(getEnergy=True).getKineticEnergy().value_in_unit(u.kilojoule_per_mole); del c, integ; return x, ke
    xo, keo = run(lambda: omm_openmm.VerletIntegrator(0.002, tune_list=False), 100)
    x1, ke1 = run(lambda: mm.VerletIntegrator(0.002), 100); x2, _ = run(lambda: mm.VerletIntegrator(0.002), 100)
    d, ctl = rms(xo, x1), rms(x1, x2)
    # (the kinetic energy reported as OpenMM's Verlet reports it - the half-step velocities moved half a step on by the
    # forces - so the same number to the trajectories' rounding; the half-step one was ~1% off, past 1e-3)
    report('verlet', d < 20 * max(ctl, 1e-7) and abs(keo - ke1) < 1e-3 * abs(ke1), f"omm's VerletIntegrator against OpenMM's, 100 steps: {d:.2e} nm (OpenMM's twice {ctl:.2e}), kinetic {keo:.1f} against {ke1:.1f} ({(keo - ke1) / ke1:+.1e})")

if want('nosehoover'):
    # omm_openmm.NoseHooverIntegrator against OpenMM's NoseHooverIntegrator (omm's force under both) from one state: the
    # scheme is deterministic, so the positions after 100 steps are the same to the forces' rounding (the control:
    # OpenMM's twice); then 20 ps, the temperature held
    def run(mk, steps):
        integ = mk(); c = mm.Context(S, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities())
        integ.step(steps); x = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); ke = c.getState(getEnergy=True).getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
        NAT.append(omm_openmm.native_loop(c)[0] if not isinstance(integ, mm.NoseHooverIntegrator) else None); del c, integ; return x, ke
    NAT = []; ours = lambda: omm_openmm.NoseHooverIntegrator(300, 10, 0.002, tune_list=False)
    xo, _ = run(ours, 100); x1, _ = run(lambda: mm.NoseHooverIntegrator(300, 10, 0.002), 100); x2, _ = run(lambda: mm.NoseHooverIntegrator(300, 10, 0.002), 100)
    d, ctl = rms(xo, x1), rms(x1, x2)
    _, ke = run(ours, 10000); T = ke * 2 / (0.00831446 * (3 * S.getNumParticles() - S.getNumConstraints() - 3))
    report('nosehoover', NAT[0] is True and d < 20 * max(ctl, 1e-7) and 295 < T < 305, f"omm's NoseHooverIntegrator (omm-md's loop) against OpenMM's, 100 steps: {d:.2e} nm (OpenMM's twice {ctl:.2e}); after 20 ps {T:.1f} K")
    NAT = []; xa, _ = run(lambda: omm_openmm.NoseHooverIntegrator(300, 10, 0.002, tune_list=False, native_loop=False), 100); da = rms(xa, x1)
    report('nosehoover arrays', NAT[0] is False and da < 20 * max(ctl, 1e-7), f"the same on OpenMM's arrays (native_loop=False): {da:.2e} nm")

if want('blown'):
    # an unstable run stops with a message, as stock OpenMM's does (NaN), never on a CUDA error that ends the process:
    # a water thrown at 200 nm/ps (0.4 nm a step), under omm's integrator and under OpenMM's
    msgs = []
    for own in (True, False):
        integ = omm_openmm.LangevinMiddleIntegrator(300, 0.0, 0.002, tune_list=False) if own else mm.LangevinMiddleIntegrator(300, 0.0, 0.002)
        c = mm.Context(S, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(60)
        v = arr(c.getState(getVelocities=True).getVelocities(asNumpy=True), u.nanometer / u.picosecond); w = S.getNumParticles() - 300; v[w:w + 3] = [200., 60., 20.]; c.setVelocities(v)
        try: integ.step(400); c.getState(getEnergy=True); msgs.append('no error')
        except mm.OpenMMException as e: msgs.append('raised' if 'unstable' in str(e) else 'another error: ' + str(e)[:60])
        del c, integ
    report('blown', msgs == ['raised', 'raised'], f"a water at 200 nm/ps: omm's integrator {msgs[0]}, OpenMM's {msgs[1]}")

if want('tune'):
    # the list's settings chosen by timing: the same comparison part of the way through the candidates (each a new
    # list) and after the choice
    c, integ = ctx(S, tune=True); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); res = []
    for steps in (1500, 20000):
        integ.step(steps); res.append(c.getState(getPositions=True, getForces=True, getEnergy=True))
    T = c.getState(getEnergy=True).getKineticEnergy().value_in_unit(u.kilojoule_per_mole) * 2 / (0.00831446 * (3 * S.getNumParticles() - S.getNumConstraints() - 3))
    del c, integ; worst, wde = 0.0, 0.0
    for st in res:
        c2 = mm.Context(S, mm.VerletIntegrator(0.001), CUDA, {'Precision': 'mixed'}); c2.setPositions(st.getPositions())
        st2 = c2.getState(getForces=True, getEnergy=True)
        f1, f2 = arr(st.getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer), arr(st2.getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer)
        worst = max(worst, float(np.sqrt(np.mean((f1 - f2) ** 2) / np.mean(f2 ** 2))))
        wde = max(wde, abs((st.getPotentialEnergy() - st2.getPotentialEnergy()).value_in_unit(u.kilojoule_per_mole))); del c2
    report('tune', worst < 1e-5 and wde < 0.05 and 285 < T < 315, f'list by timing, after 1500 and 21500 steps: forces {worst:.2e} rel RMS, energy {wde:.4f} kJ/mol from a fresh context, {T:.1f} K')

if want('cmmotion'):
    # the System's CMMotionRemover (frequency 1): removed at each step's start, the centre of mass keeps only the one
    # step's noise, sqrt(3 kT (1 - exp(-2 gamma dt)) / M); without it it is thermal, sqrt(3 kT / M) - 30x more
    m = np.array([S.getParticleMass(i).value_in_unit(u.dalton) for i in range(S.getNumParticles())])
    kT = 0.00831446261815324 * 300; step_noise = np.sqrt(3 * kT * (1 - np.exp(-2 * 1.0 * 0.002)) / m.sum())
    vc = []
    for cm in (True, False):
        s2 = S if cm else build(cm=False)[0]
        c, integ = ctx(s2); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(5000)
        v = arr(c.getState(getVelocities=True).getVelocities(asNumpy=True), u.nanometer / u.picosecond); del c, integ
        vc.append(np.linalg.norm((m[:, None] * v).sum(0) / m.sum()))
    report('cmmotion', vc[0] < 3 * step_noise and vc[1] > 3 * step_noise,
           f'centre-of-mass speed after 5000 steps {vc[0]:.2e} nm/ps (one step\'s noise {step_noise:.2e}; without the remover {vc[1]:.2e})')

if want('cmmotion'):
    # a CMMotionRemover every 10 steps in omm-md's loop: the centre of mass's velocity 6 steps after a removal is those
    # steps' noise - the same noise in the loop and on OpenMM's arrays, so the two agree far inside it
    s10, _ = build()
    for f_ in s10.getForces():
        if isinstance(f_, mm.CMMotionRemover): f_.setFrequency(10)
    vc = []; nat = []
    for native in (True, False):
        c, integ = ctx(s10, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(96)
        v = arr(c.getState(getVelocities=True).getVelocities(asNumpy=True), u.nanometer / u.picosecond); nat.append(omm_openmm.native_loop(c)[0]); del c, integ
        vc.append((m[:, None] * v).sum(0) / m.sum())
    d = np.linalg.norm(vc[0] - vc[1])
    report('cmmotion every 10', nat[0] and not nat[1] and d < 0.1 * step_noise and np.linalg.norm(vc[0]) > step_noise,
           f"a remover every 10 steps, 96 steps: the centre of mass's velocity in omm-md's loop {np.linalg.norm(vc[0]):.2e} nm/ps, {d:.2e} from the step on OpenMM's arrays (one step's noise {step_noise:.2e})")

for kind, mode in [(k, m) for k in ('iso', 'aniso', 'membrane', 'flexible') for m in ('device', 'openmm')] if want('barostat') else ():
    sb, _ = build(barostat=kind)
    c, integ = ctx(sb, barostat=mode); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities())
    # (the flexible barostat begins with changes of 0.06 nm an element - none accepted until it has cut them: a longer run)
    nst = 10000 if kind == 'flexible' else 2500; nm_ = nst // 25
    v0 = c.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3); integ.step(nst)
    v1 = c.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3)
    bs = omm_openmm.barostat_state(c)
    report(f'barostat {kind} {mode}', abs(v1 - v0) > 1e-3 and ((bs is not None and nm_ - 3 <= bs['tried'] + bs['tight'] <= nm_ and (bs['tight'] < 10 or kind == 'flexible') and 4 < bs['accepted'] < 0.9 * nm_) if mode == 'device' else bs is None),
           f'{type(BAROSTATS[kind]()).__name__} every 25 steps, its moves {"on the device" if mode == "device" else "by OpenMM"}: volume {v0:.3f} -> {v1:.3f} nm^3 over {nst} steps' +
           (f", {bs['accepted']} of {bs['tried']} accepted" if bs else ''))
    del c, integ   # (closed before the next opens: one context at a time)

for mode in ('device', 'openmm') if want('npt-forces') else ():
    # under the barostat (its moves on the device inside the graphs, or OpenMM's own): at points along an NPT run, the
    # running list's forces and energy against a list built at that box from the same positions (the same positions set
    # again: a rebuild - one omm context a process); the control is that against a second rebuild
    sb, _ = build(barostat=True)
    c, integ = ctx(sb, barostat=mode); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities())
    worst, wctl, edif = 0.0, 0.0, 0.0
    rel = lambda x, y: np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())
    fe = lambda st: (arr(st.getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    v0 = c.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3)
    for blk in range(12):
        integ.step(250)
        st = c.getState(getPositions=True, getVelocities=True, getForces=True, getEnergy=True); f, e = fe(st)
        fr = []
        for _ in range(2):
            c.setPositions(st.getPositions()); fr.append(fe(c.getState(getForces=True, getEnergy=True)))
        c.setVelocities(st.getVelocities())
        worst = max(worst, rel(f, fr[0][0])); wctl = max(wctl, rel(fr[1][0], fr[0][0])); edif = max(edif, abs(e - fr[0][1]))
    v1 = c.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3)
    report(f'npt-forces {mode}', worst < 3 * max(wctl, 1e-6) + 1e-6 and edif < 0.5 and abs(v1 - v0) > 1e-3,
           f'12 points over 3000 NPT steps (volume {v0:.2f} -> {v1:.2f} nm^3): forces against a rebuilt list rel RMS <= {worst:.1e} '
           f'(rebuilt against rebuilt {wctl:.1e}), energy within {edif:.3f} kJ/mol')
    del c, integ

if want('npt-tuning'):
    # the list's settings changed by its timing in the middle of an NPT run whose moves are on the device: the forces
    # every 20 steps against a fresh context's at the same box and positions. A change of skins uploaded the host's copy
    # of the pair constants - the box in it as the host last read it, older than the moves' - and the pairs ran on that
    # box until the next accepted move (JAC from rest went to NaN in 2 runs of 100: Nonbonded::mirrorDeviceBox). The
    # control is the same run with the timing off: what a fresh context's own list and order give.
    sb, _ = build(barostat=True)
    fu = u.kilojoule_per_mole / u.nanometer
    rel = lambda x, y: np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())
    def records(tune):
        c, integ = ctx(sb, tune=tune); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities())
        rec = []
        for blk in range(400):
            integ.step(20)
            st = c.getState(getPositions=True, getForces=True)
            rec.append((st.getPeriodicBoxVectors(), st.getPositions(asNumpy=True), arr(st.getForces(asNumpy=True), fu)))
        tuned = omm_openmm.list_tuned(c) if tune else None
        del c, integ
        return rec, tuned
    runs = {t: records(t) for t in (True, False)}
    c, integ = ctx(S)   # (no barostat, no timing: each record's box and positions set, its list built there)
    def errs(rec):
        out = []
        for box, pos, f in rec:
            c.setPeriodicBoxVectors(*box); c.setPositions(pos)
            out.append(rel(f, arr(c.getState(getForces=True).getForces(asNumpy=True), fu)))
        return out
    et, ec = errs(runs[True][0]), errs(runs[False][0])
    del c, integ
    vol = lambda b: b[0][0].value_in_unit(u.nanometer) * b[1][1].value_in_unit(u.nanometer) * b[2][2].value_in_unit(u.nanometer)
    v0, v1 = vol(runs[True][0][0][0]), vol(runs[True][0][-1][0])
    bar = 3 * wmax(ec) + 1e-6; bad = sum(not e <= bar for e in et)
    report('npt-tuning', bad == 0 and abs(v1 - v0) > 1e-3,
           f'list timing over 8000 NPT steps (volume {v0:.2f} -> {v1:.2f} nm^3, timing done: {runs[True][1]}): forces every 20 '
           f'steps against a fresh context at that box, worst rel RMS {wmax(et):.1e} (timing off {wmax(ec):.1e}), {bad} of 400 past 3x')

if want('barostat-move'):
    # the device's move (OmmBarostat.cuh) against the same move made from the host.
    def scaled(x, mols, f):
        y = x.copy(); f = np.broadcast_to(np.asarray(f, dtype=float), (3,))
        for m in mols: y[m] += x[m].mean(axis=0) * (f - 1)
        return y
    def box6(b6, f): return np.array([b6[0] * f[0], b6[1] * f[1], b6[2] * f[2], b6[3] * f[0], b6[4] * f[0], b6[5] * f[1]])
    # its energies: a step so small nothing moves, and after each run of steps the last move's dE as the device had it
    # against a second context's energies at the old and the trial states (the molecules' centres scaled, the box with
    # them); and its choice against OpenMM's w = dE + P dV - tension dA - N kT ln(V'/V): no move of w <= 0 rejected,
    # none of w > 30 kT accepted
    BAR, KT = 6.02214076e23 * 1e-25, 0.00831446261815324 * 300
    for kind in ('iso', 'aniso', 'aniso-xy', 'membrane', 'membrane-tension', 'membrane-zfixed', 'flexible'):
        sb, _ = build(barostat=kind); B = BAROSTATS[kind]()
        c, integ = ctx(sb, friction=0, dt=1e-9); c.setPositions(ST0.getPositions()); mols = [np.array(m) for m in c.getMolecules()]
        sref = S
        if kind == 'flexible':   # (OpenMM takes a triclinic box only in a context made for one - as a System with this barostat is: the same System, its barostat never moving, for the reference)
            sref, _ = build(barostat=kind)
            for f_ in sref.getForces():
                if isinstance(f_, mm.MonteCarloFlexibleBarostat): f_.setFrequency(0)
        pend = []   # (each checked move's device dE and its two states: the reference's energies there once the run's context is closed)
        worst, boxok, wok, axes, rounds, checked = 0.0, True, True, set(), 10, 0
        for rnd in range(rounds):
            integ.step(77 if rnd == 0 else 75)
            st = omm_openmm.barostat_state(c); sta = c.getState(getPositions=True)
            x = arr(sta.getPositions(asNumpy=True)); bv = arr(sta.getPeriodicBoxVectors(asNumpy=True))
            boxok &= max(abs(bv[0][0] - st['box'][0]), abs(bv[1][1] - st['box'][1]), abs(bv[2][2] - st['box'][2])) == 0
            old = np.array(st['last_box_old']); V = old[0] * old[1] * old[2]; f = np.array(st['last_scale']); ax = st['last_axis']; axes.add(ax)
            xo, xn = (scaled(x, mols, 1 / f), x) if st['last_accepted'] else (x, scaled(x, mols, f))
            trial = np.array(st['last_box_trial']); Vn = trial[0] * trial[1] * trial[2]
            dev = st['last_e_new'] - st['last_e_old'] + st['e_volume'] * (1 / Vn - 1 / V)
            # (a move not taken has no energy to hold to: its trial was past what the list covers)
            if not st['last_tight']: pend.append((dev, xn, trial, xo, old)); checked += 1
            if kind == 'flexible':   # (the box's elements each moved, the centres by the diagonal's ratios; its own w)
                wok &= np.abs(f - trial[:3] / old[:3]).max() < 1e-12 and abs(st['last_dV'] - (Vn - V)) < 1e-9
                w = dev + BAR * (Vn - V) - (len(mols) - 2) * KT * np.log(Vn / V) - KT * np.log(trial[0] ** 2 * trial[1] / (old[0] ** 2 * old[1]))
                wok &= (st['last_tight'] or not (w <= -0.2 and not st['last_accepted'])) and not (w > 30 * KT and st['last_accepted'])
                continue
            wok &= np.abs(trial - box6(old, f)).max() < 1e-12
            # (the scales the barostat's own rule gives for this axis and volume change, and its w)
            r = (V + st['last_dV']) / V if not (kind == 'membrane-tension') else None
            if kind == 'iso': want_f = np.full(3, r ** (1 / 3))
            elif kind.startswith('aniso'): want_f = np.ones(3); want_f[ax] = r
            elif kind == 'membrane-tension': want_f = f   # (the volume kept: dV is reported as zero, the scales checked by their product)
            else: want_f = np.array([r ** 0.5, r ** 0.5, 1.0]) if ax < 2 else np.array([1.0, 1.0, r])
            wok &= np.abs(f - want_f).max() < 1e-12 and (kind != 'membrane-tension' or (abs(f.prod() - 1) < 1e-12 and st['last_dV'] == 0))
            wok &= {'aniso-xy': ax in (0, 1), 'membrane-zfixed': ax == 0, 'membrane': ax in (0, 2), 'iso': ax == 0}.get(kind, True)
            P = {'iso': 1, 'membrane': 1, 'membrane-tension': 1, 'membrane-zfixed': 1}.get(kind, (1, 2, 3)[ax] if kind == 'aniso' else 1) * BAR
            T = {'membrane-tension': 200, 'membrane-zfixed': -100}.get(kind, 0) * BAR
            dA = old[0] * old[1] * (f[0] * f[1] - 1); wok &= abs(dA - st['last_dA']) < 1e-9
            w = dev + P * st['last_dV'] - T * dA - len(mols) * KT * np.log((V + st['last_dV']) / V)
            wok &= (st['last_tight'] or not (w <= -0.2 and not st['last_accepted'])) and not (w > 30 * KT and st['last_accepted'])
        del c, integ
        E = at_states(sref, [q for r in pend for q in ((r[1], r[2]), (r[3], r[4]))], prime=start_of(ST0))
        worst = wmax([abs(r[0] - (E[2 * k] - E[2 * k + 1])) for k, r in enumerate(pend)])
        # (a one-axis move's first tries - 1% of the volume in one length - can be past the list's skins for the protein: not
        # taken, the largest cut; an isotropic move's never here)
        report(f'barostat-move {kind}', worst < 0.25 and checked >= rounds // 2 and boxok and wok and st['tried'] + st['tight'] == 3 * rounds and (st['tight'] == 0 or kind != 'iso') and st['tried'] >= (1 if kind == 'flexible' else 2) * rounds,
               f"{type(B).__name__}: the last move's dE of {checked} of {rounds} runs against a second context's energies at the two states: within {worst:.4f} kJ/mol; "
               f"the scales, dA and the choice as OpenMM's rule has them: {'yes' if wok else 'NO'} (axes moved {sorted(axes)}, {st['accepted']} of {st['tried']} accepted, {st['tight']} not taken)")
    # ...and with virtual sites (a TIP4P-Ew box: each M site moves with its water)
    import openmm.app as app
    ff = app.ForceField('tip4pew.xml'); mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, model='tip4pew', boxSize=mm.Vec3(4, 4, 4) * u.nanometer)
    def tip4p(barostat):
        sv = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
        i, nb = next((i, f) for i, f in enumerate(sv.getForces()) if isinstance(f, mm.NonbondedForce))
        sv.addForce(omm_openmm.NonbondedForce(nb)); sv.removeForce(i)
        if barostat: sv.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
        return sv
    cv, iv = ctx(tip4p(False)); cv.setPositions(mod.positions); mm.LocalEnergyMinimizer.minimize(cv, 10, 200); cv.setVelocitiesToTemperature(300 * u.kelvin, 1); iv.step(3000)
    eq = cv.getState(getPositions=True); del cv, iv
    c, integ = ctx(tip4p(True), friction=0, dt=1e-9); c.setPositions(eq.getPositions()); mols = [np.array(m) for m in c.getMolecules()]
    pend = []
    for rnd in range(8):
        integ.step(77 if rnd == 0 else 75)
        st = omm_openmm.barostat_state(c); x = arr(c.getState(getPositions=True).getPositions(asNumpy=True))
        if st is None: break
        old = np.array(st['last_box_old']); V = old[0] * old[1] * old[2]; f = np.array(st['last_scale'])
        xo, xn = (scaled(x, mols, 1 / f), x) if st['last_accepted'] else (x, scaled(x, mols, f))
        dev = st['last_e_new'] - st['last_e_old'] + st['e_volume'] * (1 / (V * f.prod()) - 1 / V)
        pend.append((dev, xn, box6(old, f), xo, old))
    del c, integ
    E = at_states(tip4p(False), [q for r in pend for q in ((r[1], r[2]), (r[3], r[4]))], prime=start_of(eq))
    worst = wmax([abs(r[0] - (E[2 * k] - E[2 * k + 1])) for k, r in enumerate(pend)])
    report('barostat-move vsites', st is not None and worst < 0.25 and st['tried'] + st['tight'] == 24,
           f"a TIP4P-Ew box, its moves on the device: the last move's dE of 8 runs against a second context's energies at the two states: within {worst:.4f} kJ/mol"
           + (f" ({st['accepted']} of {st['tried']} accepted)" if st else ' (no device barostat)'))
    sb, _ = build(barostat=True)
    c, integ = ctx(sb, friction=0); mols = [np.array(m) for m in c.getMolecules()]; del c, integ
    # its dynamics: zero friction, one move in 42 steps (at the 30th), accepted or rejected as its seed has it; and a run
    # with no barostat stepped to the move, its centres and box scaled by hand if the move was accepted, and stepped on
    def nvt(steps_list, st0, box=None, pos=None):
        c, integ = ctx(S, friction=0); c.setPeriodicBoxVectors(*(box or st0.getPeriodicBoxVectors())); c.setPositions(pos if pos is not None else st0.getPositions()); c.setVelocities(st0.getVelocities())
        for k in steps_list: integ.step(k)
        return c.getState(getPositions=True, getVelocities=True)
    at29 = nvt([2, 27], ST0); x29 = arr(at29.getPositions(asNumpy=True)); ctl = arr(nvt([2, 40], ST0).getPositions(asNumpy=True))
    got = {}
    for seed in range(1, 16):
        sb2, _ = build(barostat=True)
        for f in sb2.getForces():
            if isinstance(f, mm.MonteCarloBarostat): f.setFrequency(30); f.setRandomNumberSeed(seed)
        c, integ = ctx(sb2, friction=0); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(2); integ.step(40)
        st = omm_openmm.barostat_state(c); xb = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); del c, integ
        acc = st['last_accepted']
        if acc in got or st['tried'] != 1: continue
        f = st['last_scale'][0] if acc else 1.0
        end = nvt([13], at29, box=[v * f for v in at29.getPeriodicBoxVectors()], pos=scaled(x29, mols, f) if acc else None)
        got[acc] = (np.abs(xb - arr(end.getPositions(asNumpy=True))).max(), np.abs(xb - ctl).max(), f)
        if len(got) == 2: break
    c_ = np.abs(arr(nvt([13], at29).getPositions(asNumpy=True)) - ctl).max()   # (the control: the unmoved run broken at step 29 against unbroken)
    ok = len(got) == 2 and all(v[0] < 3 * max(c_, 1e-6) + 1e-6 for v in got.values()) and got.get(True, (0, 0))[1] > 30 * c_
    report('barostat-move steps', ok, 'a move inside a graph against the same move made from the host, positions after 42 steps: ' +
           ', '.join(f"{'accepted (scale %.6f)' % v[2] if k else 'rejected'} {v[0]:.2e} nm" for k, v in sorted(got.items())) +
           f" (control {c_:.2e}; an accepted move against no move {got.get(True, (0, 0))[1]:.1e})")
    # a run stepped a step a call: its moves are made all the same
    c, integ = ctx(sb); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities())
    for k in range(130): integ.step(1)
    st = omm_openmm.barostat_state(c)
    report('barostat-move single', st is not None and st['tried'] >= 4, f"130 calls of one step: {st['tried'] if st else 0} moves tried")
    del c, integ

if want('external'):
    # CustomExternalForces (restraints to a place) in omm-md's loop: each one's expression compiled into a kernel of the
    # loop's own (OmmIntegrator.cuh's ExtForce) - a periodic one and one of absolute coordinates, global and per-particle
    # parameters. The loop against the step on OpenMM's arrays (OpenMM's kernel for them), zero friction; then under a
    # barostat, the device's energy change at a trial against the context's own, and an accepted move's forces.
    PX = arr(POS); HEAVY = [i for i in range(S.getNumParticles()) if S.getParticleMass(i).value_in_unit(u.dalton) > 2]
    def restrained(barostat=False, cm=True, k=2000.0, absolute=True, spread=False):
        s, _ = build(barostat=barostat, cm=cm)
        f = mm.CustomExternalForce('k*periodicdistance(x,y,z,x0,y0,z0)^2'); f.addGlobalParameter('k', k)
        for nm in ('x0', 'y0', 'z0'): f.addPerParticleParameter(nm)
        for j in (HEAVY[::20] if spread else HEAVY[:800]): f.addParticle(j, list(PX[j] + 0.03))
        s.addForce(f)
        if absolute:
            g = mm.CustomExternalForce('kk*((x-x0)^2+(y-y0)^2+(z-z0)^2)')
            for nm in ('kk', 'x0', 'y0', 'z0'): g.addPerParticleParameter(nm)
            for j in HEAVY[800:1200:2]: g.addParticle(j, [500.0] + list(PX[j] - 0.02))
            s.addForce(g)
        return s
    sx = restrained(); out = {}; nat = {}
    for name, sys_, native in (('loop', sx, True), ('arrays', sx, False), ('arrays again', sx, False), ('free', S, True)):
        c, integ = ctx(sys_, friction=0, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(100)
        out[name] = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nat[name] = omm_openmm.native_loop(c)[0]; del c, integ
    (d, ctl), eff = vs_two(out), rms(out['loop'], out['free'])
    report('external', nat['loop'] and not nat['arrays'] and d < 6e-5 and eff > 10 * d,
           f"restraints in omm-md's loop against OpenMM's kernel for them, 100 steps: {d:.2e} nm (control {ctl:.2e}; without the restraints {eff:.2e})")
    def scaled_(x, mols, f):
        y = x.copy()
        for m in mols: y[m] += x[m].mean(axis=0) * (np.asarray(f) - 1)
        return y
    def b6vec(b6): return mm.Vec3(b6[0], 0, 0), mm.Vec3(b6[3], b6[1], 0), mm.Vec3(b6[4], b6[5], b6[2])
    def still(cm=True):   # (the same System, its barostat never moving: the reference's energies and forces)
        sr = restrained(barostat='iso', cm=cm, k=2e4, absolute=False, spread=True)
        for f_ in sr.getForces():
            if isinstance(f_, mm.MonteCarloBarostat): f_.setFrequency(0)
        return sr
    worst, big, nlx, _, mols = trials(restrained(barostat='iso', k=2e4, absolute=False, spread=True), still(), 8)
    ok = nlx[0] and worst < 0.25 and big > 100
    report('external barostat', ok, f"the device's moves with restraints across the box: a trial's energy change against the context's own, worst {worst:.3f} kJ/mol of changes up to {big:.0f}")
    # an accepted move's forces: from rest over 27 tiny steps an atom outside the constraints has m v / dt = a F(before) + (27 - a) F(at the trial)
    sr = still(cm=False)
    ext = next(f_ for f_ in sr.getForces() if isinstance(f_, mm.CustomExternalForce)); cons = set()
    for k in range(sr.getNumConstraints()): cons.update(sr.getConstraintParameters(k)[:2])
    free = np.array([i for i in range(sr.getNumParticles()) if i not in cons]); mass = np.array([sr.getParticleMass(i).value_in_unit(u.dalton) for i in range(sr.getNumParticles())])
    rf = np.array([j for j in (ext.getParticleParameters(k)[0] for k in range(ext.getNumParticles())) if j not in cons]); best = None
    for seed in range(1, 40):
        sb = restrained(barostat='iso', cm=False, k=2e4, absolute=False, spread=True)
        for f_ in sb.getForces():
            if isinstance(f_, mm.MonteCarloBarostat): f_.setRandomNumberSeed(seed)
        c, integ = ctx(sb, friction=0, dt=1e-7); c.setPositions(ST0.getPositions()); integ.step(27); st = omm_openmm.barostat_state(c)
        hit = st['last_accepted'] and st['tried'] == 1
        if hit: sta = c.getState(getPositions=True, getVelocities=True); x = arr(sta.getPositions(asNumpy=True)); got = arr(sta.getVelocities(asNumpy=True), u.nanometer / u.picosecond) * mass[:, None] / 1e-7
        del c, integ
        if hit:
            Fo, Fn = at_states(sr, [(scaled_(x, mols, 1 / np.array(st['last_scale'])), st['last_box_old']), (x, st['last_box_trial'])], forces=True)
            a_ = min(range(20, 28), key=lambda q: np.abs(got[free] - (q * Fo[free] + (27 - q) * Fn[free])).max()); wantF = a_ * Fo + (27 - a_) * Fn
            err, floor, dF = np.abs(got[rf] - wantF[rf]).max(), np.abs(got[free] - wantF[free]).max(), np.abs(Fn[rf] - Fo[rf]).max() * (27 - a_)
            if best is None or dF / err > best[2] / best[0]: best = (err, floor, dF)
        if best and best[2] > 20 * best[0]: break
    report('external move', best is not None and best[2] > 20 * best[0] and best[0] <= 1.5 * best[1],
           'an accepted move: the restrained atoms outside constraints integrate from the trial\'s forces - ' + (f'summed forces off by {best[0]:.1f} (every such atom: {best[1]:.1f}) where the move changed the restraints\' by {best[2]:.0f}' if best else 'no accepted first move in 39 seeds'))

if want('custom'):
    # CustomBondForce, CustomAngleForce, CustomTorsionForce and CustomCompoundBondForce in omm-md's loop (each expression a kernel of the loop's
    # own, OpenMM's geometry): on the System's own bonds, angles and torsions with strengths that matter, global and
    # per-term parameters, one force periodic - the loop against the step on OpenMM's arrays, zero friction
    def customised():
        s, _ = build()
        hb = next(f for f in s.getForces() if isinstance(f, mm.HarmonicBondForce)); ha = next(f for f in s.getForces() if isinstance(f, mm.HarmonicAngleForce)); pt = next(f for f in s.getForces() if isinstance(f, mm.PeriodicTorsionForce))
        b = mm.CustomBondForce('0.5*kb*(r-r0)^2+c*r'); b.addPerBondParameter('kb'); b.addPerBondParameter('r0'); b.addGlobalParameter('c', 30.0); b.setUsesPeriodicBoundaryConditions(True)
        for k in range(0, 600, 2): p1, p2, r0, kk = hb.getBondParameters(k); b.addBond(p1, p2, [5e4, r0.value_in_unit(u.nanometer) + 0.004])
        an = mm.CustomAngleForce('ka*(theta-t0)^2'); an.addGlobalParameter('ka', 150.0); an.addPerAngleParameter('t0')
        for k in range(0, 900, 3): p1, p2, p3, t0, kk = ha.getAngleParameters(k); an.addAngle(p1, p2, p3, [t0.value_in_unit(u.radian) + 0.05])
        t = mm.CustomTorsionForce('kt*(1+cos(2*theta-ph))+kq*min(dt, 2*3.141592653589793-dt)^2; dt=abs(theta-q0)'); t.addGlobalParameter('kt', 8.0); t.addPerTorsionParameter('ph'); t.addPerTorsionParameter('kq'); t.addPerTorsionParameter('q0')
        for k in range(0, 1600, 4): p1, p2, p3, p4 = pt.getTorsionParameters(k)[:4]; t.addTorsion(p1, p2, p3, p4, [0.3 * (k % 7), 20.0, 0.5 * (k % 5) - 1.0])
        cc = mm.CustomCompoundBondForce(4, 'kd*(distance(p1,p4)-d0)^2 + 40*(angle(p1,p2,p3)-a0)^2 + 6*(1+cos(dihedral(p1,p2,p3,p4)-ph)) + 300*(z1-z3)^2 + 200*(pointdistance(x2,y2,z2,x4,y4,z4)-0.25)^2 + well(distance(p2,p3)) + 30*pick(sel)*distance(p1,p2)')
        cc.addTabulatedFunction('well', mm.Continuous1DFunction([400.0 * (0.05 * k - 0.16) ** 2 for k in range(9)], 0.0, 0.4)); cc.addTabulatedFunction('pick', mm.Discrete1DFunction([1.0, -2.0, 0.5]))
        cc.addGlobalParameter('kd', 800.0); cc.addPerBondParameter('d0'); cc.addPerBondParameter('a0'); cc.addPerBondParameter('ph'); cc.addPerBondParameter('sel')
        for k in range(2, 1600, 8): p1, p2, p3, p4 = pt.getTorsionParameters(k)[:4]; cc.addBond([p1, p2, p3, p4], [0.3, 1.9, 0.4 * (k % 5), (k // 8) % 3])
        for f in (b, an, t, cc): s.addForce(f)
        return s
    sc = customised(); out = {}; nat = {}
    for name, sys_, native in (('loop', sc, True), ('arrays', sc, False), ('arrays again', sc, False), ('free', S, True)):
        c, integ = ctx(sys_, friction=0, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(100)
        out[name] = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nat[name] = omm_openmm.native_loop(c)[0]; del c, integ
    (d, ctl), eff = vs_two(out), rms(out['loop'], out['free'])
    report('custom', nat['loop'] and not nat['arrays'] and d < 6e-5 and eff > 10 * d,
           f"custom bonds, angles, torsions and compound bonds (tabulated functions in them) in omm-md's loop against OpenMM's kernels for them, 100 steps: {d:.2e} nm (control {ctl:.2e}; without them {eff:.2e})")

if want('centroid'):
    # CustomCentroidBondForce in omm-md's loop (the groups' centres, the bonds over them, the forces back by weight)
    # against OpenMM's own kernel (the steps one at a time there), zero friction; a periodic one beside the device's barostat
    HV = [i for i in range(S.getNumParticles()) if S.getParticleMass(i).value_in_unit(u.dalton) > 2]
    def centroided(barostat=False):
        s, _ = build(barostat=barostat)
        f = mm.CustomCentroidBondForce(3, 'kd*(distance(g1,g2)-d0)^2 + 60*(angle(g1,g2,g3)-1.2)^2 + 150*(z1-z3)^2'); f.addGlobalParameter('kd', 4000.0); f.addPerBondParameter('d0'); f.setUsesPeriodicBoundaryConditions(True)
        for g in range(6): f.addGroup(HV[150 * g:150 * g + 150] if g % 2 else HV[150 * g:150 * g + 90], [] if g % 2 else [1.0 + 0.01 * k for k in range(90)])
        f.addBond([0, 1, 2], [0.5]); f.addBond([3, 4, 5], [0.8]); f.addBond([0, 3, 5], [1.5]); s.addForce(f); return s
    sc = centroided(); out = {}; nat = {}
    for name, sys_, native in (('loop', sc, True), ('arrays', sc, False), ('arrays again', sc, False), ('free', S, True)):
        c, integ = ctx(sys_, friction=0, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(200)
        out[name] = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nat[name] = omm_openmm.native_loop(c)[0]; del c, integ
    (d, ctl), eff = vs_two(out), rms(out['loop'], out['free'])
    report('centroid', nat['loop'] and not nat['arrays'] and d < 6e-5 and eff > 10 * d,
           f"centroid bonds in omm-md's loop against OpenMM's kernel, 200 steps: {d:.2e} nm (control {ctl:.2e}; without them {eff:.2e})")
    c, integ = ctx(centroided(barostat='iso')); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(600); st = omm_openmm.barostat_state(c)
    report('centroid barostat', omm_openmm.native_loop(c)[0] and st is not None and st['tried'] > 10, f"beside a barostat: omm-md's loop, the device's moves ({st['tried'] if st else 0} tried in 600 steps)"); del c, integ
    # a compound bond between two molecules: its energy changes with a move the device would not see - OpenMM's barostat's
    sm, _ = build(barostat='iso'); water_o = next(i for i in reversed(HV))
    cb = mm.CustomCompoundBondForce(2, '50*(distance(p1,p2)-1.0)^2'); cb.addBond([HV[0], water_o], []); sm.addForce(cb)
    c, integ = ctx(sm); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(300); nl = omm_openmm.native_loop(c)
    v0 = c.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3); integ.step(700); v1 = c.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3)
    report('barostat span', not nl[0] and omm_openmm.barostat_state(c) is None and v0 != v1, f"a compound bond across two molecules beside a barostat: {nl[1]}; the box moved by OpenMM's barostat"); del c, integ

if want('cv'):
    # a CustomCVForce in omm-md's loop: three collective variables (a distance, a distance between two groups' centres, a
    # torsion), an expression with a tabulated bias over two of them and a global parameter - against OpenMM's own (its
    # expression on the host, a step at a time); the bias changed after 100 steps of 200 (metadynamics' way); a parameter set
    HV = [i for i in range(S.getNumParticles()) if S.getParticleMass(i).value_in_unit(u.dalton) > 2]
    pt_ = next(f for f in S.getForces() if isinstance(f, mm.PeriodicTorsionForce))
    def with_cv():
        s, _ = build()
        d = mm.CustomBondForce('r'); d.addBond(HV[10], HV[400], [])
        cg = mm.CustomCentroidBondForce(2, 'distance(g1,g2)'); cg.addGroup(HV[0:200]); cg.addGroup(HV[600:900]); cg.addBond([0, 1], [])
        ph = mm.CustomTorsionForce('theta'); ph.addTorsion(*pt_.getTorsionParameters(40)[:4], [])
        cv = mm.CustomCVForce('k1*(d-1.0)^2 + 800*(c-1.2)^2 + 25*cos(phi) + bias(d, c) + 3*eb + 0.5*ea^2 + 6*et'); cv.addGlobalParameter('k1', 600.0)
        cv.addCollectiveVariable('d', d); cv.addCollectiveVariable('c', cg); cv.addCollectiveVariable('phi', ph)
        hb_ = mm.HarmonicBondForce(); hb_.addBond(HV[20], HV[300], 1.0, 50.0); ha_ = mm.HarmonicAngleForce(); ha_.addAngle(HV[5], HV[150], HV[420], 1.5, 30.0); pt2 = mm.PeriodicTorsionForce(); pt2.addTorsion(*pt_.getTorsionParameters(80)[:4], 2, 0.7, 4.0)
        cv.addCollectiveVariable('eb', hb_); cv.addCollectiveVariable('ea', ha_); cv.addCollectiveVariable('et', pt2)
        cv.addTabulatedFunction('bias', mm.Continuous2DFunction(8, 6, [3.0 * np.sin(0.9 * i) * np.cos(0.7 * j) for j in range(6) for i in range(8)], 0.0, 5.0, 0.0, 4.0))
        s.addForce(cv); return s, cv
    def run(native, change):
        s, cv = with_cv(); c, integ = ctx(s, friction=0, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(100)
        if change == 'bias':
            cv.getTabulatedFunction(0).setFunctionParameters(8, 6, [900.0 * np.cos(1.3 * i) * np.sin(1.1 * j + 0.4) for j in range(6) for i in range(8)], 0.0, 5.0, 0.0, 4.0); cv.updateParametersInContext(c)
        if change == 'k1': c.setParameter('k1', 3000.0)
        integ.step(100); x = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nl = omm_openmm.native_loop(c); del c, integ; return x, nl
    xa, na = run(True, None); xb, nb_ = run(False, None); xc, _ = run(False, None)
    c, integ = ctx(S, friction=0); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(200); xf = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); del c, integ
    d, ctl, eff = rms(xa, xb), rms(xb, xc), rms(xa, xf)
    report('cv', na[0] and not nb_[0] and d < 3 * max(ctl, 3e-4) and eff > 10 * d, f"a CustomCVForce in omm-md's loop against OpenMM's own, 200 steps: {d:.2e} nm (control {ctl:.2e}; without it {eff:.2e})" + ('' if na[0] else f' - not the loop: {na[1]}'))
    for ch in ('bias', 'k1'):
        ya, _ = run(True, ch); yb, _ = run(False, ch)
        report(f'cv {ch}', rms(ya, yb) < 3 * max(ctl, 3e-4) and rms(ya, xa) > 10 * rms(ya, yb), f"{'the tabulated bias' if ch == 'bias' else 'a global parameter'} changed after 100 steps of 200: {rms(ya, yb):.2e} nm from OpenMM's own ({rms(ya, xa):.2e} from the run without the change)")

if want('cv'):
    # ...and beside the device's barostat: a trial's energy change against the context's own (the variables at the
    # trial's positions), and an accepted move's forces - the atoms outside constraints, from rest over 27 tiny steps
    def with_cv_b(freq=None, cm=True):
        s, cv = with_cv()
        s.addForce(BAROSTATS['iso']())
        for i in reversed(range(s.getNumForces())):
            f_ = s.getForce(i)
            if isinstance(f_, mm.CMMotionRemover) and not cm: s.removeForce(i)
            elif isinstance(f_, mm.MonteCarloBarostat) and freq is not None: f_.setFrequency(freq)
        return s
    def scaled_(x, mols, f):
        y = x.copy()
        for m in mols: y[m] += x[m].mean(axis=0) * (np.asarray(f) - 1)
        return y
    def b6vec(b6): return mm.Vec3(b6[0], 0, 0), mm.Vec3(b6[3], b6[1], 0), mm.Vec3(b6[4], b6[5], b6[2])
    worst, _, nlb, _, mols = trials(with_cv_b(), with_cv_b(0), 8)
    ok = nlb[0] and worst < 0.25
    report('cv barostat', ok, f"a CustomCVForce beside the device's barostat: a trial's energy change against the context's own, worst {worst:.3f} kJ/mol" + ('' if nlb[0] else f' - not the loop: {nlb[1]}'))
    sr = with_cv_b(0, cm=False)
    cons = set()
    for k in range(sr.getNumConstraints()): cons.update(sr.getConstraintParameters(k)[:2])
    free = np.array([i for i in range(sr.getNumParticles()) if i not in cons]); mass = np.array([sr.getParticleMass(i).value_in_unit(u.dalton) for i in range(sr.getNumParticles())])
    cvat = np.array([i for i in HV[0:200] + HV[600:900] + [HV[10], HV[400]] if i not in cons]); best = None
    for seed in range(1, 40):
        sb = with_cv_b(cm=False)
        for f_ in sb.getForces():
            if isinstance(f_, mm.MonteCarloBarostat): f_.setRandomNumberSeed(seed)
        c, integ = ctx(sb, friction=0, dt=1e-7); c.setPositions(ST0.getPositions()); integ.step(27); st = omm_openmm.barostat_state(c)
        hit = st['last_accepted'] and st['tried'] == 1
        if hit: sta = c.getState(getPositions=True, getVelocities=True); x = arr(sta.getPositions(asNumpy=True)); got = arr(sta.getVelocities(asNumpy=True), u.nanometer / u.picosecond) * mass[:, None] / 1e-7
        del c, integ
        if hit:
            Fo, Fn = at_states(sr, [(scaled_(x, mols, 1 / np.array(st['last_scale'])), st['last_box_old']), (x, st['last_box_trial'])], forces=True)
            a_ = min(range(20, 28), key=lambda q: np.abs(got[free] - (q * Fo[free] + (27 - q) * Fn[free])).max()); wantF = a_ * Fo + (27 - a_) * Fn
            best = (np.abs(got[cvat] - wantF[cvat]).max(), np.abs(got[free] - wantF[free]).max()); break
    report('cv move', best is not None and best[0] <= 1.5 * best[1] + 1.0, "an accepted move: the variables' atoms outside constraints integrate from the forces at the trial - " + (f'summed forces off by {best[0]:.1f} (every such atom: {best[1]:.1f})' if best else 'no accepted first move in 39 seeds'))

if want('rmsd'):
    # RMSDForce in omm-md's loop (the superposition solved on the device; OpenMM's on the host): as a CustomCVForce's
    # variable in a stiff restraint to the starting structure, and as a force of the System's own
    HV = [i for i in range(S.getNumParticles()) if S.getParticleMass(i).value_in_unit(u.dalton) > 2]
    def rmsd_sys(kind):
        s, _ = build(); r = mm.RMSDForce(POS, HV[0:900:3])
        if kind == 'cv': cv = mm.CustomCVForce('1e6*rmsd^2'); cv.addCollectiveVariable('rmsd', r); s.addForce(cv)
        else: s.addForce(r)
        return s
    for kind in ('cv', 'own'):
        out = {}; nat = {}
        for name, sys_, native in (('loop', rmsd_sys(kind), True), ('arrays', rmsd_sys(kind), False), ('arrays again', rmsd_sys(kind), False), ('free', S, True)):
            c, integ = ctx(sys_, friction=0, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(200)
            out[name] = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nat[name] = omm_openmm.native_loop(c); del c, integ
        d, ctl, eff = rms(out['loop'], out['arrays']), rms(out['arrays'], out['arrays again']), rms(out['loop'], out['free'])
        report(f'rmsd {kind}', nat['loop'][0] and not nat['arrays'][0] and d < 3 * max(ctl, 3e-4) and (eff > 10 * d or kind == 'own'),   # (the System's own: a unit force over 300 atoms - its effect is under the forces' rounding; the kernels are the variable's)
               f"an RMSDForce ({'a CustomCVForce variable' if kind == 'cv' else 'the System own'}) in omm-md's loop against OpenMM's, 200 steps: {d:.2e} nm (control {ctl:.2e}; without it {eff:.2e})" + ('' if nat['loop'][0] else f' - not the loop: {nat["loop"][1]}'))

if want('pair'):
    # CustomNonbondedForce in omm-md's loop (a pair kernel compiled from its expression over the engine's list) against
    # OpenMM's own (its utilities' list, a step at a time): a Lennard-Jones form with per-particle parameters, a switching
    # function and a shorter cutoff; a table by type (NBFIX's shape); interaction groups, two of them overlapping, and a
    # sparse one (an alchemical term's shape)
    def paired(kind, barostat=False, cm=True):
        s, _ = build(barostat=barostat, cm=cm, **({'skin': 0.02, 'overflow': 1024} if kind in ('direct overflow', 'fold overflow') else {})); om = next(f for f in s.getForces() if not isinstance(f, (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce, mm.CMMotionRemover, mm.MonteCarloBarostat)))
        nbx = systems.make(a.system, 0.9, 5e-4, None, None)[0]; nbf = next(f for f in nbx.getForces() if isinstance(f, mm.NonbondedForce)); n_ = s.getNumParticles()
        if kind in ('table', 'table wide'):   # ('table wide': 250 types - past the 200 classes the engine's table takes, the separate kernel's tabulated functions)
            nt = 250 if kind == 'table wide' else 3
            cn = mm.CustomNonbondedForce('acoef(t1, t2)/r^12 - bcoef(t1, t2)/r^6'); cn.addPerParticleParameter('t')
            A = [[1e-9 * (1 + (i + j) % 5) for j in range(nt)] for i in range(nt)]; B = [[2e-5 * (1 + 0.5 * (abs(i - j) % 3)) for j in range(nt)] for i in range(nt)]
            cn.addTabulatedFunction('acoef', mm.Discrete2DFunction(nt, nt, [A[i][j] for j in range(nt) for i in range(nt)])); cn.addTabulatedFunction('bcoef', mm.Discrete2DFunction(nt, nt, [B[i][j] for j in range(nt) for i in range(nt)]))
            for i in range(n_): cn.addParticle([float(i % nt)])
        else:
            cn = mm.CustomNonbondedForce('k*4*eps*((sig/r)^12-(sig/r)^6); sig=0.5*(s1+s2); eps=sqrt(e1*e2)' if kind != 'computed' else 'k*4*eps*((sig/r)^12-(sig/r)^6); sig=0.5*(s1+s2); eps=w1*w2'); cn.addGlobalParameter('k', 1.0); cn.addPerParticleParameter('s'); cn.addPerParticleParameter('e')
            if kind == 'computed': cn.addComputedValue('w', 'sqrt(e)*(1+0.2*k)')
            for i in range(n_): cn.addParticle([0.14 + 0.01 * (i % 4), 1.0 + 0.5 * (i % 3)])
            if kind not in ('fold', 'fold overflow'): cn.setUseSwitchingFunction(True); cn.setSwitchingDistance(0.65)
        cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); cn.setCutoffDistance(0.8 if kind not in ('table', 'table wide', 'fold', 'fold overflow') else 0.9); cn.setUseLongRangeCorrection(barostat is not False and kind != 'direct')   # (the correction over interaction groups is the host's under a barostat: 'direct' beside one without it) ('table' and 'fold': of Lennard-Jones form with the omm force's cutoff and no switch - the engine's own pair kernel's, where the classes are few)
        for k in range(nbf.getNumExceptions()): p1, p2 = nbf.getExceptionParameters(k)[:2]; cn.addExclusion(p1, p2)
        if kind == 'groups': cn.addInteractionGroup(range(0, 1500), range(1000, 9000)); cn.addInteractionGroup(range(500, 2500), range(2000, n_))
        if kind == 'sparse': cn.addInteractionGroup(range(100, 400), range(0, n_))   # (a few atoms against every atom - themselves too: the kernel's scan that loads an entry only where a group holds it)
        if kind in ('direct', 'direct overflow'): cn.addInteractionGroup(range(100, 160), range(0, n_)); cn.addInteractionGroup(range(140, 180), range(150, 4000))   # (fewer still, two groups overlapping: each of them against every slot, no list - pairs of two of them, a pair two groups hold, the exclusions)
        if kind == 'computed':   # (a computed value in the expression's place of a parameter, and 40 interaction groups)
            for g_ in range(40): cn.addInteractionGroup(range(50 * g_, 50 * g_ + 400), range(4000 + 100 * g_, n_))
        s.addForce(cn); return s
    # which engine path each kind must take, from the system: the table where its classes (the force's parameters with the
    # atom's own sigma and epsilon) are at most 200 (pairLJTable); the expression in the engine's pair kernel
    # (ommPairFused) where it is not a table, not sparse (some group's smaller set a twentieth of the atoms or more) and not direct
    def engine_paths(kind):
        sys_ = paired(kind); cn = next(f for f in sys_.getForces() if isinstance(f, mm.CustomNonbondedForce))
        nbf = next(f for f in systems.make(a.system, 0.9, 5e-4, None, None)[0].getForces() if isinstance(f, mm.NonbondedForce)); n_ = sys_.getNumParticles()
        f32 = lambda x: float(np.float32(x))
        classes = {tuple(f32(q) for q in cn.getParticleParameters(i)) + tuple(f32(q.value_in_unit(q.unit)) for q in nbf.getParticleParameters(i)[1:]) for i in range(n_)}
        fold = kind in ('table', 'fold', 'fold overflow') and len(classes) <= 200
        groups = [cn.getInteractionGroupParameters(q) for q in range(cn.getNumInteractionGroups())]
        sparse = bool(groups) and all(20 * min(len(g1), len(g2)) < n_ for g1, g2 in groups)
        return fold, not fold and not sparse
    for kind in ('lj', 'table', 'table wide', 'fold', 'fold overflow', 'groups', 'sparse', 'direct', 'direct overflow', 'computed'):   # ('direct overflow', 'fold overflow': 0.02 nm skins and overflow atoms - the engine's, beside a direct pass and through the table)
        out = {}; nat = {}; said = ''
        for name, sys_, native in (('loop', paired(kind), True), ('arrays', paired(kind), False), ('arrays again', paired(kind), False), ('free', S, True)):
            def go():
                c, integ = ctx(sys_, friction=0, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(100)
                return arr(c.getState(getPositions=True).getPositions(asNumpy=True)), omm_openmm.native_loop(c)
            if name == 'loop': (out[name], nat[name]), said = stderr_of(go)
            else: out[name], nat[name] = go()
        d, ctl, eff = rms(out['loop'], out['arrays']), rms(out['arrays'], out['arrays again']), rms(out['loop'], out['free'])
        folded, fused = 'Lennard-Jones table' in said, 'evaluated in openmm-opt\'s own pair kernel' in said
        report(f'pair {kind}', nat['loop'][0] and not nat['arrays'][0] and d < 3 * max(ctl, 1e-5) and eff > 10 * d and (folded, fused) == engine_paths(kind),
               f"a CustomNonbondedForce ({kind}) in omm-md's loop against OpenMM's own, 100 steps: {d:.2e} nm (control {ctl:.2e}; without it {eff:.2e}){'; the engine table' if folded else ''}{'; in the engine kernel' if fused else ''}" + ('' if nat['loop'][0] else f' - not the loop: {nat["loop"][1]}'))
    # beside the device's barostat: a trial's energy change (the pairs' and the long-range correction's) against the context's own
    def scaled_(x, mols, f):
        y = x.copy()
        for m in mols: y[m] += x[m].mean(axis=0) * (np.asarray(f) - 1)
        return y
    def b6vec(b6): return mm.Vec3(b6[0], 0, 0), mm.Vec3(b6[3], b6[1], 0), mm.Vec3(b6[4], b6[5], b6[2])
    for bk in ('lj', 'fold', 'direct'):
        sr = paired(bk, barostat='iso')
        for f_ in sr.getForces():
            if isinstance(f_, mm.MonteCarloBarostat): f_.setFrequency(0)
        worst, _, nlb, stl, _ = trials(paired(bk, barostat='iso'), sr, 8); ev_with = stl['e_volume']
        report(f'pair barostat {bk}', nlb[0] and worst < 0.25, f"a CustomNonbondedForce beside the device's barostat: a trial's energy change against the context's own, worst {worst:.3f} kJ/mol" + ('' if nlb[0] else f' - not the loop: {nlb[1]}'))
        if bk == 'direct': continue
        # (the long-range correction's coefficient as the device has it - the move's volume term with the force, less without -
        # against OpenMM's: the energy with the correction less without it, times the volume)
        c, integ = ctx(build(barostat='iso')[0], friction=0, dt=1e-9); c.setPositions(ST0.getPositions()); integ.step(77); ev_none = omm_openmm.barostat_state(c)['e_volume']; del c, integ
        es = []
        for lrc in (True, False):
            sx = paired(bk, barostat='iso')
            for f_ in sx.getForces():
                if isinstance(f_, mm.CustomNonbondedForce): f_.setUseLongRangeCorrection(lrc)
                if isinstance(f_, mm.MonteCarloBarostat): f_.setFrequency(0)
            cx, _ = ctx(sx, friction=0); cx.setPositions(ST0.getPositions()); stx = cx.getState(getEnergy=True); es.append(stx.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)); vol = stx.getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3); del cx
        coef_ref, coef_dev = (es[0] - es[1]) * vol, ev_with - ev_none
        report(f'pair correction {bk}', abs(coef_dev - coef_ref) < 2e-3 * abs(coef_ref) + 0.5, f"the long-range correction's coefficient: {coef_dev:.2f} kJ nm^3/mol on the device, OpenMM's {coef_ref:.2f}")

if want('tight'):
    # an Ewald tolerance float cannot reach (2e-5): the omm force's engine in double inside a mixed-precision context - the
    # loop takes its forces and gives it its positions in double. Against the step on OpenMM's arrays; the device's
    # barostat's trial energies; a CustomNonbondedForce's kernel into the engine's double forces
    def tight(barostat=False, pair=False):
        s = systems.make(a.system, 0.9, 2e-5, None, None)[0]
        i, nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
        if pair:
            cn = mm.CustomNonbondedForce('4*eps*((sig/r)^12-(sig/r)^6); sig=0.5*(s1+s2); eps=sqrt(e1*e2)'); cn.addPerParticleParameter('s'); cn.addPerParticleParameter('e')
            for k in range(s.getNumParticles()): cn.addParticle([0.14 + 0.01 * (k % 4), 1.0 + 0.5 * (k % 3)])
            cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); cn.setCutoffDistance(0.8)
            for k in range(nb.getNumExceptions()): p1, p2 = nb.getExceptionParameters(k)[:2]; cn.addExclusion(p1, p2)
            s.addForce(cn)
        s.addForce(omm_openmm.NonbondedForce(nb)); s.removeForce(i)
        if barostat: s.addForce(BAROSTATS['iso']())
        return s
    for kind in ('plain', 'pair'):
        out = {}; nat = {}
        for name, native in (('loop', True), ('arrays', False), ('arrays again', False)):
            c, integ = ctx(tight(pair=kind == 'pair'), friction=0, native=native); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(100)
            out[name] = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nat[name] = omm_openmm.native_loop(c); del c, integ
        d, ctl = rms(out['loop'], out['arrays']), rms(out['arrays'], out['arrays again'])
        report(f'tight {kind}', nat['loop'][0] and not nat['arrays'][0] and d < 2e-6,   # (the bonded terms are single precision in both, each its own kernels: their rounding, as the native case's)
               f"the engine in double{' with a CustomNonbondedForce' if kind == 'pair' else ''}: omm-md's loop against the step on OpenMM's arrays, 100 steps: {d:.2e} nm (control {ctl:.2e})" + ('' if nat['loop'][0] else f' - not the loop: {nat["loop"][1]}'))
    def scaled_(x, mols, f):
        y = x.copy()
        for m in mols: y[m] += x[m].mean(axis=0) * (np.asarray(f) - 1)
        return y
    def b6vec(b6): return mm.Vec3(b6[0], 0, 0), mm.Vec3(b6[3], b6[1], 0), mm.Vec3(b6[4], b6[5], b6[2])
    sr = tight(barostat=True)
    for f_ in sr.getForces():
        if isinstance(f_, mm.MonteCarloBarostat): f_.setFrequency(0)
    worst, _, nlb, _, _ = trials(tight(barostat=True), sr, 6)
    report('tight barostat', nlb[0] and worst < 0.05, f"the engine in double beside the device's barostat: a trial's energy change against the context's own, worst {worst:.4f} kJ/mol" + ('' if nlb[0] else f' - not the loop: {nlb[1]}'))

if want('box-keep'):
    # a new box: the first forces after (forces alone - the list as the force left it after the change: rebuilt today;
    # kept, when a kept list is tried again: dev/omm.md, 'NPT: the barostat inside the graphs') against a list rebuilt
    # there (the same positions
    # set twice: one set reads as a step). The positions scaled with the box, as a barostat moves them - and left where
    # they are, the box growing or shrinking by 1% at most (pairs across the box's faces move by the change with no atom
    # moving in the slots' frame; shrinking further pushes them into each other: forces of 1e6, whose float rounding is
    # the whole difference). A 0.02 nm
    # skin, so what the references or the slack missed would be pairs missed. Measured per atom against the control,
    # one rebuild against another; |f| over 1e4 left out (their rounding is the difference)
    sk, _ = build(skin=0.02)
    c, integ = ctx(sk); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(100)
    st = c.getState(getPositions=True); B = st.getPeriodicBoxVectors(); X = st.getPositions(asNumpy=True)
    F = lambda: arr(c.getState(getForces=True).getForces(asNumpy=True), u.kilojoule_per_mole / u.nanometer)
    def rebuilt(x): c.setPositions(x); c.setPositions(x); return F()
    worst, wctl, msg = 0.0, 0.0, []
    for sc, affine in ((1.005, 1), (0.995, 1), (1.019, 1), (0.981, 1), (1.003, 1), (0.997, 1), (1.005, 0), (1.019, 0), (0.995, 0), (0.99, 0)):
        c.setPeriodicBoxVectors(*B); rebuilt(X)   # (the list built at the original box)
        x = X * sc if affine else X
        if affine: c.setPositions(x)   # (one set: read as a step - the list kept)
        c.setPeriodicBoxVectors(*[v * sc for v in B]); fk = F()
        f1 = rebuilt(x); f2 = rebuilt(x)
        ok = np.linalg.norm(f1, axis=1) < 1e4
        d = np.abs(fk - f1)[ok].max(); dc = np.abs(f2 - f1)[ok].max()
        worst = max(worst, d); wctl = max(wctl, dc); msg.append(f'{sc}{"" if affine else " fixed"}: {d:.4f}')
    report('box-keep', worst < 4 * wctl + 0.01, f'forces on the kept list after a box change against a rebuilt one, largest atom difference kJ/mol/nm {", ".join(msg)}; rebuilt against rebuilt {wctl:.4f}')
    del c, integ

if want('checkpoint'):
    # a run loaded from a checkpoint replays: three runs of 200 steps from one, pairwise (the noise's counter is the
    # context's step count, which the checkpoint holds; before, the integrator's own counter drew another stream, 0.11 nm
    # apart) - against stock's integrator and force replaying the same way
    def replays(omm):
        s, POS1 = (build() if omm else systems.make(a.system, 0.9, 5e-4, None, None)[:2])
        integ = omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002, seed=3) if omm else mm.LangevinMiddleIntegrator(300, 1, 0.002)
        if not omm: integ.setRandomNumberSeed(3)
        c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(POS1); c.setVelocitiesToTemperature(300 * u.kelvin, 1); integ.step(50)
        ck = c.createCheckpoint(); xs = []
        for r in range(3): c.loadCheckpoint(ck); integ.step(200); xs.append(c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer))
        del c, integ
        return max(np.sqrt(((xs[i] - xs[i + 1]) ** 2).sum(1).mean()) for i in range(2))
    d, ds = replays(True), replays(False)
    report('checkpoint', d < 10 * max(ds, 1e-6), f'three runs of 200 steps from one checkpoint, furthest apart {d:.2e} nm (stock\'s integrator and force: {ds:.2e})')

if want('seed'):
    # seed 0 is OpenMM's "a fresh seed each context": two contexts must not take the same trajectory
    xs = []
    for _ in range(2):
        c, integ = ctx(S, seed=0); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(50)
        xs.append(arr(c.getState(getPositions=True).getPositions(asNumpy=True))); del c, integ
    d0 = rms(*xs)
    xs = []
    for _ in range(2):
        c, integ = ctx(S, seed=7); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(50)
        xs.append(arr(c.getState(getPositions=True).getPositions(asNumpy=True))); del c, integ
    d7 = rms(*xs)
    report('seed', d0 > 100 * max(d7, 1e-7), f'seed 0 twice {d0:.2e} nm apart after 50 steps, seed 7 twice {d7:.2e}')

if want('double'):
    c, integ = ctx(S, prec='double'); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); integ.step(500)
    st = c.getState(getEnergy=True)
    T = 2 * st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole) / ((3 * S.getNumParticles() - S.getNumConstraints() - 3) * 0.00831446261815324)
    pe = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    report('double', np.isfinite(pe) and 270 < T < 330, f'double precision 500 steps: potential {pe:.0f} kJ/mol, temperature {T:.1f} K')
    del c, integ

if want('double'):
    # a double-precision context in omm-md's loop: the force sums, the bonded terms (compiled kernels in double; OpenMM's
    # own keep their parameters in single precision, and so do these), the custom kernels and the sites in double. The loop
    # against the step on OpenMM's arrays, 12 steps, each kind: to rounding where the arithmetic is the same (1e-12 nm),
    # to 1e-10 where OpenMM's kernel orders its sums its own way (centroid, CV, pair) and 1e-9 with the big constraint
    # components (their corrections are single precision by design); and the device's barostat's trial energies
    import openmm.app as app
    PX = arr(POS); n_ = S.getNumParticles(); HV = [i for i in range(n_) if S.getParticleMass(i).value_in_unit(u.dalton) > 2]
    nbx_ = systems.make(a.system, 0.9, 5e-4, None, None)[0]; nbf_ = next(f for f in nbx_.getForces() if isinstance(f, mm.NonbondedForce))   # (the System kept: the force is its)
    hb_ = next(f for f in S.getForces() if isinstance(f, mm.HarmonicBondForce)); ha_ = next(f for f in S.getForces() if isinstance(f, mm.HarmonicAngleForce)); pt_ = next(f for f in S.getForces() if isinstance(f, mm.PeriodicTorsionForce))
    def dsys(kind, barostat=False):
        s, _ = build(barostat=barostat)
        if kind == 'external':
            f = mm.CustomExternalForce('k*periodicdistance(x,y,z,x0,y0,z0)^2'); f.addGlobalParameter('k', 2000.0)
            for nm in ('x0', 'y0', 'z0'): f.addPerParticleParameter(nm)
            for j in HV[:800]: f.addParticle(j, list(PX[j] + 0.03))
            s.addForce(f)
        if kind == 'custom':
            b = mm.CustomBondForce('0.5*kb*(r-r0)^2+c*r'); b.addPerBondParameter('kb'); b.addPerBondParameter('r0'); b.addGlobalParameter('c', 30.0)
            for k in range(0, 600, 2): p1, p2, r0, kk = hb_.getBondParameters(k); b.addBond(p1, p2, [5e4, r0.value_in_unit(u.nanometer) + 0.004])
            an = mm.CustomAngleForce('ka*(theta-t0)^2'); an.addGlobalParameter('ka', 150.0); an.addPerAngleParameter('t0')
            for k in range(0, 900, 3): p1, p2, p3, t0, kk = ha_.getAngleParameters(k); an.addAngle(p1, p2, p3, [t0.value_in_unit(u.radian) + 0.05])
            t = mm.CustomTorsionForce('kt*(1+cos(2*theta-ph))'); t.addGlobalParameter('kt', 8.0); t.addPerTorsionParameter('ph')
            for k in range(0, 1600, 4): t.addTorsion(*pt_.getTorsionParameters(k)[:4], [0.3 * (k % 7)])
            cc = mm.CustomCompoundBondForce(4, 'kd*(distance(p1,p4)-d0)^2 + 40*(angle(p1,p2,p3)-1.9)^2 + 6*(1+cos(dihedral(p1,p2,p3,p4)-0.4)) + well(distance(p2,p3))'); cc.addGlobalParameter('kd', 800.0); cc.addPerBondParameter('d0')
            cc.addTabulatedFunction('well', mm.Continuous1DFunction([400.0 * (0.05 * k - 0.16) ** 2 for k in range(9)], 0.0, 0.4))
            for k in range(2, 1600, 8): cc.addBond(list(pt_.getTorsionParameters(k)[:4]), [0.3])
            for f in (b, an, t, cc): s.addForce(f)
        if kind in ('cv', 'centroid'):
            cg = mm.CustomCentroidBondForce(2, 'distance(g1,g2)' if kind == 'cv' else '4000*(distance(g1,g2)-1.0)^2'); cg.addGroup(HV[0:200]); cg.addGroup(HV[600:900]); cg.addBond([0, 1], [])
            if kind == 'centroid': s.addForce(cg)
            else:
                d = mm.CustomBondForce('r'); d.addBond(HV[10], HV[400], []); r = mm.RMSDForce(POS, HV[0:900:3])
                cv = mm.CustomCVForce('600*(d-1.0)^2 + 800*(c-1.2)^2 + 3e4*rm^2 + bias(d, c)'); cv.addCollectiveVariable('d', d); cv.addCollectiveVariable('c', cg); cv.addCollectiveVariable('rm', r)
                cv.addTabulatedFunction('bias', mm.Continuous2DFunction(8, 6, [3.0 * np.sin(0.9 * i) * np.cos(0.7 * j) for j in range(6) for i in range(8)], 0.0, 5.0, 0.0, 4.0)); s.addForce(cv)
        if kind in ('pair', 'pairdirect'):
            cn = mm.CustomNonbondedForce('4*eps*((sig/r)^12-(sig/r)^6); sig=0.5*(s1+s2); eps=sqrt(e1*e2)'); cn.addPerParticleParameter('s'); cn.addPerParticleParameter('e')
            for i in range(n_): cn.addParticle([0.14 + 0.01 * (i % 4), 1.0 + 0.5 * (i % 3)])
            cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); cn.setCutoffDistance(0.8); cn.setUseSwitchingFunction(True); cn.setSwitchingDistance(0.65)
            for k in range(nbf_.getNumExceptions()): p1, p2 = nbf_.getExceptionParameters(k)[:2]; cn.addExclusion(p1, p2)
            if kind == 'pairdirect': cn.addInteractionGroup(range(100, 160), range(0, n_)); cn.addInteractionGroup(range(140, 180), range(150, 4000))   # (a sparse group's direct pass, in double)
            s.addForce(cn)
        return s
    def drun(sys_, native, nh=False, steps=12, state0=None):
        integ = omm_openmm.NoseHooverIntegrator(300, 10, 0.002, tune_list=False, native_loop=native) if nh else omm_openmm.LangevinMiddleIntegrator(300, 0.0, 0.002, seed=1, tune_list=False, native_loop=native)
        c = mm.Context(sys_, integ, CUDA, {'Precision': 'double'}); stt = state0 or ST0; c.setPositions(stt.getPositions()); c.setVelocities(stt.getVelocities()); integ.step(steps)
        x = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nl = omm_openmm.native_loop(c); del c, integ; return x, nl
    for kind, bar in (('plain', 1e-12), ('nh', 1e-12), ('external', 1e-12), ('custom', 1e-12), ('centroid', 1e-10), ('cv', 1e-10), ('pair', 1e-10), ('pairdirect', 1e-10), ('allbonds', 1e-9), ('tip4pew', 1e-12)):
        state0 = None
        if kind == 'allbonds':
            def mkf():
                s = systems.make(a.system, 0.9, 5e-4, None, None, app.AllBonds)[0]; i, nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce)); s.addForce(omm_openmm.NonbondedForce(nb)); s.removeForce(i); return s
            c = mm.Context(mkf(), mm.LangevinMiddleIntegrator(300, 1, 0.002), CUDA, {'Precision': 'mixed'}); c.setPositions(POS); c.applyConstraints(1e-7); c.setVelocitiesToTemperature(300, 3); c.applyVelocityConstraints(1e-7); c.getIntegrator().step(200); state0 = state_ = c.getState(getPositions=True, getVelocities=True); del c
        elif kind == 'tip4pew':
            ff = app.ForceField('tip4pew.xml'); mod = app.Modeller(app.Topology(), []); mod.addSolvent(ff, model='tip4pew', boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
            def mkf():
                sv = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
                i, nb = next((i, f) for i, f in enumerate(sv.getForces()) if isinstance(f, mm.NonbondedForce)); sv.addForce(omm_openmm.NonbondedForce(nb)); sv.removeForce(i); return sv
            c, ig = ctx(mkf()); c.setPositions(mod.positions); mm.LocalEnergyMinimizer.minimize(c, 10, 600); c.setVelocitiesToTemperature(300 * u.kelvin, 1); ig.step(2000); state0 = c.getState(getPositions=True, getVelocities=True); del c, ig
        else: mkf = (lambda k: (lambda: dsys(k)))(kind)
        xa, na = drun(mkf(), True, nh=kind == 'nh', state0=state0); xb, nb2 = drun(mkf(), False, nh=kind == 'nh', state0=state0); xc, _ = drun(mkf(), False, nh=kind == 'nh', state0=state0)
        report(f'double {kind}', na[0] and not nb2[0] and rms(xa, xb) < bar, f"double precision, {kind}: omm-md's loop against the step on OpenMM's arrays, 12 steps: {rms(xa, xb):.2e} nm (control {rms(xb, xc):.2e})" + ('' if na[0] else f' - not the loop: {na[1]}'))
    def scaled_(x, mols, f):
        y = x.copy()
        for m in mols: y[m] += x[m].mean(axis=0) * (np.asarray(f) - 1)
        return y
    def b6vec(b6): return mm.Vec3(b6[0], 0, 0), mm.Vec3(b6[3], b6[1], 0), mm.Vec3(b6[4], b6[5], b6[2])
    for kind in ('plain', 'external', 'cv', 'pair'):
        sr = dsys(kind, barostat='iso')
        for f_ in sr.getForces():
            if isinstance(f_, mm.MonteCarloBarostat): f_.setFrequency(0)
        worst, _, nlb, _, _ = trials(dsys(kind, barostat='iso'), sr, 5, prec='double')
        report(f'double barostat {kind}', nlb[0] and worst < 1e-4, f"double precision, {kind}, beside the device's barostat: a trial's energy change against the context's own, worst {worst:.2e} kJ/mol" + ('' if nlb[0] else f' - not the loop: {nlb[1]}'))

if want('nograph'):
    # graph_steps longer than the run: every step taken directly - the same dynamics as the graph
    xs = []
    for k in (50, 100000):
        ig = omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, graph_steps=k, seed=1)
        c = mm.Context(S, ig, CUDA, {'Precision': 'mixed'}); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities()); ig.step(100)
        xs.append(arr(c.getState(getPositions=True).getPositions(asNumpy=True))); del c, ig
    d = rms(*xs)
    report('nograph', d < 20 * CTRL, f'graphs against direct steps, 100 steps: {d:.2e} nm (control {CTRL:.2e})')

if want('vsites'):
    # a TIP4P-Ew box: each M site is a massless virtual site the integrator must place after every step from its water
    import openmm.app as app
    ff = app.ForceField('tip4pew.xml'); mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, model='tip4pew', boxSize=mm.Vec3(4, 4, 4) * u.nanometer)
    sv = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    i, nb = next((i, f) for i, f in enumerate(sv.getForces()) if isinstance(f, mm.NonbondedForce))
    sv.addForce(omm_openmm.NonbondedForce(nb)); sv.removeForce(i)
    integ = omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002, seed=1)
    c = mm.Context(sv, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(mod.positions); mm.LocalEnergyMinimizer.minimize(c, 10, 200)
    c.setVelocitiesToTemperature(300 * u.kelvin, 1); integ.step(5000)   # (the clashing box's minimum heats it a while)
    ke = []
    for _ in range(10): integ.step(100); ke.append(c.getState(getEnergy=True).getKineticEnergy().value_in_unit(u.kilojoule_per_mole))
    st = c.getState(getPositions=True); x = arr(st.getPositions(asNumpy=True)); del c, integ
    worst = 0.0; nv = 0
    for k in range(sv.getNumParticles()):
        if not sv.isVirtualSite(k): continue
        vs = sv.getVirtualSite(k); nv += 1
        want_x = sum(vs.getWeight(j) * x[vs.getParticle(j)] for j in range(vs.getNumParticles()))
        worst = max(worst, float(np.linalg.norm(x[k] - want_x)))
    T = 2 * np.mean(ke) / ((3 * (sv.getNumParticles() - nv) - sv.getNumConstraints() - 3) * 0.00831446261815324)
    report('vsites', nv > 0 and worst < 1e-5 and 285 < T < 315, f'{nv} TIP4P-Ew M sites after 6000 steps: furthest {worst:.1e} nm from where their water puts them, temperature {T:.1f} K')

if want('vsites'):
    # the sites in omm-md's loop (their forces moved to their atoms, the sites placed from them: ommSiteForces,
    # ommSitePlace) against the step on OpenMM's arrays (OpenMM's own), zero friction: TIP4P-Ew's average of three atoms,
    # TIP5P's two sites out of the water's plane, a LocalCoordinatesSite
    import openmm.app as app
    def water_box(model, xml):
        ff = app.ForceField(xml); mod = app.Modeller(app.Topology(), []); mod.addSolvent(ff, model=model, boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
        sv = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
        return sv, mod.positions
    for name, (model, xml) in (('tip4pew', ('tip4pew', 'tip4pew.xml')), ('tip5p', ('tip5p', 'tip5p.xml')), ('local', ('tip4pew', 'tip4pew.xml')), ('sym', ('tip4pew', 'tip4pew.xml')), ('symbox', ('tip4pew', 'tip4pew.xml'))):
        if name.startswith('sym') and not hasattr(mm, 'SymmetrySite'):   # (OpenMM 8.3's: before it no such site, and the plugin is built without it)
            print(f'{"vsites loop " + name:<22} skip this OpenMM ({mm.__version__}) has no SymmetrySite', flush=True); continue
        sv, p0 = water_box(model, xml)
        if name.startswith('sym'):   # (each M site a SymmetrySite of its oxygen: a shift; or the box's twofold axis - in fractional coordinates; the site a small charge with a Lennard-Jones core: it lands among other waters)
            nbf_ = next(f for f in sv.getForces() if isinstance(f, mm.NonbondedForce))
            if name == 'symbox': nbf_.setExceptionsUsePeriodicBoundaryConditions(True)   # (a site's exclusions with its water reach across the box: by the nearest image in both)
            for k in range(sv.getNumParticles()):
                if not sv.isVirtualSite(k): continue
                o_ = sv.getVirtualSite(k).getParticle(0)
                if name == 'sym': sv.setVirtualSite(k, mm.SymmetrySite(o_, mm.Vec3(1, 0, 0), mm.Vec3(0, 1, 0), mm.Vec3(0, 0, 1), mm.Vec3(0.01, 0.005, 0), False))
                else: sv.setVirtualSite(k, mm.SymmetrySite(o_, mm.Vec3(-1, 0, 0), mm.Vec3(0, -1, 0), mm.Vec3(0, 0, 1), mm.Vec3(1, 1, 0), True)); nbf_.setParticleParameters(k, 0.03 * (1 if k % 8 < 4 else -1), 0.3, 0.4)
        if name == 'local':   # (each M site a LocalCoordinatesSite off the water's plane: the frame's every axis in its place)
            for k in range(sv.getNumParticles()):
                if sv.isVirtualSite(k): v_ = sv.getVirtualSite(k); sv.setVirtualSite(k, mm.LocalCoordinatesSite(v_.getParticle(0), v_.getParticle(1), v_.getParticle(2), mm.Vec3(1, 0, 0), mm.Vec3(-1, 1, 0), mm.Vec3(-1, 0, 1), mm.Vec3(0.008, 0.006, 0.004)))
        i, nb = next((i, f) for i, f in enumerate(sv.getForces()) if isinstance(f, mm.NonbondedForce)); sv.addForce(omm_openmm.NonbondedForce(nb)); sv.removeForce(i)
        # (the warm-up: symbox's copies among other waters blow up in its first few hundred steps from some starts - stock
        # OpenMM's own integrator and force as often as omm's, 2 in 30 each, at 2 fs and at 1 fs alike: the system's, not the
        # step's - so a warm-up that blows up starts again, minimised afresh, at the next seed; the comparison below as before)
        retries = 0
        for seed in (1, 2, 3):
            c, integ = ctx(sv, seed=seed); c.setPositions(p0); mm.LocalEnergyMinimizer.minimize(c, 10, 600); c.setVelocitiesToTemperature(300 * u.kelvin, seed)
            try: integ.step(3000); st = state(c); break
            except mm.OpenMMException:
                if seed == 3: raise
                retries += 1
            finally: del c, integ
        out = {}; nat = {}; NS = 100 if name == 'symbox' else 300   # (the copies among other waters: a rougher system, its runs apart sooner)
        for arm, native in (('loop', True), ('arrays', False), ('arrays again', False)):
            c, integ = ctx(sv, friction=0, native=native); c.setPositions(st.getPositions()); c.setVelocities(st.getVelocities()); integ.step(NS)
            out[arm] = arr(c.getState(getPositions=True).getPositions(asNumpy=True)); nat[arm] = omm_openmm.native_loop(c); del c, integ
        d, ctl = rms(out['loop'], out['arrays']), rms(out['arrays'], out['arrays again']); x = out['loop']; worst = 0.0; BX = [sv.getDefaultPeriodicBoxVectors()[k].value_in_unit(u.nanometer)[k] for k in range(3)]
        for k in range(sv.getNumParticles()):
            if not sv.isVirtualSite(k): continue
            vs = sv.getVirtualSite(k)
            if isinstance(vs, mm.OutOfPlaneSite):
                p1, p2, p3 = (x[vs.getParticle(j)] for j in range(3)); wx = p1 + vs.getWeight12() * (p2 - p1) + vs.getWeight13() * (p3 - p1) + vs.getWeightCross() * np.cross(p2 - p1, p3 - p1)
            elif name.startswith('sym'):   # (the wrapper hands a SymmetrySite back as a plain VirtualSite)
                po = x[vs.getParticle(0)]; wx = po + np.array([0.01, 0.005, 0]) if name == 'sym' else np.array([BX[0] - po[0], BX[1] - po[1], po[2]])
            elif isinstance(vs, mm.LocalCoordinatesSite):
                p1, p2, p3 = (x[vs.getParticle(j)] for j in range(3)); ex = (p2 - p1) / np.linalg.norm(p2 - p1); ez = np.cross(p2 - p1, p3 - p1); ez /= np.linalg.norm(ez); ey = np.cross(ez, ex)
                wx = p1 + 0.008 * ex + 0.006 * ey + 0.004 * ez
            else: wx = sum(vs.getWeight(j) * x[vs.getParticle(j)] for j in range(vs.getNumParticles()))
            worst = max(worst, float(np.linalg.norm(x[k] - wx)))
        report(f'vsites loop {name}', nat['loop'][0] and not nat['arrays'][0] and d < 3 * max(ctl, 3e-4) and worst < 1e-5,
               f"{name} in omm-md's loop against the step on OpenMM's arrays, {NS} steps: {d:.2e} nm (control {ctl:.2e}); a site at most {worst:.1e} nm from where its water puts it" + ('' if nat['loop'][0] else f' - not the loop: {nat["loop"][1]}') + (f' (the warm-up started again {retries}x: it blew up)' if retries else ''))

def hangles():
    """S with each X-H star's H-H pairs constrained too (as HAngles does to CH2 and CH3): rigid triangles and tetrahedra"""
    s2 = mm.XmlSerializer.clone(S); x = arr(POS); star = {}; have = set()
    for k in range(s2.getNumConstraints()):
        i, j, d = s2.getConstraintParameters(k); have.add((min(i, j), max(i, j)))
        hi, hj = s2.getParticleMass(i).value_in_unit(u.dalton) < 2, s2.getParticleMass(j).value_in_unit(u.dalton) < 2
        if hi != hj: star.setdefault(j if hi else i, []).append(i if hi else j)
    added = 0
    for c, hs in star.items():
        if len(hs) < 2: continue
        for p in range(len(hs)):
            for q in range(p + 1, len(hs)):
                if (min(hs[p], hs[q]), max(hs[p], hs[q])) not in have: s2.addConstraint(hs[p], hs[q], float(np.linalg.norm(x[hs[p]] - x[hs[q]]))); added += 1
    return s2, added

if want('not-native'):
    # what omm's step kernel does not take, stepped by OpenMM's own LangevinMiddleIntegrator kernel in its stead: single
    # precision and the CPU platform. Each against OpenMM's LangevinMiddleIntegrator with the same seed - the same
    # kernel, so the same dynamics to the summation order of the forces (its control: OpenMM's twice)
    plat = mm.Platform.getPlatformByName('CPU') if 'CPU' in [mm.Platform.getPlatform(k).getName() for k in range(mm.Platform.getNumPlatforms())] else mm.Platform.getPlatformByName('Reference')
    for name, sy, prec, platform, steps in (('single', S, 'single', CUDA, 100), (plat.getName().lower(), S, None, plat, 10)):
        def go(ommInteg):
            ig = omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002, seed=7) if ommInteg else mm.LangevinMiddleIntegrator(300, 1, 0.002)
            if not ommInteg: ig.setRandomNumberSeed(7)
            ig.setConstraintTolerance(1e-6)
            c = mm.Context(sy, ig, platform, {'Precision': prec} if prec else {}); c.setPositions(ST0.getPositions()); c.setVelocities(ST0.getVelocities())
            c.applyConstraints(1e-6); c.applyVelocityConstraints(1e-6); ig.step(steps)
            st = c.getState(getPositions=True, getEnergy=True); ke = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
            x = arr(st.getPositions(asNumpy=True)); del c, ig; return x, ke
        (xo, keo), (xr, ker), (xr2, _) = go(True), go(False), go(False)
        d, ctl = rms(xo, xr), rms(xr2, xr)
        report(f'not-native {name}', d < 20 * max(ctl, 1e-7) and np.isfinite(keo) and abs(keo - ker) < 0.01 * abs(ker) + 50,
               f"OpenMM's kernel stepping it: {steps} steps against OpenMM's integrator {d:.2e} nm (control {ctl:.2e}), kinetic {keo:.0f} against {ker:.0f}")

if want('constraints'):
    # constraint components past a water or an X-H star, under omm's own step (ommBigStep): AllBonds' chains, HAngles'
    # triangles on them (each as a block a component, the default where one fits, and as kernels over the grid, a
    # component past a block's), and stars made rigid (H-H added). Verlet from one state against OpenMM's VerletIntegrator (its
    # control: OpenMM's twice), the worst constraint after it, a Langevin run's temperature and constraints; and a
    # tolerance the solver cannot reach ending with its message
    import openmm.app as app
    def general(cons):
        s = systems.make(a.system, 0.9, 5e-4, None, None, cons)[0]
        i, nb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce)); s.addForce(omm_openmm.NonbondedForce(nb)); s.removeForce(i); return s
    SH, nadd = hangles()
    SA = general(app.AllBonds)
    for name, sy, kern in (('AllBonds', SA, 'auto'), ('AllBonds grid', SA, 'grid'), ('HAngles', general(app.HAngles), 'auto'), ('HAngles grid', general(app.HAngles), 'grid'), (f'rigid stars (+{nadd})', SH, 'auto')):
        cons = [sy.getConstraintParameters(k) for k in range(sy.getNumConstraints())]; ci = np.array([c[0] for c in cons]); cj = np.array([c[1] for c in cons]); cd = np.array([c[2].value_in_unit(u.nanometer) for c in cons])
        worst = lambda x: float(np.max(np.abs(np.linalg.norm(x[ci] - x[cj], axis=1) - cd) / cd))
        c = mm.Context(sy, mm.LangevinMiddleIntegrator(300, 1, 0.002), CUDA, {'Precision': 'mixed'}); c.setPositions(POS); c.applyConstraints(1e-7); c.setVelocitiesToTemperature(300, 3); c.applyVelocityConstraints(1e-7)
        c.getIntegrator().step(300); st = state(c); del c
        def go(ig, steps, tol=1e-5):
            ig.setConstraintTolerance(tol); c = mm.Context(sy, ig, CUDA, {'Precision': 'mixed'}); c.setPositions(st.getPositions()); c.setVelocities(st.getVelocities()); ig.step(steps)
            e = c.getState(getPositions=True, getEnergy=True); x = arr(e.getPositions(asNumpy=True)); ke = e.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
            if not isinstance(ig, (mm.VerletIntegrator, mm.NoseHooverIntegrator, mm.LangevinMiddleIntegrator)): NATC.append(omm_openmm.native_loop(c))
            del c, ig; return x, ke
        NATC = []
        xo, _ = go(omm_openmm.VerletIntegrator(0.002, tune_list=False, constraint_kernel=kern), 100); x1, _ = go(mm.VerletIntegrator(0.002), 100); x2, _ = go(mm.VerletIntegrator(0.002), 100)
        xl, ke = go(omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002, seed=5, tune_list=False, constraint_kernel=kern), 3000)
        T = 2 * ke / ((3 * sy.getNumParticles() - sy.getNumConstraints() - 3) * 0.00831446261815324)
        d, ctl = rms(xo, x1), rms(x1, x2)
        # (and Nose-Hoover's two phases around the chain: against OpenMM's NoseHooverIntegrator from the same state)
        xn, _ = go(omm_openmm.NoseHooverIntegrator(300, 10, 0.002, tune_list=False, constraint_kernel=kern), 100); n1, _ = go(mm.NoseHooverIntegrator(300, 10, 0.002), 100); n2, _ = go(mm.NoseHooverIntegrator(300, 10, 0.002), 100)
        dn, ctln = rms(xn, n1), rms(n1, n2)
        report(f'constraints {name if "grid" in name else name.split()[0]} NH', dn < 5 * max(ctln, 1e-7) and worst(xn) < 2e-5 and NATC[-1][0], f"{name}: NoseHoover 100 steps against OpenMM's {dn:.2e} nm (control {ctln:.2e}), worst constraint {worst(xn):.1e}")
        report(f'constraints {name if "grid" in name else name.split()[0]}', d < 5 * max(ctl, 1e-7) and worst(xo) < 2e-5 and worst(xl) < 2e-5 and 285 < T < 315 and all(q[0] for q in NATC),
               f'{name}: Verlet 100 steps against OpenMM {d:.2e} nm (control {ctl:.2e}), worst constraint {worst(xo):.1e} (OpenMM {worst(x1):.1e}); Langevin 3000 steps {T:.1f} K, worst constraint {worst(xl):.1e}' + ('' if all(q[0] for q in NATC) else f' - not omm-md\'s loop: {[q[1] for q in NATC if not q[0]][0]}'))
        if name.startswith('AllBonds'):
            tolX = 1e-17 if kern == 'grid' else 1e-13   # (the grid's corrections are in double: it converges to 1e-13)
            try: go(omm_openmm.VerletIntegrator(0.002, tune_list=False, constraint_kernel=kern), 50, tol=tolX); msg = 'no exception'
            except mm.OpenMMException as e: msg = str(e)
            report(f'constraints tolerance {kern}', 'did not converge' in msg, f'a tolerance of {tolX:g}: {msg[:110]}')

if want('reference'):
    # the force on the Reference platform (where OpenMM's minimizer goes when forces are too large for mixed precision):
    # OpenMM's own NonbondedForce for the same parameters, to the last digit
    s1, pos = systems.make(a.system, 0.9, 5e-4, None, None)[:2]
    s2 = build()[0]
    REF = mm.Platform.getPlatformByName('Reference')
    e = []
    for sy in (s1, s2):
        for f in sy.getForces():
            if isinstance(f, mm.NonbondedForce): f.setUseDispersionCorrection(True)
        c = mm.Context(sy, mm.VerletIntegrator(0.001), REF); c.setPositions(pos)
        e.append(c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)); del c
    report('reference', abs(e[0] - e[1]) < 1e-6 * abs(e[0]), f'Reference platform: {e[1]:.4f} against NonbondedForce {e[0]:.4f} kJ/mol')

print(f'{len(fails)} failed' + (': ' + ', '.join(fails) if fails else ''))
sys.exit(len(fails))
