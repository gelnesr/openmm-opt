"""OmmNonbondedForce against OpenMM's NonbondedForce, setting by setting: what a NonbondedForce can be asked for, omm
asked the same - forces and energy against OpenMM's PME at 1e-6 in double precision with that setting, the bar each
case's own (omm's accuracy, ~3e-4 relative at the default tolerance; the energy within a few kJ/mol of a 3e5 total).
  python tests/test_parity.py [--system=dhfr] [--only=name,...]
Each case prints ok or FAIL with its numbers; the exit status is the number of failures."""
import argparse, os, sys
import numpy as np
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import openmm_opt as omm_openmm, systems
omm_openmm.load(); omm_openmm.set_drop_in(False)   # (openmm-opt: OpenMM's own NonbondedForce stays stock here, the reference)
ap = argparse.ArgumentParser(); ap.add_argument('--system', default='dhfr'); ap.add_argument('--only', default=''); ap.add_argument('--precision', default='mixed', help="omm's contexts' precision (double: omm's double-precision kernels)")
a = ap.parse_args()
CUDA = mm.Platform.getPlatformByName('CUDA')
fails = []
import time; _t = [time.time()]
def worse(w, x):   # (a running worst that a NaN or inf makes inf: max(0.0, nan) is 0.0, and would pass)
    return float('inf') if not (np.isfinite(w) and np.isfinite(x)) else max(w, x)

def report(name, ok, msg):
    # (the seconds since the last result: where a run's time goes)
    now = time.time(); print(f'{name:<22} {"ok  " if ok else "FAIL"} {msg} [{now - _t[0]:.0f} s]', flush=True); _t[0] = now
    if not ok: fails.append(name)
def want(name): return not a.only or name in a.only.split(',')
# an NVE run's drift (the slope of the total energy, 20 samples dt ps apart) against stock's: past three times stock's
# and past what the fit itself can tell from zero - 4 standard errors of a slope through samples scattered by fo (a
# fixed 20 kJ/mol/ps was 2 of them on DHFR with LJPME, whose fluctuation is ~50, and failed one run in ~10 by chance:
# stock's own drift there ranges -5.5 to +14.4 over runs) - or 20, whichever is largest; a broken force drifts by hundreds
def driftOk(do, fo, ds, fs, dt):
    t = np.arange(20) * dt; se = max(fo, fs) / np.sqrt(((t - t.mean()) ** 2).sum())
    return abs(do) < max(3 * abs(ds), 20, 4 * se) and fo < 3 * max(fs, 1)

S0, POS, _ = systems.make(a.system, 0.9, 5e-4, None, None)
_bv = [v.value_in_unit(u.nanometer) for v in S0.getDefaultPeriodicBoxVectors()]
RECT = all(abs(_bv[i][j]) < 1e-9 for i in range(3) for j in range(3) if i != j)   # (dhfr-dodec, dhfr-octa: triclinic)
def nbOf(s): return next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))
# OpenMM before 8.3 leaves a charged system's neutralising background, -k pi Q^2 / (2 V alpha^2), out of its Ewald and PME
# energy, at the alpha it takes (the given one, or sqrt(-ln(2 tol)) / rc), so stock's energy of a charged system moves with
# the tolerance (DHFR here, net charge -11: 6.1 kJ/mol between 5e-4 and 1e-6); from 8.3 on the term is in the energy and
# it does not. omm reports the running OpenMM's energy at its own force's settings; before 8.3 the reference (stock at
# 1e-6) is put at those settings by the difference (asStock), from 8.3 it is already
_ver = tuple(int(x) for x in mm.__version__.split('.')[:2])
OMITS_BG = _ver < (8, 3)
def _v(x): return x._value if hasattr(x, '_value') else x
def alphaOf(nb):
    a0 = _v(nb.getPMEParameters()[0])
    return a0 if a0 > 0 else np.sqrt(-np.log(2 * nb.getEwaldErrorTolerance())) / _v(nb.getCutoffDistance())
def netCharge(nb, lam=None):
    vals = {nb.getGlobalParameterName(k): nb.getGlobalParameterDefaultValue(k) for k in range(nb.getNumGlobalParameters())}
    if lam is not None: vals['lambda'] = lam
    Q = sum(_v(nb.getParticleParameters(i)[0]) for i in range(nb.getNumParticles()))
    for k in range(nb.getNumParticleParameterOffsets()):
        pn, i, dq, _, _ = nb.getParticleParameterOffset(k); Q += vals[pn] * dq
    return Q
def volumeOf(s): b = [_v(v) for v in s.getDefaultPeriodicBoxVectors()]; return b[0][0] * b[1][1] * b[2][2]
def asStock(Er, nbRef, alphaOm, V, lam=None):
    """the reference's energy (stock at nbRef's settings) as stock gives it at omm's force's alpha"""
    if not OMITS_BG or nbRef.getNonbondedMethod() not in (mm.NonbondedForce.PME, mm.NonbondedForce.Ewald, mm.NonbondedForce.LJPME): return Er
    Q = netCharge(nbRef, lam); bg = lambda al: -138.93545764438198 * np.pi * Q * Q / (2 * V * al * al)
    return Er + bg(alphaOf(nbRef)) - bg(alphaOm)
ALPHA0, V0 = alphaOf(nbOf(S0)[1]), volumeOf(S0)   # (omm's forces here: the system's own settings)

def state(s, prec, pos=POS):
    c = mm.Context(s, mm.VerletIntegrator(0.001), CUDA, {'Precision': prec}); c.setPositions(pos)
    st = c.getState(getForces=True, getEnergy=True); del c
    return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

def compare(name, change, frel=5e-4, ediff=5.0, control=False, base=None, pos=None, refAuto=False):
    """the system with its NonbondedForce changed by change(nbf): stock OpenMM (PME 1e-6, double) against omm (mixed).
    control: a method computed exactly (no mesh) - the bar is stock OpenMM's own in mixed precision against double, twice
    over (float arithmetic, and a pair at the cutoff's edge on one side of it and not the other)"""
    base = S0 if base is None else base; pos = POS if pos is None else pos
    ref = mm.XmlSerializer.clone(base); i, nb = nbOf(ref); change(nb); nb.setEwaldErrorTolerance(1e-6)
    if refAuto: nb.setPMEParameters(0, 0, 0, 0)   # (the reference converged, whatever omm was given)
    om = mm.XmlSerializer.clone(base); j, nb2 = nbOf(om); change(nb2); alphaOm = alphaOf(nb2)
    om.addForce(omm_openmm.NonbondedForce(nb2)); om.removeForce(j)
    Fr, Er = state(ref, 'double', pos); F, E = state(om, a.precision, pos); Er = asStock(Er, nb, alphaOm, volumeOf(base))
    rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); extra = ''
    if control:
        Fm, Em = state(ref, 'mixed', pos); ctl = np.linalg.norm(Fm - Fr) / np.linalg.norm(Fr)
        frel = max(2 * ctl, 3e-5); ediff = max(ediff, 2 * abs(Em - Er)); extra = f' (stock in mixed: {ctl:.2e}, {Em - Er:+.2f})'
    report(name, rel < frel and abs(E - Er) < ediff, f'forces rel RMS {rel:.2e}, energy {E:.2f} against {Er:.2f} (diff {E - Er:+.2f}){extra}')
    return rel, E - Er

if want('default'):
    compare('default', lambda nb: None)

if want('short-cutoff'):
    # cutoffs under 0.9 nm (one cutoff, no split): the forces within the tolerance asked for, 5e-4 - the default tier
    # measured at 0.9 nm missed it here (DHFR 0.7 nm 5.6e-4); below 0.9 omm takes the split's setting (OmmForce.cu)
    for rc in (0.8, 0.7):
        compare(f'short-cutoff {rc}', lambda nb, rc=rc: nb.setCutoffDistance(rc))

if want('switching'):
    # OpenMM's LJ switching function (CHARMM's force fields: 1.0-1.2 nm; here 0.75 and 0.85 against the 0.9 cutoff), with
    # and without the dispersion correction (which OpenMM integrates through the switch)
    def sw(d, disp):
        def f(nb): nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(d); nb.setUseDispersionCorrection(disp)
        return f
    for d in (0.75, 0.85):
        for disp in (False, True): compare(f'switching {d}{" +disp" if disp else ""}', sw(d, disp))
    # (and the switch's size against omm without one: what the comparison would miss if the switch did nothing)
    i, nb = nbOf(mm.XmlSerializer.clone(S0))
    off = mm.XmlSerializer.clone(S0); _, n1 = nbOf(off); n1.setEwaldErrorTolerance(1e-6)
    on = mm.XmlSerializer.clone(S0); _, n2 = nbOf(on); n2.setEwaldErrorTolerance(1e-6); n2.setUseSwitchingFunction(True); n2.setSwitchingDistance(0.75)
    F1, E1 = state(off, 'double'); F2, E2 = state(on, 'double')
    print(f'{"":<22}      (the switch at 0.75 itself: forces {np.linalg.norm(F2 - F1) / np.linalg.norm(F1):.2e} relative, energy {E2 - E1:+.1f} kJ/mol)')

def withOmm(s):
    """s with its NonbondedForce as omm's (and that omm force)"""
    j, nb = nbOf(s); f = omm_openmm.NonbondedForce(nb); s.addForce(f); s.removeForce(j); return s

def alchemical(nb, atoms, lam=0.5):
    """an alchemical-style region: a global 'lambda' scaling the atoms' charges and LJ (and their exceptions') off"""
    nb.addGlobalParameter('lambda', lam)
    for i in atoms:
        q, sg, ep = nb.getParticleParameters(i)
        nb.addParticleParameterOffset('lambda', i, -q, 0.0, -ep)
    ins = set(atoms)
    for k in range(nb.getNumExceptions()):
        i, j, qq, sg, ep = nb.getExceptionParameters(k)
        if i in ins or j in ins: nb.addExceptionParameterOffset('lambda', k, -qq, 0.0, -ep)

def ctxOf(s, prec):
    c = mm.Context(s, mm.VerletIntegrator(0.001), CUDA, {'Precision': prec}); c.setPositions(POS); return c
def fe(c):
    st = c.getState(getForces=True, getEnergy=True)
    return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
# one context at a time: a GPU in exclusive-process mode (a cluster's usual setting) allows one CUDA context on it, and
# OpenMM gives each Context its own - so stock's reference and omm's run one after the other, each through the same steps
def seq(s, prec, fns, pos=POS):
    """a context of s: each of fns (functions of it) in turn, their results; the context gone after"""
    c = ctxOf(s, prec) if pos is POS else mm.Context(s, mm.VerletIntegrator(0.001), CUDA, {'Precision': prec})
    if pos is not POS: c.setPositions(pos)
    out = [f(c) for f in fns]; del c; return out
def then(f=None):
    """f applied to a context (a parameter set, positions moved), then its forces and energy"""
    def g(c):
        if f is not None: f(c)
        return fe(c)
    return g
def twoContexts():
    """whether this GPU takes a second context while one lives (not in exclusive-process mode)"""
    s = mm.System(); s.addParticle(1.0); c1 = mm.Context(s, mm.VerletIntegrator(0.001), CUDA)
    try: c2 = mm.Context(s, mm.VerletIntegrator(0.001), CUDA); del c2; return True
    except Exception: return False
    finally: del c1
def skip(name, why): print(f'{name:<22} skip {why}', flush=True)

if want('offsets'):
    # global parameters and parameter offsets (OpenMM's alchemical mechanism): the first 300 atoms' charges and LJ scaled
    # off by lambda - at its default, and after Context.setParameter (0.2, 1, 0): omm against OpenMM, each value
    atoms = list(range(300))
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); nb.setEwaldErrorTolerance(1e-6); alchemical(nb, atoms)
    om = mm.XmlSerializer.clone(S0); _, nb2 = nbOf(om); alchemical(nb2, atoms); withOmm(om)
    lams = (None, 0.2, 1.0, 0.0); fns = [then(None if lam is None else (lambda c, lam=lam: c.setParameter('lambda', lam))) for lam in lams]
    R = seq(ref, 'double', fns); O = seq(om, a.precision, fns); worst, msg, e0, ediff = 0.0, [], None, 0.0
    for lam, (Fr, Er), (F, E) in zip(lams, R, O):
        rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); Er = asStock(Er, nb, ALPHA0, V0, lam)
        worst = worse(worst, rel); ediff = worse(ediff, abs(E - Er)); msg.append(f'{0.5 if lam is None else lam}: {rel:.2e} {E - Er:+.2f}')
        if lam == 1.0: e1 = Er
        if lam == 0.0: e0 = Er
    report('offsets', worst < 5e-4 and ediff < 5, f'lambda -> forces rel RMS, energy diff kJ/mol: {"; ".join(msg)} (the region off against on: {e1 - e0:+.1f} kJ/mol)')

if want('update'):
    # updateParametersInContext: charges halved on 200 atoms and an exception changed in a live context - omm against
    # OpenMM updated alike (Python: omm_openmm.updateParametersInContext with the changed NonbondedForce)
    def change(nb):
        for i in range(1000, 1200):
            q, sg, ep = nb.getParticleParameters(i); nb.setParticleParameters(i, 0.5 * q, sg, ep)
        i, j, qq, sg, ep = nb.getExceptionParameters(10); nb.setExceptionParameters(10, i, j, 0.5 * qq, sg, 2 * ep)
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); nb.setEwaldErrorTolerance(1e-6)
    om = mm.XmlSerializer.clone(S0); _, src = nbOf(om); src = mm.XmlSerializer.clone(src); withOmm(om)
    (F0, E0), (Fr, Er) = seq(ref, 'double', [then(), then(lambda c: (change(nb), nb.updateParametersInContext(c)))])
    (F, E), = seq(om, a.precision, [then(lambda c: (change(src), omm_openmm.updateParametersInContext(src, c)))])
    rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); Er = asStock(Er, nb, ALPHA0, V0)
    report('update', rel < 5e-4 and abs(E - Er) < 5, f'forces rel RMS {rel:.2e}, energy diff {E - Er:+.2f} kJ/mol (the update moved the energy {Er - E0:+.1f})')

if want('update-graph'):
    # the same mid-run under omm's integrator, whose graphs replay the force without calling it: 60 steps, the update,
    # 60 more - against 60 steps from the same state in a context made with the new parameters (zero friction: the same
    # dynamics), the control two such fresh runs
    def change(nb):
        for i in range(1000, 1200):
            q, sg, ep = nb.getParticleParameters(i); nb.setParticleParameters(i, 0.5 * q, sg, 0.8 * ep)
    def run(s, state, steps, src=None):
        integ = omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, seed=1); c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'})
        c.setState(state) if state is not None else (c.setPositions(POS), c.setVelocitiesToTemperature(300 * u.kelvin, 1))
        integ.step(60)
        st = c.getState(getPositions=True, getVelocities=True)
        if src is not None: change(src); omm_openmm.updateParametersInContext(src, c); integ.step(steps)
        x = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer); del c, integ
        return st, x
    sA = mm.XmlSerializer.clone(S0); _, srcA = nbOf(sA); srcA = mm.XmlSerializer.clone(srcA); withOmm(sA)
    st, xA = run(sA, None, 60, srcA)
    sB = mm.XmlSerializer.clone(S0); _, nbB = nbOf(sB); change(nbB); withOmm(sB)
    _, xB = run(sB, st, 0); _, xC = run(sB, st, 0)
    d = np.sqrt(((xA - xB) ** 2).sum(1).mean()); ctl = np.sqrt(((xC - xB) ** 2).sum(1).mean())
    report('update-graph', d < 10 * max(ctl, 1e-6), f'updated after 60 graphed steps, 60 more: {d:.2e} nm rms from a context made with the new parameters (control {ctl:.2e})')

if want('update-pairs'):
    # updateParametersInContext past OpenMM's own, which refuses it: exceptions added and moved to other particles in a
    # live context (the engine built again for them) - against a context made with the changed force, both in a direct
    # evaluation and mid-run under omm's integrator (60 graphed steps, the update, 60 more; zero friction, the control
    # two fresh runs)
    def change(nb):
        nb.addException(5000, 6000, 0.0, 0.1, 0.0)                     # (two far waters' pair taken out)
        nb.addException(7000, 9000, 2.0, 0.3, 0.5)                     # (and one given a pair term of its own)
        i, j, qq, sg, ep = nb.getExceptionParameters(10); nb.setExceptionParameters(10, i, 8000, qq, sg, ep)   # (moved)
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); nb.setEwaldErrorTolerance(1e-6); change(nb)
    om = mm.XmlSerializer.clone(S0); _, src = nbOf(om); src = mm.XmlSerializer.clone(src); withOmm(om)
    (Fr, Er), = seq(ref, 'double', [then()])
    (F0, E0), (F, E) = seq(om, a.precision, [then(), then(lambda c: (change(src), omm_openmm.updateParametersInContext(src, c)))])
    rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); Er = asStock(Er, nb, ALPHA0, V0)
    report('update-pairs', rel < 5e-4 and abs(E - Er) < 5, f'two exceptions added, one moved: forces rel RMS {rel:.2e} against a context made so, energy diff {E - Er:+.2f} (the update moved it {E - E0:+.1f})')
    def run(s, state, steps, src=None):
        integ = omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, seed=1); c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'})
        c.setState(state) if state is not None else (c.setPositions(POS), c.setVelocitiesToTemperature(300 * u.kelvin, 1))
        integ.step(60)
        st = c.getState(getPositions=True, getVelocities=True)
        if src is not None: change(src); omm_openmm.updateParametersInContext(src, c); integ.step(steps)
        x = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer); del c, integ
        return st, x
    sA = mm.XmlSerializer.clone(S0); _, srcA = nbOf(sA); srcA = mm.XmlSerializer.clone(srcA); withOmm(sA)
    st, xA = run(sA, None, 60, srcA)
    sB = mm.XmlSerializer.clone(S0); _, nbB = nbOf(sB); change(nbB); withOmm(sB)
    _, xB = run(sB, st, 0); _, xC = run(sB, st, 0)
    d = np.sqrt(((xA - xB) ** 2).sum(1).mean()); ctl = np.sqrt(((xC - xB) ** 2).sum(1).mean())
    report('update-pairs graph', d < 10 * max(ctl, 1e-6), f'the same after 60 graphed steps, 60 more: {d:.2e} nm rms from a context made so (control {ctl:.2e})')

if want('offsets-graph'):
    # Context.setParameter partway through a run under omm's integrator (its graphs dropped, direct steps first, the new
    # values taken then): 60 steps at lambda 0.5, set to 0.2, 60 more - against 60 steps from the same state in a context
    # made with lambda 0.2 as its default
    def run(lam, state, set_to=None):
        s = mm.XmlSerializer.clone(S0); _, nb = nbOf(s); alchemical(nb, list(range(300)), lam); withOmm(s)
        integ = omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, seed=1); c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'})
        c.setState(state) if state is not None else (c.setPositions(POS), c.setVelocitiesToTemperature(300 * u.kelvin, 1))
        if set_to is not None: integ.step(60); st = c.getState(getPositions=True, getVelocities=True); c.setParameter('lambda', set_to)
        else: st = None
        integ.step(60); x = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer); del c, integ
        return st, x
    st, xA = run(0.5, None, 0.2)
    _, xB = run(0.2, st); _, xC = run(0.2, st)
    d = np.sqrt(((xA - xB) ** 2).sum(1).mean()); ctl = np.sqrt(((xC - xB) ** 2).sum(1).mean())
    report('offsets-graph', d < 10 * max(ctl, 1e-6), f'lambda set after 60 graphed steps, 60 more: {d:.2e} nm rms from a context made at that lambda (control {ctl:.2e})')

if want('reaction-field'):
    # CutoffPeriodic: OpenMM's reaction field (no mesh) - at its default dielectric, at 1 (a plain shifted Coulomb), and
    # with the switch and the dispersion correction
    RF = mm.NonbondedForce.CutoffPeriodic
    compare('reaction-field', lambda nb: nb.setNonbondedMethod(RF), ediff=0.5, control=True)
    compare('reaction-field eps=1', lambda nb: (nb.setNonbondedMethod(RF), nb.setReactionFieldDielectric(1.0)), ediff=0.5, control=True)
    compare('reaction-field +sw', lambda nb: (nb.setNonbondedMethod(RF), nb.setUseSwitchingFunction(True), nb.setSwitchingDistance(0.8), nb.setUseDispersionCorrection(True)), ediff=0.5, control=True)

if want('exceptions-pbc'):
    # exceptions between atoms more than half a box apart in their own positions (OpenMM's default computes an exception
    # there, setExceptionsUsePeriodicBoundaryConditions at the nearest image): five added between protein atoms and far
    # waters' oxygens, both ways, under PME and the reaction field
    L = S0.getDefaultPeriodicBoxVectors()[0][0].value_in_unit(u.nanometer)
    P = np.array(POS.value_in_unit(u.nanometer)); far = []
    for i0 in range(0, 2000, 7):
        d = np.abs(P - P[i0]).max(1)
        cand = [b for b in np.nonzero(d > 0.6 * L)[0] if b > 2600 and b % 3 == 2600 % 3]
        if cand: far.append((i0, int(cand[0])))
        if len(far) == 5: break
    def exc(pbc, method):
        def f(nb):
            nb.setNonbondedMethod(method); nb.setExceptionsUsePeriodicBoundaryConditions(pbc)
            for i0, j0 in far: nb.addException(i0, j0, 0.3, 0.3, 0.5)
        return f
    for method, name in ((mm.NonbondedForce.PME, 'pme'), (mm.NonbondedForce.CutoffPeriodic, 'rf')):
        for pbc in (False, True):
            compare(f'exceptions-pbc {name} {"on" if pbc else "off"}', exc(pbc, method), *((5e-4, 5.0) if name == 'pme' else (5e-4, 0.5, True)))

def vacuum():
    """the system's solute alone (the trailing waters - O, H, H - dropped), its own forces kept: a molecule in vacuum"""
    m = S0.getNumParticles()
    while m >= 3 and abs(S0.getParticleMass(m - 3).value_in_unit(u.dalton) - 15.999) < 0.01 and all(abs(S0.getParticleMass(m - k).value_in_unit(u.dalton) - 1.008) < 0.01 for k in (1, 2)): m -= 3
    s = mm.System(); s.setDefaultPeriodicBoxVectors(*S0.getDefaultPeriodicBoxVectors())
    for i in range(m): s.addParticle(S0.getParticleMass(i))
    for k in range(S0.getNumConstraints()):
        i, j, d = S0.getConstraintParameters(k)
        if i < m and j < m: s.addConstraint(i, j, d)
    for f in S0.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            g = mm.HarmonicBondForce(); [g.addBond(*f.getBondParameters(k)) for k in range(f.getNumBonds()) if max(f.getBondParameters(k)[:2]) < m]
        elif isinstance(f, mm.HarmonicAngleForce):
            g = mm.HarmonicAngleForce(); [g.addAngle(*f.getAngleParameters(k)) for k in range(f.getNumAngles()) if max(f.getAngleParameters(k)[:3]) < m]
        elif isinstance(f, mm.PeriodicTorsionForce):
            g = mm.PeriodicTorsionForce(); [g.addTorsion(*f.getTorsionParameters(k)) for k in range(f.getNumTorsions()) if max(f.getTorsionParameters(k)[:4]) < m]
        elif isinstance(f, mm.NonbondedForce):
            g = mm.NonbondedForce(); g.setCutoffDistance(f.getCutoffDistance())
            for i in range(m): g.addParticle(*f.getParticleParameters(i))
            for k in range(f.getNumExceptions()):
                e = f.getExceptionParameters(k)
                if e[0] < m and e[1] < m: g.addException(*e)
        else: continue
        s.addForce(g)
    return s, POS[:m]

if want('no-cutoff') or want('cutoff-nonperiodic') or want('nonperiodic-run'):
    V, VPOS = vacuum()
    NC, CNP = mm.NonbondedForce.NoCutoff, mm.NonbondedForce.CutoffNonPeriodic
if want('no-cutoff'):
    # NoCutoff: every pair, no images (allpairs.cuh) - the solute in vacuum, and the whole system as it stands
    compare('no-cutoff', lambda nb: nb.setNonbondedMethod(NC), ediff=0.5, control=True, base=V, pos=VPOS)
    compare('no-cutoff whole', lambda nb: nb.setNonbondedMethod(NC), ediff=5.0, control=True)
if want('cutoff-nonperiodic'):
    # CutoffNonPeriodic: the reaction field with no images (the pair list in an internal box no image comes within the
    # cutoff of) - the solute, switched, and the whole system
    compare('cutoff-nonperiodic', lambda nb: nb.setNonbondedMethod(CNP), ediff=0.5, control=True, base=V, pos=VPOS)
    compare('cutoff-nonperiodic sw', lambda nb: (nb.setNonbondedMethod(CNP), nb.setUseSwitchingFunction(True), nb.setSwitchingDistance(0.75), nb.setReactionFieldDielectric(1.0)), ediff=0.5, control=True, base=V, pos=VPOS)
    compare('cutoff-nonperiodic whole', lambda nb: nb.setNonbondedMethod(CNP), ediff=0.5, control=True)
    # the internal box grows: the solute spread threefold about its centre through setPositions, and back
    ref = mm.XmlSerializer.clone(V); _, nb = nbOf(ref); nb.setNonbondedMethod(CNP)
    om = mm.XmlSerializer.clone(V); _, nb2 = nbOf(om); nb2.setNonbondedMethod(CNP); withOmm(om)
    X = np.array(VPOS.value_in_unit(u.nanometer)); c0 = X.mean(0); msg, worst, ediff = [], 0.0, 0.0; scales = (1.0, 3.0, 1.0)
    fns = [then(lambda c, P=(c0 + sc * (X - c0)) * u.nanometer: c.setPositions(P)) for sc in scales]
    R = seq(ref, 'double', fns, VPOS); O = seq(om, 'mixed', fns, VPOS)
    for scale, (Fr, Er), (F, E) in zip(scales, R, O):
        rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); worst = worse(worst, rel); ediff = worse(ediff, abs(E - Er)); msg.append(f'x{scale:g} {rel:.2e} {E - Er:+.2f}')
    report('cutoff-nonperiodic grow', worst < 1e-4 and ediff < 2, 'spread threefold and back (forces rel RMS, energy diff): ' + '; '.join(msg))
    # OpenMM's atom order: the all-pairs path reads OpenMM's positions where they are when its order is the system's,
    # which it keeps unless its own nonbonded utilities have a cutoff - a CustomNonbondedForce with one (zero energy)
    # makes OpenMM reorder (CutoffNonPeriodic only: OpenMM's nonbonded forces must agree on a cutoff, and the custom
    # force has the NonbondedForce's). Each way, 1000 steps under OpenMM's integrator (its graphs), then the forces where the atoms
    # are against stock's there; and the temperature, which a force landing on the wrong atoms would not leave at 300 K
    # (the reordering case on a TIP3P droplet: OpenMM reorders whole molecules, and the solute is one)
    import openmm.app as app
    ffw = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml'); mw = app.Modeller(app.Topology(), [])
    mw.addSolvent(ffw, boxSize=mm.Vec3(2.6, 2.6, 2.6) * u.nanometer)
    DROP = ffw.createSystem(mw.topology, nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=1.0 * u.nanometer, constraints=app.HBonds)
    for method, mname in ((NC, 'no-cutoff'), (CNP, 'cutoff-nonperiodic')):
        for reorder in ((False, True) if method == CNP else (False,)):
            base, bpos = (DROP, mw.positions) if reorder else (V, VPOS)
            def build(omm):
                s2 = mm.XmlSerializer.clone(base); _, nb3 = nbOf(s2); nb3.setNonbondedMethod(method)
                if reorder:
                    cn = mm.CustomNonbondedForce('0*r'); cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic); cn.setCutoffDistance(nb3.getCutoffDistance())
                    for _ in range(s2.getNumParticles()): cn.addParticle([])
                    for e in range(nb3.getNumExceptions()): cn.addExclusion(*nb3.getExceptionParameters(e)[:2])   # (OpenMM: identical exclusions)
                    s2.addForce(cn)
                if omm: withOmm(s2)
                return s2
            so, sr = build(True), build(False)
            integ = mm.LangevinMiddleIntegrator(300, 1, 0.002); co = mm.Context(so, integ, CUDA, {'Precision': 'mixed'}); co.setPositions(bpos)
            mm.LocalEnergyMinimizer.minimize(co, 10, 100); co.setVelocitiesToTemperature(300 * u.kelvin, 1); integ.step(1000)
            st = co.getState(getPositions=True, getEnergy=True); P = st.getPositions()
            dof = 3 * so.getNumParticles() - so.getNumConstraints() - 3
            T = (2 * st.getKineticEnergy() / (dof * u.MOLAR_GAS_CONSTANT_R)).value_in_unit(u.kelvin)
            F, E = fe(co); del co, integ   # (before stock's context: one at a time)
            cr = mm.Context(sr, mm.VerletIntegrator(0.001), CUDA, {'Precision': 'double'}); cr.setPositions(P)
            Fr, Er = fe(cr); rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr)
            del cr
            report(f'nonperiodic order {mname}{" reordered" if reorder else ""}', rel < 1e-4 and abs(E - Er) < 0.5 and 270 < T < 330,
                   f"1000 steps of OpenMM's integrator{' (a 1,692-atom droplet, OpenMM reordering: a CustomNonbondedForce with a cutoff)' if reorder else ''}: forces rel RMS {rel:.2e}, energy diff {E - Er:+.2f}, {T:.0f} K")
if want('nonperiodic-run'):
    # dynamics under omm's integrator (graphs), no friction: the total energy's drift and fluctuation over 2000 steps
    # (2 fs) against stock's integrator with stock's force, each method
    def run(method, omm):
        s = mm.XmlSerializer.clone(V); _, nb = nbOf(s); nb.setNonbondedMethod(method)
        if omm: withOmm(s)
        integ = (omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, seed=1) if omm else mm.LangevinMiddleIntegrator(300, 0, 0.002))
        c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(VPOS); mm.LocalEnergyMinimizer.minimize(c, 10, 200)
        c.setVelocitiesToTemperature(300 * u.kelvin, 3); es = []
        for k in range(20):
            integ.step(100); st = c.getState(getEnergy=True); es.append((st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(u.kilojoule_per_mole))
        del c, integ; es = np.array(es); t = np.arange(len(es)) * 0.2
        fit = np.polyfit(t, es, 1); return fit[0], (es - np.polyval(fit, t)).std()
    for method, name in ((NC, 'no-cutoff'), (CNP, 'cutoff-nonperiodic')):
        (ds, fs), (do, fo) = run(method, False), run(method, True)
        report(f'nonperiodic-run {name}', driftOk(do, fo, ds, fs, 0.2), f"omm's integrator, NVE 4 ps: drift {do:+.1f} kJ/mol/ps, fluctuation {fo:.1f} (stock {ds:+.1f}, {fs:.1f})")

if want('triclinic') and a.system == 'dhfr':
    # triclinic boxes - OpenMM's Modeller's rhombic dodecahedron and truncated octahedron around DHFR (tools/systems.py):
    # PME and the reaction field against stock. (The whole suite runs on either with --system=dhfr-dodec / dhfr-octa.)
    for name in ('dhfr-dodec', 'dhfr-octa'):
        T, TPOS, _ = systems.make(name, 0.9, 5e-4, None, None)
        compare(f'triclinic {name[5:]}', lambda nb: None, base=T, pos=TPOS)
        compare(f'triclinic {name[5:]} rf', lambda nb: nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic), ediff=0.5, control=True, base=T, pos=TPOS)

if want('ljpme'):
    # LJPME: the dispersion's long range on omm's second mesh, against stock's converged (1e-6, double). The energy at a
    # finite split is not the converged one: OpenMM's LJPME shifts each pair at the cutoff by C6 g(beta rc)/rc^6, at its
    # own beta, and leaves out the tail past the cutoff the split does - so the bar on omm's energy (at its own beta, 2.9 /
    # rc, shifted as OpenMM shifts) is stock's own distance from its converged at the same tolerance; the definition
    # itself is checked at an explicit alpha (stock at that alpha, a fine grid: omm takes it). Switched (stock switches
    # the LB LJ alone); its reciprocal space in a group of its own; offsets; the triclinic boxes
    LJ = mm.NonbondedForce.LJPME
    def stockOwn(base, pos):
        r = mm.XmlSerializer.clone(base); _, nb = nbOf(r); nb.setNonbondedMethod(LJ); nb.setEwaldErrorTolerance(1e-6); _, E1 = state(r, 'double', pos)
        r0 = mm.XmlSerializer.clone(base); _, nb0 = nbOf(r0); nb0.setNonbondedMethod(LJ); _, E0 = state(r0, 'mixed', pos)
        return abs(E0 - asStock(E1, nb, alphaOf(nb0), volumeOf(base)))
    bar = stockOwn(S0, POS); print(f'{"":<22}      (stock at its default tolerance: energy {bar:.1f} kJ/mol from its converged)')
    compare('ljpme', lambda nb: nb.setNonbondedMethod(LJ), ediff=bar)
    compare('ljpme +sw', lambda nb: (nb.setNonbondedMethod(LJ), nb.setUseSwitchingFunction(True), nb.setSwitchingDistance(0.75)), ediff=bar)
    def given(nb): nb.setNonbondedMethod(LJ); nb.setLJPMEParameters(3.0, 96, 96, 96)
    compare('ljpme alpha 3', given, ediff=5)
    compare('ljpme exceptions-pbc', lambda nb: (nb.setNonbondedMethod(LJ), nb.setExceptionsUsePeriodicBoundaryConditions(True)), ediff=bar)
    # (the reciprocal group: omm's two parts sum to the whole)
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); nb.setNonbondedMethod(LJ); nb.setReciprocalSpaceForceGroup(2); nb.setForceGroup(1); withOmm(ref)
    c = ctxOf(ref, a.precision)
    def by(g):
        st = c.getState(getForces=True, getEnergy=True, groups=g); return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    (F2, E2), (F4, E4), (F6, E6) = by(2), by(4), by(6); del c
    rs = np.linalg.norm(F2 + F4 - F6) / np.linalg.norm(F6)
    report('ljpme groups', rs < 1e-5 and abs(E2 + E4 - E6) < 0.05, f'direct + reciprocal against both: forces {rs:.1e}, energy {E2 + E4 - E6:+.3f}')
    # offsets: a region's LJ scaled off by lambda, set in the context
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); nb.setNonbondedMethod(LJ); nb.setEwaldErrorTolerance(1e-6); alchemical(nb, list(range(300)))
    om = mm.XmlSerializer.clone(S0); _, nb2 = nbOf(om); nb2.setNonbondedMethod(LJ); alchemical(nb2, list(range(300))); withOmm(om)
    lams = (0.5, 0.0); fns = [then(lambda c, lam=lam: c.setParameter('lambda', lam)) for lam in lams]; worst, msg = 0.0, []
    for lam, (Fr, Er), (F, E) in zip(lams, seq(ref, 'double', fns), seq(om, a.precision, fns)):
        Er = asStock(Er, nb, ALPHA0, V0, lam); rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); worst = worse(worst, rel); msg.append(f'{lam}: {rel:.2e} {E - Er:+.2f}')
    report('ljpme offsets', worst < 5e-4 and all(abs(float(m.split()[-1])) < bar for m in msg), 'lambda -> forces rel RMS, energy diff: ' + '; '.join(msg))
    if a.system == 'dhfr':
        for name in ('dhfr-dodec', 'dhfr-octa'):
            T, TPOS, _ = systems.make(name, 0.9, 5e-4, None, None)
            compare(f'ljpme {name[5:]}', lambda nb: nb.setNonbondedMethod(LJ), ediff=stockOwn(T, TPOS), base=T, pos=TPOS)
    # dynamics: omm's integrator, no friction, against stock's integrator and stock's LJPME
    def run(omm):
        s = mm.XmlSerializer.clone(S0); _, nb = nbOf(s); nb.setNonbondedMethod(LJ)
        if omm: withOmm(s)
        integ = (omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, seed=1) if omm else mm.LangevinMiddleIntegrator(300, 0, 0.002))
        c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(POS); c.setVelocitiesToTemperature(300 * u.kelvin, 3); es = []
        for k in range(20):
            integ.step(100); st = c.getState(getEnergy=True); es.append((st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(u.kilojoule_per_mole))
        del c, integ; es = np.array(es); t = np.arange(len(es)) * 0.2; fit = np.polyfit(t, es, 1); return fit[0], (es - np.polyval(fit, t)).std()
    (ds, fs), (do, fo) = run(False), run(True)
    report('ljpme run', driftOk(do, fo, ds, fs, 0.2), f"omm's integrator, NVE 4 ps: drift {do:+.1f} kJ/mol/ps, fluctuation {fo:.1f} (stock {ds:+.1f}, {fs:.1f})")

if want('groups'):
    # the reciprocal space in a force group of its own (setReciprocalSpaceForceGroup: multiple-time-step integrators) - the
    # NonbondedForce in group 1, its reciprocal space in 2, the rest of the System in 0. omm's two parts are its own split
    # (the prolate split's), not OpenMM's erfc one, so each group's share is omm's and differs from OpenMM's (reported); what holds
    # is that the two groups sum to the whole, and the whole to OpenMM's. And setIncludeDirectSpace(false): the reciprocal
    # part alone, in both groups
    def grp(nb): nb.setForceGroup(1); nb.setReciprocalSpaceForceGroup(2)
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); grp(nb); nb.setEwaldErrorTolerance(1e-6)
    om = mm.XmlSerializer.clone(S0); _, nb2 = nbOf(om); grp(nb2); withOmm(om)
    def by(c, g):
        st = c.getState(getForces=True, getEnergy=True, groups=g)
        return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    fns = [lambda c, g=g: by(c, g) for g in (2, 4, 6)]
    R = dict(zip((2, 4, 6), seq(ref, 'double', fns))); O = dict(zip((2, 4, 6), seq(om, a.precision, fns)))
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    sumF = rel(O[2][0] + O[4][0], O[6][0]); sumE = O[2][1] + O[4][1] - O[6][1]
    tot = rel(O[6][0], R[6][0]); totE = O[6][1] - asStock(R[6][1], nb, ALPHA0, V0)
    report('groups', sumF < 1e-5 and abs(sumE) < 0.05 and tot < 5e-4 and abs(totE) < 5,
           f'direct + reciprocal against both: forces {sumF:.1e}, energy {sumE:+.3f}; both against OpenMM: {tot:.2e}, {totE:+.2f} kJ/mol')
    print(f'{"":<22}      (each group against OpenMM\'s, a different split: direct {rel(O[2][0], R[2][0]):.2f} {O[2][1] - R[2][1]:+.0f} kJ/mol, '
          f'reciprocal {rel(O[4][0], R[4][0]):.2f} {O[4][1] - R[4][1]:+.0f}; the reciprocal forces {np.linalg.norm(O[4][0]) / np.linalg.norm(O[6][0]):.3f} of the whole, OpenMM\'s {np.linalg.norm(R[4][0]) / np.linalg.norm(R[6][0]):.3f})')
    nd = mm.XmlSerializer.clone(S0); _, nb3 = nbOf(nd); grp(nb3); nb3.setIncludeDirectSpace(False); withOmm(nd)
    c = ctxOf(nd, a.precision); D = by(c, 6); del c
    report('no-direct', rel(D[0], O[4][0]) < 1e-5 and abs(D[1] - O[4][1]) < 0.05, f'setIncludeDirectSpace(false), both groups: the reciprocal part ({rel(D[0], O[4][0]):.1e}, {D[1] - O[4][1]:+.3f} kJ/mol)')

if want('mts'):
    # a multiple-time-step run (OpenMM's MTSIntegrator, NVE: the reciprocal space every 4 fs, the rest every 2): the total
    # energy's drift and fluctuation over 2000 outer steps, omm against stock OpenMM (its default PME, mixed) from the
    # same start
    def run(omm):
        s = mm.XmlSerializer.clone(S0); _, nb = nbOf(s); nb.setForceGroup(1); nb.setReciprocalSpaceForceGroup(2)
        if omm: withOmm(s)
        integ = mm.MTSIntegrator(0.004, [(2, 1), (0, 2), (1, 2)]); c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'})
        c.setPositions(POS); c.setVelocitiesToTemperature(300 * u.kelvin, 7)
        es = []
        for k in range(20):
            integ.step(100); st = c.getState(getEnergy=True)
            es.append((st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(u.kilojoule_per_mole))
        del c, integ; es = np.array(es); t = np.arange(len(es)) * 0.4   # ps
        return np.polyfit(t, es, 1)[0], (es - np.polyval(np.polyfit(t, es, 1), t)).std()
    (ds, fs), (do, fo) = run(False), run(True)
    report('mts', driftOk(do, fo, ds, fs, 0.4), f'NVE, reciprocal at 4 fs, the rest at 2: drift {do:+.1f} kJ/mol/ps, fluctuation {fo:.1f} (stock {ds:+.1f}, {fs:.1f})')

TWO = twoContexts() if (want('contexts') or want('multi-device')) else True
if not TWO:
    for name in ('contexts', 'multi-device'):
        if want(name): skip(name, 'this GPU takes one CUDA context at a time (exclusive-process mode): the case needs two alive')
if want('contexts') and TWO:
    # more than one context in a process (OpenMM gives each its own CUDA context, the engine's constants with it): the
    # default and a switched cutoff alive at once, evaluated in turn - each against stock
    def mk(change):
        ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); change(nb); nb.setEwaldErrorTolerance(1e-6)
        om = mm.XmlSerializer.clone(S0); _, nb2 = nbOf(om); change(nb2); withOmm(om)
        return ctxOf(ref, 'double'), ctxOf(om, 'mixed'), asStock(0.0, nb, ALPHA0, V0)
    def sw(nb): nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(0.75)
    A = mk(lambda nb: None); B = mk(sw); msg, worst, ediff = [], 0.0, 0.0
    for name, (cr, co, dE) in (('A', A), ('B', B), ('A', A), ('B', B)):
        Fr, Er = fe(cr); F, E = fe(co); Er += dE; rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); worst = worse(worst, rel); ediff = worse(ediff, abs(E - Er)); msg.append(f'{name} {rel:.2e} {E - Er:+.2f}')
    del A, B
    report('contexts', worst < 5e-4 and ediff < 5, 'two contexts, evaluated in turn (forces rel RMS, energy diff): ' + '; '.join(msg))

if want('two-forces'):
    # two omm forces in one context (they share its constants: each uploads its own): the NonbondedForce split into its
    # charges (cutoff 0.9) and its LJ (cutoff 1.0, switched from 0.8) - against stock with the same two forces
    def split(s):
        j, nb = nbOf(s); nb2 = mm.XmlSerializer.clone(nb)
        for i in range(nb.getNumParticles()):
            q, sg, ep = nb.getParticleParameters(i); nb.setParticleParameters(i, q, sg, 0.0); nb2.setParticleParameters(i, 0.0, sg, ep)
        for k in range(nb.getNumExceptions()):
            i, jj, qq, sg, ep = nb.getExceptionParameters(k); nb.setExceptionParameters(k, i, jj, qq, sg, 0.0); nb2.setExceptionParameters(k, i, jj, 0.0, sg, ep)
        nb2.setCutoffDistance(1.0); nb2.setUseSwitchingFunction(True); nb2.setSwitchingDistance(0.8); nb2.setForceGroup(1); s.addForce(nb2)   # (OpenMM: one cutoff a force group)
        return s
    ref = split(mm.XmlSerializer.clone(S0))
    for f in ref.getForces():
        if isinstance(f, mm.NonbondedForce): f.setEwaldErrorTolerance(1e-6)
    om = split(mm.XmlSerializer.clone(S0))
    for _ in range(2):
        j = next(i for i, f in enumerate(om.getForces()) if isinstance(f, mm.NonbondedForce)); om.addForce(omm_openmm.NonbondedForce(om.getForce(j))); om.removeForce(j)
    Fr, Er = state(ref, 'double'); F, E = state(om, a.precision); rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); Er = asStock(Er, nbOf(ref)[1], ALPHA0, V0)
    report('two-forces', rel < 5e-4 and abs(E - Er) < 5, f'charges at 0.9 nm, LJ at 1.0 switched: forces rel RMS {rel:.2e}, energy diff {E - Er:+.2f} kJ/mol')
    # and under omm's integrator (graphs, the constants uploaded inside them): 100 steps against one omm force holding both
    def run(s):
        integ = omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, seed=1); c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'})
        c.setPositions(POS); c.setVelocitiesToTemperature(300 * u.kelvin, 1); integ.step(100)
        x = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer); del c, integ; return x
    one = mm.XmlSerializer.clone(S0); _, nb1 = nbOf(one); nb1.setCutoffDistance(0.9); withOmm(one)
    two = split(mm.XmlSerializer.clone(S0)); [f.setCutoffDistance(0.9) or f.setUseSwitchingFunction(False) for f in two.getForces() if isinstance(f, mm.NonbondedForce)]
    for _ in range(2):
        j = next(i for i, f in enumerate(two.getForces()) if isinstance(f, mm.NonbondedForce)); two.addForce(omm_openmm.NonbondedForce(two.getForce(j))); two.removeForce(j)
    x1 = run(one); x1b = run(one); x2 = run(two)
    d = np.sqrt(((x2 - x1) ** 2).sum(1).mean()); ctl = np.sqrt(((x1b - x1) ** 2).sum(1).mean())
    report('two-forces-run', d < 1e-3 and np.isfinite(x2).all(), f"omm's integrator, 100 steps, the force as two: {d:.2e} nm rms from one force (two runs of one: {ctl:.2e})")

if want('multi-device') and TWO:
    # a context over several GPUs (DeviceIndex "0,0": OpenMM's multi-device path, two contexts on this one GPU): omm's
    # force on the first device, OpenMM summing the devices' forces into it - against stock on one device, evaluated
    # repeatedly (a force added before OpenMM's clear of the buffer would be lost on some evaluations, not all); and a
    # run with OpenMM's integrator against the same on one device; omm's integrator hands its steps to OpenMM's kernel
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); nb.setEwaldErrorTolerance(1e-6); Fr, Er = state(ref, 'double'); Er = asStock(Er, nb, ALPHA0, V0)
    om = withOmm(mm.XmlSerializer.clone(S0))
    c = mm.Context(om, mm.VerletIntegrator(0.001), CUDA, {'Precision': 'mixed', 'DeviceIndex': '0,0'}); c.setPositions(POS)
    rels = []
    for k in range(5): F, E = fe(c); rels.append(np.linalg.norm(F - Fr) / np.linalg.norm(Fr))
    del c
    report('multi-device', max(rels) < 5e-4 and abs(E - Er) < 5, f'DeviceIndex 0,0, five evaluations: forces rel RMS {min(rels):.2e}..{max(rels):.2e}, energy diff {E - Er:+.2f}')
    def run(dev):
        integ = mm.LangevinMiddleIntegrator(300, 0, 0.002); props = {'Precision': 'mixed'}
        if dev: props['DeviceIndex'] = dev
        c = mm.Context(withOmm(mm.XmlSerializer.clone(S0)), integ, CUDA, props); c.setPositions(POS); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
        integ.step(100); x = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer); del c, integ; return x
    x1, x1b, x2 = run(None), run(None), run('0,0')
    d = np.sqrt(((x2 - x1) ** 2).sum(1).mean()); ctl = np.sqrt(((x1b - x1) ** 2).sum(1).mean())
    report('multi-device run', d < 10 * max(ctl, 1e-6), f"OpenMM's integrator, 100 steps on two devices against one: {d:.2e} nm rms (one against one: {ctl:.2e})")
    # omm's integrator on two devices: OpenMM's LangevinMiddleIntegrator kernel steps it (omm's step takes one GPU) - the
    # same dynamics as OpenMM's integrator there, to the summation order (zero friction)
    def runO(dev):
        integ = omm_openmm.LangevinMiddleIntegrator(300, 0, 0.002, seed=1); props = {'Precision': 'mixed', 'DeviceIndex': dev}
        c = mm.Context(withOmm(mm.XmlSerializer.clone(S0)), integ, CUDA, props); c.setPositions(POS); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
        integ.step(100); x = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer); del c, integ; return x
    xo = runO('0,0'); d = np.sqrt(((xo - x2) ** 2).sum(1).mean())
    report('multi-device omm integrator', d < 10 * max(ctl, 1e-6), f"two devices, OpenMM's kernel stepping it: 100 steps against OpenMM's integrator there {d:.2e} nm rms (one against one: {ctl:.2e})")

if want('pme-parameters'):
    # PME parameters given (setPMEParameters): omm's split is its own, so it takes the accuracy they imply (OpenMM's own
    # rules inverted) and holds its forces under it - a coarse grid, a finer one (2.1e-4 implied), past its reach (below), and
    # one under float's (2.5e-5: in double)
    compare('pme-parameters coarse', lambda nb: nb.setPMEParameters(3.0, 32, 32, 32), refAuto=True)
    rel, _ = compare('pme-parameters fine', lambda nb: nb.setPMEParameters(3.2, 72, 72, 72), frel=2.1e-4, refAuto=True)
    # past omm's reach - given parameters implying better than 1e-7, or a tolerance under it: OpenMM's own NonbondedForce
    # kernel computes the force (saying so), so it is stock's at those settings, to its own run-to-run summation order
    for pname, change in (('past', lambda nb: nb.setPMEParameters(4.5, 512, 512, 512)), ('tolerance 1e-8', lambda nb: nb.setEwaldErrorTolerance(1e-8))):
        st_ = mm.XmlSerializer.clone(S0); _, nbs = nbOf(st_); change(nbs); om = mm.XmlSerializer.clone(st_); withOmm(om)
        Fs, Es = state(st_, 'mixed'); Fo, Eo = state(om, 'mixed')
        rel = np.linalg.norm(Fo - Fs) / np.linalg.norm(Fs)
        report(f'pme-parameters {pname}', rel < 1e-5 and abs(Eo - Es) < 1e-6 * abs(Es), f"OpenMM's kernel computing it: forces {rel:.1e} from stock's at the same settings, energy {Eo:.6g} against {Es:.6g} kJ/mol")
    compare('pme-parameters double', lambda nb: nb.setPMEParameters(3.5, 128, 128, 128), frel=2.5e-5, ediff=0.5, refAuto=True)   # (2.5e-5 implied: double precision's)

def tiled(nx, ny, nz):
    """the system's NonbondedForce tiled nx x ny x nz along its box vectors, the rest of the System dropped (a triclinic
    box's supercell vectors put back in OpenMM's reduced form - the same lattice, so the same periodic system)"""
    bv = np.array([v.value_in_unit(u.nanometer) for v in S0.getDefaultPeriodicBoxVectors()])
    A, B, C = nx * bv[0], ny * bv[1], nz * bv[2]
    C = C - round(C[1] / B[1]) * B; C = C - round(C[0] / A[0]) * A; B = B - round(B[0] / A[0]) * A
    _, nb0 = nbOf(S0); n0 = S0.getNumParticles(); X = np.array(POS.value_in_unit(u.nanometer))
    s = mm.System(); s.setDefaultPeriodicBoxVectors(mm.Vec3(*A), mm.Vec3(*B), mm.Vec3(*C))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb0.getNonbondedMethod()); nb.setCutoffDistance(nb0.getCutoffDistance()); nb.setUseDispersionCorrection(False)
    P = []; prm = [nb0.getParticleParameters(i) for i in range(n0)]; exc = [nb0.getExceptionParameters(k) for k in range(nb0.getNumExceptions())]
    for t, (i, j, k) in enumerate((i, j, k) for i in range(nx) for j in range(ny) for k in range(nz)):
        for a in range(n0): s.addParticle(S0.getParticleMass(a)); nb.addParticle(*prm[a])
        for e in exc: nb.addException(e[0] + t * n0, e[1] + t * n0, *e[2:])
        P.append(X + i * bv[0] + j * bv[1] + k * bv[2])
    s.addForce(nb); return s, np.concatenate(P) * u.nanometer

if want('sizes'):
    # boxes at omm's old limits, which stock takes: a box 2.0 nm across at a 0.9 nm cutoff (omm's list wanted twice the
    # cutoff and skin; the skins are cut to fit now), and DHFR tiled 62 nm tall (a column held 1024 atoms at most) and
    # 37 nm square, 850k atoms (4096 columns at most)
    import openmm.app as app
    ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml'); m = app.Modeller(app.Topology(), [])
    m.addSolvent(ff, boxSize=mm.Vec3(2.0, 2.0, 2.0) * u.nanometer)
    W = ff.createSystem(m.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    compare('sizes small box', lambda nb: None, base=W, pos=m.positions)
    s = withOmm(mm.XmlSerializer.clone(W)); integ = omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002, seed=1)
    c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(m.positions); mm.LocalEnergyMinimizer.minimize(c, 10, 200); integ.step(2000)
    T = (2 * c.getState(getEnergy=True).getKineticEnergy() / (s.getNumParticles() * 3 - s.getNumConstraints() - 3) / (u.MOLAR_GAS_CONSTANT_R)).value_in_unit(u.kelvin); del c, integ
    report('sizes small box run', 250 < T < 350, f"omm's integrator, 2000 steps in the 2.0 nm box: temperature {T:.0f} K")
    # squeezed to 1.86 nm (stock's bound: twice the 0.9 nm cutoff) and back between evaluations: the skins cut to fit
    om = withOmm(mm.XmlSerializer.clone(W)); ref = mm.XmlSerializer.clone(W); _, nb = nbOf(ref); nb.setEwaldErrorTolerance(1e-6)
    X = np.array(m.positions.value_in_unit(u.nanometer)); msg, worst, ediff = [], 0.0, 0.0; fs = (1.0, 0.93, 1.0)
    fns = [then(lambda c, f=f: (c.setPeriodicBoxVectors(mm.Vec3(2 * f, 0, 0), mm.Vec3(0, 2 * f, 0), mm.Vec3(0, 0, 2 * f)), c.setPositions(X * f * u.nanometer))) for f in fs]
    for f, (Fr, Er), (F, E) in zip(fs, seq(ref, 'double', fns, m.positions), seq(om, 'mixed', fns, m.positions)):
        rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); worst = worse(worst, rel); ediff = worse(ediff, abs(E - Er)); msg.append(f'x{f:g} {rel:.2e} {E - Er:+.2f}')
    report('sizes squeeze', worst < 5e-4 and ediff < 5, 'the 2.0 nm box squeezed to 1.86 and back (forces rel RMS, energy diff): ' + '; '.join(msg))
    # (1x1x24, 149 nm tall: past the spread tile's shared memory, the spread without tiles)
    for dims, tol in (((1, 1, 10), 1e-5), ((6, 6, 1), 3e-5), ((1, 1, 24), 1e-5)):
        Tsys, TP = tiled(*dims)
        ref = mm.XmlSerializer.clone(Tsys); _, nb = nbOf(ref); nb.setEwaldErrorTolerance(tol); Fr, Er = state(ref, 'double', TP)
        try: om = withOmm(mm.XmlSerializer.clone(Tsys)); F, E = state(om, 'mixed', TP)
        except Exception as ex: report(f'sizes tiled {"x".join(map(str, dims))}', False, str(ex)[:150]); continue
        rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr); Er = asStock(Er, nb, ALPHA0, volumeOf(Tsys))   # (the tiles' net charge: the background at each tolerance)
        report(f'sizes tiled {"x".join(map(str, dims))}', rel < 5e-4 and abs(E - Er) < 2e-5 * abs(Er), f'{Tsys.getNumParticles()} atoms: forces rel RMS {rel:.2e} against stock at {tol:g}, energy diff {E - Er:+.1f} of {Er:.0f}')

if want('errors'):
    # the engine's errors reach Python as OpenMM's exceptions, and the process goes on: the box squeezed under twice the
    # cutoff between steps (stock refuses it too)
    s = withOmm(mm.XmlSerializer.clone(S0)); integ = mm.VerletIntegrator(0.001); c = mm.Context(s, integ, CUDA, {'Precision': 'mixed'}); c.setPositions(POS)
    c.getState(getForces=True); bv = S0.getDefaultPeriodicBoxVectors()
    if RECT: c.setPeriodicBoxVectors(bv[0] * 0.28, bv[1], bv[2])
    else: c.setPeriodicBoxVectors(bv[0] * 0.28, bv[1] * 0.28, bv[2] * 0.28)   # (one vector alone leaves a triclinic box's reduced form)
    try: c.getState(getForces=True); msg = ''
    except Exception as ex: msg = str(ex)
    del c, integ
    report('errors', 'box' in msg, f'raised: {msg[:120]}')

if want('overflow'):
    # nothing an evaluation finds past its room makes it wrong: each against stock at the same positions -
    # a list past its room (a 0.8 nm skin set at a third of the density, the density then 3.4x: the overflowed groups'
    # pairs computed directly, and the next evaluation's list grown); a spread tile past its room (every atom moved up to
    # 0.4 nm, far past its column: spread straight into the mesh); a layout past its slots at a rebuild (the system cut
    # into 0.3 nm slabs 0.6 nm apart: groups close early at every gap - the engine built again for it)
    # (each a deformation without close contacts: the comparison is of forces, not of overlaps)
    BV = np.array([v.value_in_unit(u.nanometer) for v in S0.getDefaultPeriodicBoxVectors()])   # (rows a, b, c: a triclinic box too)
    X = np.array(POS.value_in_unit(u.nanometer)); rng = np.random.default_rng(5)
    ref = mm.XmlSerializer.clone(S0); _, nb = nbOf(ref); nb.setEwaldErrorTolerance(1e-6); nb.setUseDispersionCorrection(False)
    om = mm.XmlSerializer.clone(S0); j, nb2 = nbOf(om); nb2.setUseDispersionCorrection(False); om.addForce(omm_openmm.NonbondedForce(nb2, skin=0.8, skin_h=0.8)); om.removeForce(j)
    f = 1.5                                               # (setup: the engine set up at a third of the density)
    T = X.copy(); T[:, 0] += 0.4 * np.sin(2 * np.pi * X[:, 2] / BV[2][2])                 # (tile: a shear, columns' atoms spread in x; periodic in c's height, so every image sheared alike)
    Z = X.copy(); Z[:, 2] = np.floor(Z[:, 2] / 0.3) * 0.9 + np.mod(Z[:, 2], 0.3)
    BZ = BV.copy(); BZ[2][2] *= 3                         # (slabs: c's height three times, its x and y kept - the images' shift)
    cfgs = (('setup', BV * f, X * f), ('list', BV, X), ('tile', BV, T), ('slabs', BZ, Z))
    def put(box, P): return lambda c: (c.setPeriodicBoxVectors(mm.Vec3(*box[0]), mm.Vec3(*box[1]), mm.Vec3(*box[2])), c.setPositions(P * u.nanometer))
    fns = [g for _, box, P in cfgs for g in (then(put(box, P)), then())]   # (each configuration: the evaluation, the next)
    R = seq(ref, 'double', fns); O = seq(om, 'mixed', fns)
    # the energy against omm's own in a context made at that configuration (no list, tile or layout carried past its room):
    # what overflowing must not change. Stock's is no bar here - a deformed system moves the mesh's own energy error (the
    # default tier on DHFR stretched 1.5x: -9.7 kJ/mol in the CPU model of the split, against +0.1 as it is)
    # (the mesh as omm's: a context keeps its mesh when the box changes, as stock does, and the split's mesh energy moves
    # with the spacing - DHFR in a dodecahedron, the list case's mesh kept from the 1.5x setup: -6.0 kJ/mol against a fresh
    # context's own mesh, +0.001 against one with the same mesh and the 0.8 nm skin, -6.03 against the same mesh with the
    # default skins. So the reference is a fresh context with the mesh omm holds there: setup's, kept in list and tile;
    # slabs is built again, its mesh its own)
    fresh = mm.XmlSerializer.clone(S0); jf, nbf = nbOf(fresh); nbf.setUseDispersionCorrection(False); fresh.addForce(omm_openmm.NonbondedForce(nbf)); fresh.removeForce(jf)
    meshAs = {'setup': 1.0, 'list': f, 'tile': f, 'slabs': 1.0}
    def freshAt(name, box, P, scale):
        if scale != 1.0: os.environ['OPENMM_OPT_MESH_SCALE'] = repr(scale)
        try: return seq(fresh, 'mixed', [then(put(box, P))])[0][1]
        finally: os.environ.pop('OPENMM_OPT_MESH_SCALE', None)
    Ef = [freshAt(name, box, P, meshAs[name]) for name, box, P in cfgs]
    Eown = [freshAt(name, box, P, 1.0) if meshAs[name] != 1.0 else None for name, box, P in cfgs]
    for k, (name, _, _) in enumerate(cfgs):
        Vk = float(np.prod(np.diag(cfgs[k][1])))
        out = [(np.linalg.norm(F - Fr) / np.linalg.norm(Fr), E - Ef[k], E - asStock(Er, nb, ALPHA0, Vk)) for (Fr, Er), (F, E) in zip(R[2 * k:2 * k + 2], O[2 * k:2 * k + 2])]
        own = '' if Eown[k] is None else f'; a fresh context\'s own mesh {O[2 * k][1] - Eown[k]:+.2f}'
        report(f'overflow {name}', all(r < 5e-4 and abs(d) < 0.5 for r, d, _ in out), '; '.join(f'{r:.2e} {d:+.3f} ({s:+.2f})' for r, d, s in out) + f" (forces rel RMS against stock, energy against a fresh omm context there with omm's mesh (against stock): the evaluation, the next{own})")

if want('double'):
    # double precision: an accuracy float cannot reach (a tolerance under 1e-4) or a double context - against stock's
    # classical Ewald in double at 1e-8 (its PME there is no reference: at 1e-8 it returns garbage, and at 1e-7 is good to
    # ~1e-7): each tier under its tolerance, and the double context at the default
    # (the NonbondedForce alone: in a mixed context OpenMM's own bonded forces are float's, ~2e-5 of the whole)
    def alone():
        s = mm.XmlSerializer.clone(S0)
        for i in reversed(range(s.getNumForces())):
            if not isinstance(s.getForce(i), mm.NonbondedForce): s.removeForce(i)
        return s
    # (a triclinic box: OpenMM's Ewald takes none, so its PME at 1e-7 in double - good to ~1e-7: a bar for the 1e-5 and
    # 1e-6 tiers; the 1e-7 tier there is held to 1e-6, what that reference can tell)
    ref = alone(); _, nb = nbOf(ref); nb.setUseDispersionCorrection(False)
    if RECT: nb.setNonbondedMethod(mm.NonbondedForce.Ewald); nb.setEwaldErrorTolerance(1e-8)
    else: nb.setEwaldErrorTolerance(1e-7)
    REFNAME = 'classical Ewald' if RECT else "stock's PME at 1e-7"
    Fr, Er = state(ref, 'double')
    # (a mixed context holds positions to float's precision - read back, they are up to ~2.4e-7 nm from those set - and
    # every force in it, stock's too, is of those: 4e-6 relative from the forces at the positions set, past the 1e-6
    # tier's bar. omm there matches its double context to 5e-15 from the same positions. So a mixed context is measured
    # against the reference at the positions it holds)
    def held(s, prec):
        c = mm.Context(s, mm.VerletIntegrator(0.001), CUDA, {'Precision': prec}); c.setPositions(POS)
        st = c.getState(getForces=True, getEnergy=True, getPositions=True); del c
        return (st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    def tier(tol, prec):
        om = alone(); _, nb2 = nbOf(om); nb2.setEwaldErrorTolerance(tol); nb2.setUseDispersionCorrection(False); withOmm(om)
        F, E, X = held(om, prec); R, ER = (Fr, Er) if prec == 'double' else state(ref, 'double', X * u.nanometer)
        return np.linalg.norm(F - R) / np.linalg.norm(R), E - asStock(ER, nb, np.sqrt(-np.log(2 * tol)) / _v(nb.getCutoffDistance()), V0)
    for tol, prec in ((1e-5, 'mixed'), (1e-5, 'double'), (1e-6, 'mixed'), (1e-6, 'double'), (1e-7, 'double'), (5e-4, 'double')):
        rel, de = tier(tol, prec)
        bar = tol if RECT or tol >= 1e-6 else 1e-6
        report(f'double {tol:g} {prec}', rel < bar and abs(de) < 1, f'forces rel RMS {rel:.2e} against {REFNAME} (bar {bar:g}), energy diff {de:+.3f} kJ/mol')

if want('reference'):
    # off CUDA (the Reference platform: OpenMM's minimizer goes there) omm's force is OpenMM's own kernel - offsets and
    # the switch included: against stock on the same platform, after a setParameter
    REF = mm.Platform.getPlatformByName('Reference')
    def mk(omm):
        s = mm.XmlSerializer.clone(S0); _, nb = nbOf(s); nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(0.8); alchemical(nb, list(range(300)))
        return withOmm(s) if omm else s
    es = []
    for omm in (False, True):
        c = mm.Context(mk(omm), mm.VerletIntegrator(0.001), REF); c.setPositions(POS); c.setParameter('lambda', 0.2)
        es.append(c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)); del c
    report('reference', abs(es[1] - es[0]) < 1e-6 * abs(es[0]), f'Reference platform, switch and offsets at lambda 0.2: {es[1]:.4f} against stock {es[0]:.4f}')

if want('opencl') and 'OpenCL' not in [mm.Platform.getPlatform(k).getName() for k in range(mm.Platform.getNumPlatforms())]:
    skip('opencl', 'no OpenCL platform in this OpenMM')
elif want('opencl'):
    # on OpenCL (any platform but CUDA) omm's force is OpenMM's own kernel: against stock there
    OCL = mm.Platform.getPlatformByName('OpenCL'); es = []
    for omm in (False, True):
        s = mm.XmlSerializer.clone(S0); s = withOmm(s) if omm else s
        c = mm.Context(s, mm.VerletIntegrator(0.001), OCL); c.setPositions(POS); es.append(c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)); del c
    report('opencl', abs(es[1] - es[0]) < 1e-6 * abs(es[0]), f'OpenCL platform: {es[1]:.4f} against stock {es[0]:.4f}')

if want('serialize'):
    # a switched omm force through XML and back: the same forces
    om = mm.XmlSerializer.clone(S0); j, nb2 = nbOf(om); nb2.setUseSwitchingFunction(True); nb2.setSwitchingDistance(0.8)
    om.addForce(omm_openmm.NonbondedForce(nb2)); om.removeForce(j)
    # (against two contexts of the force as it is: the float atomics' summation order alone moves the largest atom's force
    # by ~1e-3 kJ/mol/nm between contexts, which a fixed 1e-3 bar failed now and then)
    F1, E1 = state(om, 'mixed'); F2, E2 = state(mm.XmlSerializer.clone(om), 'mixed'); F0, _ = state(om, 'mixed')
    d, ctl = np.abs(F1 - F2).max(), np.abs(F1 - F0).max()
    report('serialize', d < 4 * max(ctl, 1e-4) and abs(E1 - E2) < 1e-3, f'through XML and back: forces {d:.1e} (two contexts of the original: {ctl:.1e}), energy {E1 - E2:+.1e}')

print(f'{len(fails)} failed' + (': ' + ', '.join(fails) if fails else ''))
sys.exit(len(fails))
