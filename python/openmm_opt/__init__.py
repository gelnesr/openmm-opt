"""openmm-opt: faster OpenMM on CUDA GPUs, as a plugin for a stock OpenMM (pip or conda).

Installed, it takes effect in every script that imports openmm (openmm_opt_autoload, from a .pth file): OpenMM's own
NonbondedForce is computed by openmm-opt's kernels (prolate electrostatics, openmm-opt's pair list) on the CUDA platform, with no change
to the script. Where openmm-opt would not take a force (several GPUs, an accuracy past its reach, another platform) OpenMM's
own kernel computes it.

For the whole speedup, step with openmm-opt's integrator, which runs whole runs of steps as CUDA graphs:

    import openmm_opt
    integrator = openmm_opt.LangevinMiddleIntegrator(300, 1.0, 0.004)   # in place of openmm.LangevinMiddleIntegrator

The engine and plugin are omm, from colabfold-cuda (Sergey Ovchinnikov, Beer-Ware); see README.md.
"""
import itertools, os, re, sys
import openmm

def _lib():
    # the package's lib/, or - an editable install, this file in the source tree - the one installed into site-packages
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib')
    for d in [here] + [os.path.join(p, 'openmm_opt', 'lib') for p in sys.path if p]:
        if os.path.exists(os.path.join(d, 'libOpenMMOpt.so')): return d
    return here

LIB = _lib()
PLUGIN = os.path.join(LIB, 'libOpenMMOpt.so')
_sources = itertools.count(1)

def load():
    """load the plugin into OpenMM, once a process (openmm_opt_autoload has, where the package is installed)"""
    if getattr(openmm, '_openmm_opt_loaded', False): return
    if not os.path.exists(PLUGIN): raise RuntimeError(f'openmm-opt: no plugin at {PLUGIN} (reinstall: pip install openmm-opt)')
    openmm.Platform.loadPluginsFromDirectory(LIB)
    failures = [f for f in openmm.Platform.getPluginLoadFailures() if 'OpenMMOpt' in f]
    if failures: raise RuntimeError('openmm-opt: the plugin did not load: ' + '; '.join(failures))
    openmm._openmm_opt_loaded = True

def set_drop_in(on):
    """whether contexts made from now on compute OpenMM's own NonbondedForce with openmm-opt (True, the default) or with
    OpenMM's own kernel (False: to compare against stock OpenMM in one process). openmm_opt.NonbondedForce is openmm-opt's
    either way"""
    import ctypes
    load()
    ctypes.CDLL(PLUGIN).ommSetDropIn(ctypes.c_int(1 if on else 0))

def set_electrostatics(method):
    """how contexts made from now on compute a PME NonbondedForce: 'pme', OpenMM's PME itself (its alpha, mesh and
    B-spline window, as OpenMM's own kernel chooses them: the same sum), or 'prolate', openmm-opt's prolate split (faster, a
    different split of the same Ewald sum at the same tolerance). The environment's OPENMM_OPT_ELECTROSTATICS sets it
    at load"""
    import ctypes
    if method not in ('pme', 'prolate'): raise ValueError("electrostatics: 'pme' or 'prolate'")
    load()
    ctypes.CDLL(PLUGIN).ommSetElectrostatics(ctypes.c_int(1 if method == 'pme' else 0))

def get_electrostatics():
    """'pme' or 'prolate': what set_electrostatics last chose"""
    import ctypes
    load()
    return 'pme' if ctypes.CDLL(PLUGIN).ommGetElectrostatics() else 'prolate'

def loaded():
    """whether the plugin is loaded into this process's OpenMM"""
    return getattr(openmm, '_openmm_opt_loaded', False)

def NonbondedForce(force, skin=None, skin_h=None, overflow=None, window_points=None, split=None, window_shape=None):
    """an OmmNonbondedForce standing in for `force` (an openmm.NonbondedForce), copied from it in the plugin (the
    force's address handed over in a node of openmm-opt's type: no XML of its particles - 19 s of an STMV run's start).
    window_points (5, 6; 8, 10 in double), split (the prolate split's shape c) and window_shape (c1) set openmm-opt's mesh by hand
    - an expert's setting: left out, they are chosen from the Ewald error tolerance"""
    load()
    if not isinstance(force, openmm.NonbondedForce): raise ValueError('not a NonbondedForce')
    if not hasattr(force, '_omm_source'): force._omm_source = next(_sources)   # (for updateParametersInContext)
    xml = (f'<?xml version="1.0" ?>\n<Force type="OmmNonbondedForce" version="1" ommFrom="{int(force.this)}" ommSource="{force._omm_source}"'
           f' ommSkin="{-1 if skin is None else skin}" ommSkinH="{-1 if skin_h is None else skin_h}"'
           f' ommOverflow="{-1 if overflow is None else int(overflow)}"'
           f' ommP="{-1 if window_points is None else int(window_points)}" ommC="{-1 if split is None else split}" ommC1="{-1 if window_shape is None else window_shape}"/>')
    return openmm.XmlSerializer.deserialize(xml)

def _need(obj, kind, what):
    """the C side casts the object it is given: anything else would crash the process, not raise"""
    if not isinstance(obj, kind): raise TypeError(f"{what}: an openmm.{kind.__name__} is needed, not {type(obj).__name__}")

def updateParametersInContext(force, context):
    """after changing `force` - the openmm.NonbondedForce an openmm-opt force in `context` was made from (its particles' and
    exceptions' parameters, its offsets' scales) - the new values into the context, as NonbondedForce's own
    updateParametersInContext (the same particles and offsets' targets; exceptions may be added, removed or moved to
    other particles, which OpenMM's own refuses)"""
    import ctypes
    _need(force, openmm.NonbondedForce, 'updateParametersInContext'); _need(context, openmm.Context, 'updateParametersInContext')
    load()
    lib = ctypes.CDLL(PLUGIN)
    err = ctypes.create_string_buffer(1024)
    if lib.ommUpdateParametersInContext(ctypes.c_void_p(int(force.this)), ctypes.c_void_p(int(context.this)), err, len(err), getattr(force, '_omm_source', 0)):
        raise openmm.OpenMMException(err.value.decode())

def barostat_state(context):
    """the device barostat of `context`'s openmm-opt integrator (barostat='device'): a dict - its moves tried and accepted,
    those not taken for the pair list's skins (tight), the largest volume change it tries along each axis (nm^3; an
    isotropic barostat's is the first), and its last move (accepted, not taken (last_tight), its axis, the three length scales, dV and dA, the
    engine's energies before and at the trial, the energy's volume term times the volume, the box before the move, the
    trial's and the one now: the diagonal then b_x, c_x, c_y; a flexible barostat's volume_scale[0] is its largest
    change of a box element, nm) - or None when the moves are OpenMM's own"""
    import ctypes
    _need(context, openmm.Context, 'barostat_state')
    load()
    lib = ctypes.CDLL(PLUGIN)
    out = (ctypes.c_double * 35)(); err = ctypes.create_string_buffer(1024)
    r = lib.ommBarostatState(ctypes.c_void_p(int(context.this)), out, err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    if r: return None
    return dict(tried=int(out[0]), accepted=int(out[1]), tight=int(out[2]), volume_scale=list(out[22:25]), last_accepted=bool(out[3]), last_tight=bool(out[34]), last_axis=int(out[4]),
                last_scale=list(out[25:28]), last_dV=out[5], last_dA=out[6], last_e_old=out[7], last_e_new=out[8], e_volume=out[9], last_box_old=list(out[10:16]), last_box_trial=list(out[28:34]), box=list(out[16:22]))

def tune_list(context):
    """time the pair list's settings again in `context`'s openmm-opt integrator's next graphs (its tune_list, which times them in
    a run's first graphs): after an equilibration - a system still warming or cooling moves its atoms at another pace,
    and the settings timed then are that pace's (ApoA1 begun from its benchmark structure: 1.2% slower than the settings
    timed once it had settled)"""
    import ctypes
    _need(context, openmm.Context, 'tune_list')
    load()
    lib = ctypes.CDLL(PLUGIN)
    err = ctypes.create_string_buffer(1024)
    r = lib.ommTuneList(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    if r: raise openmm.OpenMMException("tune_list: the context's integrator is not openmm-opt's")

def list_tuned(context):
    """False while `context`'s openmm-opt integrator is still timing its list's settings (tune_list) in the run's graphs - a
    benchmark waits for it; True once they are chosen, or where they are not timed"""
    import ctypes
    _need(context, openmm.Context, 'list_tuned')
    load()
    lib = ctypes.CDLL(PLUGIN)
    err = ctypes.create_string_buffer(1024)
    r = lib.ommListTuned(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    if r == 2: raise openmm.OpenMMException("list_tuned: the context's integrator is not openmm-opt's")
    return r == 0

def native_loop(context):
    """whether `context`'s openmm-opt integrator runs openmm-opt's loop inside its graphs (LangevinMiddleIntegrator's native_loop):
    (True, '') once a graph of it has run, or (False, why not)"""
    import ctypes
    _need(context, openmm.Context, 'native_loop')
    load()
    lib = ctypes.CDLL(PLUGIN)
    err = ctypes.create_string_buffer(1024)
    r = lib.ommNativeLoop(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    return (r == 0, err.value.decode())

def NoseHooverIntegrator(temperature, collision_frequency, step_size, chain_length=3, num_mts=3, num_yoshida_suzuki=7, graph_steps=50, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True):
    """OpenMM's NoseHooverIntegrator (one chain over every atom, its leapfrog-middle scheme and chain arithmetic) under
    openmm-opt's step kernel and graphs. temperature K, collision frequency 1/ps, step ps. What openmm-opt's step kernel does not take
    (single precision) is an error here: openmm.NoseHooverIntegrator steps that. The chain's state is in a checkpoint
    (not in a State, as OpenMM's). constraint_kernel, native_loop: LangevinMiddleIntegrator's."""
    if constraint_kernel not in ('auto', 'block', 'grid'): raise ValueError(f"constraint_kernel={constraint_kernel!r}: 'auto', 'block' or 'grid'")
    if barostat not in ('device', 'openmm'): raise ValueError(f"barostat={barostat!r}: 'device' or 'openmm'")
    import openmm.unit as u
    v = lambda q, unit: float(q.value_in_unit(unit)) if hasattr(q, 'value_in_unit') else float(q)   # (float: NumPy 2's repr is np.float64(...))
    load()
    xml = (f'<?xml version="1.0" ?>\n<Integrator type="OmmLangevinMiddleIntegrator" version="1" stepSize="{v(step_size, u.picosecond)!r}" '
           f'constraintTolerance="{float(constraint_tolerance)!r}" temperature="{v(temperature, u.kelvin)!r}" friction="0.0" randomSeed="0" graphSteps="{int(graph_steps)}" '
           f'tuneList="{int(bool(tune_list))}" constraintKernel="{("auto", "block", "grid").index(constraint_kernel)}" deviceBarostat="{("openmm", "device").index(barostat)}" nhChain="{int(chain_length)}" nhMTS="{int(num_mts)}" nhYS="{int(num_yoshida_suzuki)}" nativeLoop="{int(bool(native_loop))}" '
           f'nhFrequency="{v(collision_frequency, u.picosecond**-1)!r}" integrationForceGroups="-1"/>')
    integ = openmm.XmlSerializer.deserialize(xml)
    object.__setattr__(integ, '__class__', _OmmNoseHoover)
    return integ

def VerletIntegrator(step_size, graph_steps=50, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True):
    """OpenMM's VerletIntegrator (leapfrog, no thermostat) under openmm-opt's step kernel and graphs: openmm-opt's LangevinMiddle
    integrator at zero friction, which is that scheme - the same positions as OpenMM's VerletIntegrator from the same
    state to the forces' rounding (test_integrator.py's verlet). The kinetic energy it reports is OpenMM's VerletIntegrator's:
    the stored half-step velocities moved half a step on by the forces first, so it belongs to the positions' time and
    sums with the potential energy to the conserved total."""
    return LangevinMiddleIntegrator(0, 0, step_size, graph_steps=graph_steps, constraint_tolerance=constraint_tolerance, tune_list=tune_list, constraint_kernel=constraint_kernel, barostat=barostat, native_loop=native_loop, _verlet_kinetic=True)

class _OmmLangevinMiddle(openmm.Integrator):
    """openmm-opt's LangevinMiddle integrator as Python sees it: an openmm.Integrator (Context, Simulation, XmlSerializer take
    it as any) with openmm.LangevinMiddleIntegrator's own methods too, so a script written for OpenMM's runs unchanged.
    getTemperature/getFriction return unit quantities and the setters take a quantity or a plain number (K, 1/ps), as
    OpenMM's do; a change is taken up at the next step"""
    def _get(self, what):
        import ctypes
        out, err = ctypes.c_double(), ctypes.create_string_buffer(512)
        r = ctypes.CDLL(PLUGIN).ommIntegratorGet(ctypes.c_void_p(int(self.this)), what, ctypes.byref(out), err, 512)
        if r: raise openmm.OpenMMException(err.value.decode() if r == 1 else 'not an openmm-opt integrator')
        return out.value
    def _set(self, what, value):
        import ctypes
        err = ctypes.create_string_buffer(512)
        r = ctypes.CDLL(PLUGIN).ommIntegratorSet(ctypes.c_void_p(int(self.this)), what, ctypes.c_double(value), err, 512)
        if r: raise openmm.OpenMMException(err.value.decode() if r == 1 else 'not an openmm-opt integrator')
    def getTemperature(self):
        import openmm.unit as u
        return self._get(0) * u.kelvin
    def setTemperature(self, temperature):
        import openmm.unit as u
        self._set(0, _value(temperature, u.kelvin))
    def getFriction(self):
        import openmm.unit as u
        return self._get(1) / u.picosecond
    def setFriction(self, friction):
        import openmm.unit as u
        self._set(1, _value(friction, u.picosecond**-1))
    def getRandomNumberSeed(self): return int(self._get(2))
    def setRandomNumberSeed(self, seed): self._set(2, int(seed))
    def __copy__(self): return _as_omm(openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(self)))
    def __deepcopy__(self, memo): return self.__copy__()

class _OmmNoseHoover(_OmmLangevinMiddle):
    """openmm-opt's NoseHooverIntegrator as Python sees it: getTemperature/setTemperature (the chain's target, taken up at the
    next step) and the seed, as openmm.NoseHooverIntegrator has them; no friction, which a Nose-Hoover chain has not"""
    def getFriction(self): raise AttributeError("a Nose-Hoover integrator has no friction")
    def setFriction(self, friction): raise AttributeError("a Nose-Hoover integrator has no friction")
    def __copy__(self):
        integ = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(self))
        object.__setattr__(integ, '__class__', _OmmNoseHoover); return integ

def _value(q, unit):
    return q.value_in_unit(unit) if hasattr(q, 'value_in_unit') else float(q)

def _as_omm(integ):
    """the deserialized integrator given LangevinMiddleIntegrator's methods (object.__setattr__: SWIG's proxies refuse
    new attributes through their own __setattr__)"""
    object.__setattr__(integ, '__class__', _OmmLangevinMiddle)
    return integ

def LangevinMiddleIntegrator(temperature, friction=None, step_size=None, graph_steps=50, seed=0, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True, *, frictionCoeff=None, stepSize=None, _verlet_kinetic=False):
    """openmm-opt's LangevinMiddle integrator: OpenMM's scheme, its update fused into one kernel a constraint cluster (waters,
    X-H stars: HBonds) and runs of graph_steps steps - forces included - replayed as one CUDA graph when no force in the
    system needs the host every step (another plugin's force does: then a step at a time). temperature K, friction 1/ps, step ps
    (plain floats or openmm.unit quantities). tune_list: the force's pair-list settings (skin, skin_h, overflow), when
    all three were left out, chosen by timing the run's first graphs (again on openmm_opt.tune_list(context), after an
    equilibration) - the steps are the run's own; the settings, and
    with them the forces' last digits, can differ from run to run (False: the force's table by size and step).
    constraint_kernel: how constraint components past a water or an X-H star (AllBonds, HAngles) are solved - 'auto': a
    component in one block where it fits its shared memory (faster), in kernels over the whole GPU where it does not (a
    chain past ~370 residues); 'block' or 'grid': that one for every component.
    barostat: the moves of a System's Monte Carlo barostat (OpenMM's isotropic, anisotropic, membrane or flexible one) -
    'device': made on the GPU inside the graphs (the same move and acceptance rule, its random numbers openmm-opt's own) where
    they can be: one openmm-opt force, no CustomExternalForce; 'openmm': OpenMM's barostat's own, each on a
    step taken directly.
    native_loop: openmm-opt's own loop inside the graphs - its state and its bonded terms, OpenMM's arrays read at a call's
    start and written at its end (the same scheme and noise; ~5% faster) - where the System is what openmm-opt runs: one openmm-opt
    force, HarmonicBond/HarmonicAngle/PeriodicTorsion/RBTorsion/CMAPTorsion forces, CustomBond/CustomAngle/CustomTorsion/CustomExternal
    forces, CustomCompoundBond/CustomCentroidBond forces, a CustomCVForce over these and a CustomNonbondedForce (each
    expression a kernel of the loop's), a CMMotionRemover or none, any constraints, virtual sites, no barostat or one whose moves are on the device, mixed or double precision; any other System is stepped on OpenMM's arrays (openmm_opt.native_loop(context) says
    which, and why). False: on OpenMM's arrays whatever the System."""
    import openmm.unit as u
    # (OpenMM's own keyword names too: LangevinMiddleIntegrator(temperature=, frictionCoeff=, stepSize=))
    if friction is None: friction = frictionCoeff
    if step_size is None: step_size = stepSize
    if friction is None or step_size is None: raise TypeError('LangevinMiddleIntegrator: temperature, friction and step size are needed')
    try: load()
    except RuntimeError as e:   # (never a broken script: OpenMM's own integrator, the same scheme, when the plugin is not there)
        import warnings
        warnings.warn(f'{e}; using openmm.LangevinMiddleIntegrator', RuntimeWarning, stacklevel=2)
        integ = openmm.LangevinMiddleIntegrator(temperature, friction, step_size)
        integ.setRandomNumberSeed(int(seed)); integ.setConstraintTolerance(constraint_tolerance)
        return integ
    v = lambda q, unit: float(q.value_in_unit(unit)) if hasattr(q, 'value_in_unit') else float(q)   # (float: NumPy 2's repr is np.float64(...))
    if constraint_kernel not in ('auto', 'block', 'grid'): raise ValueError(f"constraint_kernel={constraint_kernel!r}: 'auto', 'block' or 'grid'")
    if barostat not in ('device', 'openmm'): raise ValueError(f"barostat={barostat!r}: 'device' or 'openmm'")
    xml = (f'<?xml version="1.0" ?>\n<Integrator type="OmmLangevinMiddleIntegrator" version="1" stepSize="{v(step_size, u.picosecond)!r}" '
           f'constraintTolerance="{float(constraint_tolerance)!r}" temperature="{v(temperature, u.kelvin)!r}" friction="{v(friction, u.picosecond**-1)!r}" '
           f'randomSeed="{int(seed)}" graphSteps="{int(graph_steps)}" tuneList="{int(bool(tune_list))}" constraintKernel="{("auto", "block", "grid").index(constraint_kernel)}" deviceBarostat="{("openmm", "device").index(barostat)}" nativeLoop="{int(bool(native_loop))}" verletKinetic="{int(bool(_verlet_kinetic))}" integrationForceGroups="-1"/>')
    return _as_omm(openmm.XmlSerializer.deserialize(xml))
