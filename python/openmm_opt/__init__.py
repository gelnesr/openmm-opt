"""openmm-opt: faster OpenMM on CUDA GPUs, as a plugin for a stock OpenMM (pip or conda); on the OpenCL platform, a
faster PME reciprocal space (libOpenMMOptOpenCL, OpenMM 8.3 or later).

Once installed, it takes effect in every script that imports openmm (via openmm_opt_autoload and a .pth file): on the
CUDA platform, OpenMM's own NonbondedForce is computed by openmm-opt's kernels (prolate electrostatics and openmm-opt's
pair list) with no change to the script. Where openmm-opt does not handle a force (several GPUs, an accuracy beyond its
reach, another platform) OpenMM's own kernel computes it.

For the full speedup, use openmm-opt's integrator, which replays blocks of steps as CUDA graphs:

    import openmm_opt
    integrator = openmm_opt.LangevinMiddleIntegrator(300, 1.0, 0.004)   # in place of openmm.LangevinMiddleIntegrator

The engine and plugin are omm, from colabfold-cuda (Sergey Ovchinnikov, Beer-Ware); see README.md.
"""
import glob, itertools, os, re, sys
import openmm

def _lib():
    # The package's lib/, or for an editable install (this file in the source tree) the one in site-packages.
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib')
    for d in [here] + [os.path.join(p, 'openmm_opt', 'lib') for p in sys.path if p]:
        if glob.glob(os.path.join(d, 'libOpenMMOpt*')): return d
    return here

LIB = _lib()
PLUGIN = os.path.join(LIB, 'libOpenMMOpt.so')
_sources = itertools.count(1)

def load():
    """Load the plugin into OpenMM (once per process). openmm_opt_autoload already does this for installed packages."""
    if getattr(openmm, '_openmm_opt_loaded', False): return
    if not glob.glob(os.path.join(LIB, 'libOpenMMOpt*')): raise RuntimeError(f'openmm-opt: no plugin in {LIB} (reinstall: pip install openmm-opt)')
    openmm.Platform.loadPluginsFromDirectory(LIB)
    failures = [f for f in openmm.Platform.getPluginLoadFailures() if 'OpenMMOpt' in f]
    # (the OpenCL library alone failing, e.g. no OpenCL driver, is not fatal)
    if failures and (len(failures) >= len(glob.glob(os.path.join(LIB, 'libOpenMMOpt*')))
                     or any('OpenMMOptOpenCL' not in f for f in failures)): raise RuntimeError('openmm-opt: the plugin did not load: ' + '; '.join(failures))
    openmm._openmm_opt_loaded = True

def set_drop_in(on):
    """Choose whether Contexts created from now on compute OpenMM's own NonbondedForce with openmm-opt (True, the
    default) or with OpenMM's kernel (False, e.g. to compare with stock OpenMM in one process). openmm_opt.NonbondedForce
    always uses openmm-opt."""
    import ctypes
    load()
    ctypes.CDLL(PLUGIN).ommSetDropIn(ctypes.c_int(1 if on else 0))

def set_electrostatics(method):
    """Choose how Contexts created from now on compute a PME NonbondedForce: 'pme' uses OpenMM's PME exactly (the alpha,
    mesh and B-spline order OpenMM would choose), and 'prolate' uses openmm-opt's prolate split (faster; a different
    split of the same Ewald sum at the same tolerance). The OPENMM_OPT_ELECTROSTATICS environment variable sets the
    initial value at load."""
    import ctypes
    if method not in ('pme', 'prolate'): raise ValueError("electrostatics: 'pme' or 'prolate'")
    load()
    ctypes.CDLL(PLUGIN).ommSetElectrostatics(ctypes.c_int(1 if method == 'pme' else 0))

def get_electrostatics():
    """Return the current electrostatics method, 'pme' or 'prolate'."""
    import ctypes
    load()
    return 'pme' if ctypes.CDLL(PLUGIN).ommGetElectrostatics() else 'prolate'

def loaded():
    """Whether the plugin is loaded into this process's OpenMM."""
    return getattr(openmm, '_openmm_opt_loaded', False)

def NonbondedForce(force, skin=None, skin_h=None, overflow=None, window_points=None, split=None, window_shape=None):
    """Return an openmm-opt force that replaces `force` (an openmm.NonbondedForce). The plugin copies the parameters
    directly from the force object, avoiding XML serialization of every particle.
    skin, skin_h and overflow set the pair list by hand (when all are unset they are chosen automatically; see
    LangevinMiddleIntegrator's tune_list). window_points
    (P: 5 or 6, or 8 or 10 in double), split (the prolate split's shape c) and window_shape (c1) set the mesh by hand;
    these are expert settings and by default are chosen from the Ewald error tolerance."""
    load()
    if not isinstance(force, openmm.NonbondedForce): raise ValueError('not a NonbondedForce')
    if not hasattr(force, '_omm_source'): force._omm_source = next(_sources)   # identifies the source force for updateParametersInContext
    xml = (f'<?xml version="1.0" ?>\n<Force type="OmmNonbondedForce" version="1" ommFrom="{int(force.this)}" ommSource="{force._omm_source}"'
           f' ommSkin="{-1 if skin is None else skin}" ommSkinH="{-1 if skin_h is None else skin_h}"'
           f' ommOverflow="{-1 if overflow is None else int(overflow)}"'
           f' ommP="{-1 if window_points is None else int(window_points)}" ommC="{-1 if split is None else split}" ommC1="{-1 if window_shape is None else window_shape}"/>')
    return openmm.XmlSerializer.deserialize(xml)

def _need(obj, kind, what):
    """Check obj's type: the C side casts it blindly, so a wrong type would crash the process instead of raising."""
    if not isinstance(obj, kind): raise TypeError(f"{what}: an openmm.{kind.__name__} is needed, not {type(obj).__name__}")

def updateParametersInContext(force, context):
    """Copy changed parameters from `force` (the openmm.NonbondedForce an openmm-opt force in `context` was made from)
    into the Context, like NonbondedForce.updateParametersInContext. Particle and exception parameters and offset
    scales may change. Unlike OpenMM's version, exceptions may also be added, removed or moved to other particles."""
    import ctypes
    _need(force, openmm.NonbondedForce, 'updateParametersInContext'); _need(context, openmm.Context, 'updateParametersInContext')
    load()
    lib = ctypes.CDLL(PLUGIN)
    err = ctypes.create_string_buffer(1024)
    if lib.ommUpdateParametersInContext(ctypes.c_void_p(int(force.this)), ctypes.c_void_p(int(context.this)), err, len(err), getattr(force, '_omm_source', 0)):
        raise openmm.OpenMMException(err.value.decode())

def barostat_state(context):
    """State of the device barostat in `context`'s openmm-opt integrator (barostat='device'), or None when OpenMM's
    barostat makes the moves. Returns a dict with:
      tried, accepted, tight: move counts (tight = skipped because the trial exceeded the pair list's skin)
      volume_scale: the largest trial volume change per axis, nm^3 (isotropic: the first; flexible: the largest change
        of a box element, nm)
      last_*: the last move: accepted, tight, axis, scale (three length scales), dV, dA, e_old and e_new (engine energies
        before and at the trial), box_old and box_trial
      e_volume: the energy's volume term times the volume
      box: the current box
    Boxes are six numbers: the diagonal, then b_x, c_x, c_y."""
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
    """Re-time the pair-list settings in the next graphs of `context`'s openmm-opt integrator (tune_list times them only
    in a run's first graphs). Call it after equilibration: atoms in a system still warming or cooling move at a
    different pace, so settings timed then may not be the best later."""
    import ctypes
    _need(context, openmm.Context, 'tune_list')
    load()
    lib = ctypes.CDLL(PLUGIN)
    err = ctypes.create_string_buffer(1024)
    r = lib.ommTuneList(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    if r: raise openmm.OpenMMException("tune_list: the context's integrator is not openmm-opt's")

def list_tuned(context):
    """False while `context`'s openmm-opt integrator is still timing pair-list settings (tune_list); True once they are
    chosen, or if they are not being timed. Benchmarks should wait for True."""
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
    """Whether `context`'s openmm-opt integrator runs openmm-opt's native loop inside its graphs (see
    LangevinMiddleIntegrator's native_loop): (True, '') once such a graph has run, otherwise (False, reason)."""
    import ctypes
    _need(context, openmm.Context, 'native_loop')
    load()
    lib = ctypes.CDLL(PLUGIN)
    err = ctypes.create_string_buffer(1024)
    r = lib.ommNativeLoop(ctypes.c_void_p(int(context.this)), err, len(err))
    if r == 1: raise openmm.OpenMMException(err.value.decode())
    return (r == 0, err.value.decode())

def NoseHooverIntegrator(temperature, collision_frequency, step_size, chain_length=3, num_mts=3, num_yoshida_suzuki=7, graph_steps=50, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True):
    """OpenMM's NoseHooverIntegrator (one chain over all atoms, same leapfrog-middle scheme and chain arithmetic) run by
    openmm-opt's step kernel and graphs. temperature in K, collision_frequency in 1/ps, step_size in ps. Single precision
    is not supported (use openmm.NoseHooverIntegrator). The chain state is saved in checkpoints but not in a State.
    Other arguments are as for LangevinMiddleIntegrator."""
    if constraint_kernel not in ('auto', 'block', 'grid'): raise ValueError(f"constraint_kernel={constraint_kernel!r}: 'auto', 'block' or 'grid'")
    if barostat not in ('device', 'openmm'): raise ValueError(f"barostat={barostat!r}: 'device' or 'openmm'")
    import openmm.unit as u
    v = lambda q, unit: float(q.value_in_unit(unit)) if hasattr(q, 'value_in_unit') else float(q)   # float() because NumPy 2's repr is np.float64(...)
    load()
    xml = (f'<?xml version="1.0" ?>\n<Integrator type="OmmLangevinMiddleIntegrator" version="1" stepSize="{v(step_size, u.picosecond)!r}" '
           f'constraintTolerance="{float(constraint_tolerance)!r}" temperature="{v(temperature, u.kelvin)!r}" friction="0.0" randomSeed="0" graphSteps="{int(graph_steps)}" '
           f'tuneList="{int(bool(tune_list))}" constraintKernel="{("auto", "block", "grid").index(constraint_kernel)}" deviceBarostat="{("openmm", "device").index(barostat)}" nhChain="{int(chain_length)}" nhMTS="{int(num_mts)}" nhYS="{int(num_yoshida_suzuki)}" nativeLoop="{int(bool(native_loop))}" '
           f'nhFrequency="{v(collision_frequency, u.picosecond**-1)!r}" integrationForceGroups="-1"/>')
    integ = openmm.XmlSerializer.deserialize(xml)
    object.__setattr__(integ, '__class__', _OmmNoseHoover)
    return integ

def VerletIntegrator(step_size, graph_steps=50, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True):
    """OpenMM's VerletIntegrator (leapfrog, no thermostat) run by openmm-opt's step kernel and graphs. It is openmm-opt's
    LangevinMiddleIntegrator at zero friction, which is the same scheme. The reported kinetic energy matches OpenMM's
    VerletIntegrator: the half-step velocities are advanced half a step first, so it sums with the potential energy to
    the conserved total."""
    return LangevinMiddleIntegrator(0, 0, step_size, graph_steps=graph_steps, constraint_tolerance=constraint_tolerance, tune_list=tune_list, constraint_kernel=constraint_kernel, barostat=barostat, native_loop=native_loop, _verlet_kinetic=True)

class _OmmLangevinMiddle(openmm.Integrator):
    """Python class of openmm-opt's LangevinMiddle integrator: an openmm.Integrator with openmm.LangevinMiddleIntegrator's
    methods, so scripts written for OpenMM's run unchanged. getTemperature/getFriction return unit quantities; the
    setters take a quantity or a plain number (K, 1/ps). Changes take effect at the next step."""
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
    """Python class of openmm-opt's NoseHooverIntegrator: getTemperature/setTemperature (the chain's target, applied at
    the next step) and the random seed, as in openmm.NoseHooverIntegrator. There is no friction."""
    def getFriction(self): raise AttributeError("a Nose-Hoover integrator has no friction")
    def setFriction(self, friction): raise AttributeError("a Nose-Hoover integrator has no friction")
    def __copy__(self):
        integ = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(self))
        object.__setattr__(integ, '__class__', _OmmNoseHoover); return integ

def _value(q, unit):
    return q.value_in_unit(unit) if hasattr(q, 'value_in_unit') else float(q)

def _as_omm(integ):
    """Give a deserialized integrator LangevinMiddleIntegrator's methods. object.__setattr__ is needed because SWIG
    proxies reject new attributes through their own __setattr__."""
    object.__setattr__(integ, '__class__', _OmmLangevinMiddle)
    return integ

def LangevinMiddleIntegrator(temperature, friction=None, step_size=None, graph_steps=50, seed=0, constraint_tolerance=1e-5, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True, *, frictionCoeff=None, stepSize=None, _verlet_kinetic=False):
    """openmm-opt's LangevinMiddle integrator: OpenMM's scheme, with the update fused into one kernel per constraint
    cluster (waters, X-H stars) and blocks of graph_steps steps, forces included, replayed as one CUDA graph. If a force
    needs the host every step (e.g. another plugin's), it steps one at a time instead. temperature in K, friction in
    1/ps, step_size in ps (plain floats or openmm.unit quantities); OpenMM's keyword names frictionCoeff and stepSize
    are accepted too. If the plugin cannot load, this warns and returns openmm.LangevinMiddleIntegrator.

    tune_list: if the force's pair-list settings (skin, skin_h, overflow) were all left unset, choose them by timing
    the run's first graphs (again after openmm_opt.tune_list(context)). The chosen settings, and so the forces' last
    digits, can differ between runs. False uses a fixed table by system size and step.

    constraint_kernel: how constraint components larger than a water or X-H star (AllBonds, HAngles) are solved.
    'auto' solves a component in one thread block when it fits in shared memory (faster) and otherwise with kernels over
    the whole GPU (chains longer than about 370 residues); 'block' or 'grid' forces one method.

    barostat: who makes a Monte Carlo barostat's moves (isotropic, anisotropic, membrane or flexible). 'device' makes
    them on the GPU inside the graphs, with the same move and acceptance rule but openmm-opt's own random numbers, when
    the System has one openmm-opt force and no CustomExternalForce. 'openmm' uses OpenMM's barostat on a direct step.

    native_loop: run openmm-opt's own loop inside the graphs (its own state and bonded terms; OpenMM's arrays are read
    at the start of each step() call and written at its end). The scheme and noise are the same. It applies when the
    System contains only: one openmm-opt force; HarmonicBond, HarmonicAngle, PeriodicTorsion, RBTorsion, CMAPTorsion;
    CustomBond, CustomAngle, CustomTorsion, CustomExternal, CustomCompoundBond, CustomCentroidBond, a CustomCVForce
    over these, and a CustomNonbondedForce (each expression compiled to a kernel); optionally a CMMotionRemover; any
    constraints and virtual sites; no barostat or a device barostat; mixed or double precision. Other Systems step on
    OpenMM's arrays, and openmm_opt.native_loop(context) reports why. False always steps on OpenMM's arrays."""
    import openmm.unit as u
    # Accept OpenMM's keyword names too: LangevinMiddleIntegrator(temperature=, frictionCoeff=, stepSize=).
    if friction is None: friction = frictionCoeff
    if step_size is None: step_size = stepSize
    if friction is None or step_size is None: raise TypeError('LangevinMiddleIntegrator: temperature, friction and step size are needed')
    try: load()
    except RuntimeError as e:   # without the plugin, fall back to OpenMM's integrator (same scheme)
        import warnings
        warnings.warn(f'{e}; using openmm.LangevinMiddleIntegrator', RuntimeWarning, stacklevel=2)
        integ = openmm.LangevinMiddleIntegrator(temperature, friction, step_size)
        integ.setRandomNumberSeed(int(seed)); integ.setConstraintTolerance(constraint_tolerance)
        return integ
    v = lambda q, unit: float(q.value_in_unit(unit)) if hasattr(q, 'value_in_unit') else float(q)   # float() because NumPy 2's repr is np.float64(...)
    if constraint_kernel not in ('auto', 'block', 'grid'): raise ValueError(f"constraint_kernel={constraint_kernel!r}: 'auto', 'block' or 'grid'")
    if barostat not in ('device', 'openmm'): raise ValueError(f"barostat={barostat!r}: 'device' or 'openmm'")
    xml = (f'<?xml version="1.0" ?>\n<Integrator type="OmmLangevinMiddleIntegrator" version="1" stepSize="{v(step_size, u.picosecond)!r}" '
           f'constraintTolerance="{float(constraint_tolerance)!r}" temperature="{v(temperature, u.kelvin)!r}" friction="{v(friction, u.picosecond**-1)!r}" '
           f'randomSeed="{int(seed)}" graphSteps="{int(graph_steps)}" tuneList="{int(bool(tune_list))}" constraintKernel="{("auto", "block", "grid").index(constraint_kernel)}" deviceBarostat="{("openmm", "device").index(barostat)}" nativeLoop="{int(bool(native_loop))}" verletKinetic="{int(bool(_verlet_kinetic))}" integrationForceGroups="-1"/>')
    return _as_omm(openmm.XmlSerializer.deserialize(xml))
