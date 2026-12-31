"""openmm-opt's loader, run at Python startup by openmm_opt.pth. When a script imports openmm, the openmm-opt plugin is
loaded right after, so OpenMM's own forces use openmm-opt's kernels with no change to the script. The package holds
libOpenMMOpt (CUDA platform), libOpenMMOptOpenCL (OpenCL platform), or both, as the install could build. Nothing is imported
until openmm is. OPENMM_OPT_DISABLE=1 leaves OpenMM untouched (to compare with stock OpenMM in the same environment)."""
import glob
import os
import sys


def _plugin_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openmm_opt', 'lib')


def _load(module):
    """Load the plugin into the openmm module just imported. Failures are reported, never raised, so `import openmm`
    always works."""
    try:
        if getattr(module, '_openmm_opt_loaded', False):
            return
        if not glob.glob(os.path.join(_plugin_dir(), 'libOpenMMOpt*')):
            sys.stderr.write('openmm-opt: plugin library missing (reinstall openmm-opt), OpenMM runs as stock\n')
            return
        module.Platform.loadPluginsFromDirectory(_plugin_dir())
        # the OpenCL library alone failing (no OpenCL driver) is not fatal
        libs = glob.glob(os.path.join(_plugin_dir(), 'libOpenMMOpt*'))
        failures = [f for f in module.Platform.getPluginLoadFailures() if 'OpenMMOpt' in f]
        if failures and (len(failures) >= len(libs) or any('OpenMMOptOpenCL' not in f for f in failures)):
            sys.stderr.write('openmm-opt: plugin not loaded, OpenMM runs as stock: ' + '; '.join(failures) + '\n')
        else:
            module._openmm_opt_loaded = True
    except Exception as e:
        sys.stderr.write(f'openmm-opt: plugin not loaded, OpenMM runs as stock: {e}\n')


class _Finder:
    """Meta path finder that waits for 'openmm', lets the other finders locate it, and loads the plugin after the module
    has executed."""

    def find_spec(self, name, path=None, target=None):
        if name != 'openmm':
            return None
        import importlib.machinery
        # Stay installed until openmm actually executes: importlib.util.find_spec('openmm') finds a spec without
        # importing, and the later real import must still get the hook. Ask the other finders in order, then the path.
        spec = None
        for f in list(sys.meta_path):
            if f is self or not hasattr(f, 'find_spec'):
                continue
            try:
                spec = f.find_spec(name, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None:
            spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, 'exec_module'):
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            try:
                sys.meta_path.remove(self)   # only needed once
            except ValueError:
                pass
            run(module)
            _load(module)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get('OPENMM_OPT_DISABLE', '').lower() not in ('1', 'true', 'yes'):
    if 'openmm' in sys.modules:   # already imported (e.g. by an earlier .pth): load now
        _load(sys.modules['openmm'])
    else:
        sys.meta_path.insert(0, _Finder())
