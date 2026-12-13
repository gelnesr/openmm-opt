"""openmm-opt's loader, run at Python's start by openmm_opt.pth: when a script imports openmm, the openmm-opt plugin
is loaded into it right after, so OpenMM's own forces are computed by openmm-opt's kernels with no change to the
script. It imports nothing itself until openmm is imported. OPENMM_OPT_DISABLE=1 leaves OpenMM untouched (to compare
against stock OpenMM in the same environment)."""
import os
import sys


def _plugin_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openmm_opt', 'lib')


def _load(module):
    """the plugin into the openmm module just run (never breaks `import openmm`)"""
    try:
        if getattr(module, '_openmm_opt_loaded', False):
            return
        if not os.path.exists(os.path.join(_plugin_dir(), 'libOpenMMOpt.so')):
            sys.stderr.write('openmm-opt: plugin library missing (reinstall openmm-opt), OpenMM runs as stock\n')
            return
        module.Platform.loadPluginsFromDirectory(_plugin_dir())
        failures = [f for f in module.Platform.getPluginLoadFailures() if 'OpenMMOpt' in f]
        if failures:
            sys.stderr.write('openmm-opt: plugin not loaded, OpenMM runs as stock: ' + '; '.join(failures) + '\n')
        else:
            module._openmm_opt_loaded = True
    except Exception as e:
        sys.stderr.write(f'openmm-opt: plugin not loaded, OpenMM runs as stock: {e}\n')


class _Finder:
    """a meta path finder that waits for 'openmm', lets the other finders find it, and loads the plugin once its
    module has run"""

    def find_spec(self, name, path=None, target=None):
        if name != 'openmm':
            return None
        import importlib.machinery
        # (kept until openmm's module runs: importlib.util.find_spec('openmm') - a check for an optional package - asks
        # without importing, and the import after it must still find the plugin's hook)
        # (the finders after this one, in order - an environment's own, an editable install's - then the path's)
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
                sys.meta_path.remove(self)   # (once: never in the way of anything else)
            except ValueError:
                pass
            run(module)
            _load(module)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get('OPENMM_OPT_DISABLE', '').lower() not in ('1', 'true', 'yes'):
    if 'openmm' in sys.modules:   # (imported already - by an earlier .pth: loaded now)
        _load(sys.modules['openmm'])
    else:
        sys.meta_path.insert(0, _Finder())
