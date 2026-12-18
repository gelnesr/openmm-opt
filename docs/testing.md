# Tests

[← back to the README](../README.md)

The tests need a CUDA GPU and the installed plugin (they import `openmm_opt`, as your scripts would).

| test | what it checks |
|---|---|
| `test_dropin.py` | the same production-style script run three ways in one process: stock OpenMM, the drop-in, and `from openmm_opt import LangevinMiddleIntegrator` (details below) |
| `test_parity.py` | forces and energies against stock OpenMM, across cutoff methods, switching, offsets, parameter updates, triclinic boxes, LJPME, double precision and large systems |
| `test_integrator.py` | the integrators (Langevin, Verlet, Nose-Hoover) inside OpenMM, and what a script does between `step()` calls: positions, checkpoints, seeds, constraints, barostat moves, implicit solvent and other forces |
| `test_npt.py` | the box volume over a run under OpenMM's Monte Carlo barostats, against stock |
| `test_plugin.py` | forces and energy against stock at the starting positions, then a short run's speed |

```bash
python -u tests/test_dropin.py          # NPT; --nvt for no barostat
python -u tests/test_parity.py
python -u tests/test_integrator.py
```

`test_dropin.py`'s script loads its System from XML, runs an `app.Simulation` with unit arguments, and writes a
StateDataReporter CSV and a DCD every 100 ps. It checks forces against stock, temperature and volume, and
`setTemperature` mid-run, and prints ns/day for each arm.

Several of the tests started as omm's tests.

The CPU library has its own checks: see [cpu.md](cpu.md#checks). The speed scripts are listed in
[benchmarks.md](benchmarks.md#other-benchmark-scripts).
