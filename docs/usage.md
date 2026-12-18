# Using openmm-opt

[← back to the README](../README.md)

There are two ways to use it: as a drop-in, with no script changes, and with its integrator, for the full speed.

## Drop-in (no script changes)

Once it's installed, any script that does `import openmm` loads the plugin. On the CUDA platform, every
`NonbondedForce` is then computed by the plugin's engine.

Where the plugin can't take a force, OpenMM's own kernel computes it and a line on stderr says why. That happens with
several GPUs, or when the accuracy asked for is past its reach (an Ewald tolerance under 1e-7). The same goes for a
GPU the build has no code for: OpenMM's own kernels then run the whole context.

## Full speed (one line)

Step with openmm-opt's integrator, which keeps whole runs of steps on the GPU. Change one import:

```python
from openmm_opt import LangevinMiddleIntegrator   # in place of: from openmm import LangevinMiddleIntegrator
integrator = LangevinMiddleIntegrator(300 * kelvin, 1 / picosecond, 4 * femtoseconds)
```

It takes the same arguments as OpenMM's (with or without units, OpenMM's keyword names too) and has the same methods:
- `getTemperature`/`setTemperature` (a heating ramp works);
- `getFriction`/`setFriction`;
- `getRandomNumberSeed`/`setRandomNumberSeed`;
- everything `openmm.Integrator` has.

It takes OpenMM's force fields, constraints (HBonds, AllBonds, HAngles), `CMMotionRemover` and Monte Carlo
barostats. `openmm_opt.VerletIntegrator` and `openmm_opt.NoseHooverIntegrator` work the same way.

It never breaks a script:
- on a platform other than CUDA, or a System its integrator can't take, OpenMM's own LangevinMiddle kernel steps the
  context (one line on stderr says why);
- if the plugin isn't installed or doesn't load, you get `openmm.LangevinMiddleIntegrator`, with a warning.

## Checking that it's active

```python
import openmm, openmm_opt
print(openmm_opt.loaded())
```

`OPENMM_OPT_DISABLE=1` leaves OpenMM stock in that process, for comparisons in the same environment.

## Options

| what | how |
|---|---|
| OpenMM's PME instead of the prolate split | `openmm_opt.set_electrostatics('pme')` before making the Context, or `OPENMM_OPT_ELECTROSTATICS=pme` ([details](accuracy.md#pme-if-you-need-openmms-own-sum)) |
| back to the prolate split | `openmm_opt.set_electrostatics('prolate')`; `get_electrostatics()` says which is on |
| repeatable runs (no pair-list timing) | `openmm_opt.LangevinMiddleIntegrator(..., tune_list=False)` |
| stock OpenMM in this process | `OPENMM_OPT_DISABLE=1` |

## A known limit

An integrator that comes back from OpenMM rather than from your own variable (`context.getIntegrator()`,
`XmlSerializer.clone()` or `deserialize()`) is OpenMM's base class, not openmm-opt's Python wrapper. It still steps
with openmm-opt, but the wrapper's own methods and unit handling are not on it. Keep a reference to the integrator you
made.

## The step hook (optional)

A plugin can't change how `openmm.LangevinMiddleIntegrator.step()` loops, so drop-in mode gets openmm-opt's force but
takes steps one at a time. `patches/openmm-step-hook.patch` (against OpenMM 8.6.1, API only) adds the hook that lets a
plugin take many steps at once. Build OpenMM with it, and openmm-opt detects it at build time: then the standard
`LangevinMiddleIntegrator` runs openmm-opt's graphs too, with no script changes. The plan is to propose the hook
upstream.

The patch adds virtual methods to two of OpenMM's kernel classes, which changes their binary layout. Every plugin
loaded into a patched OpenMM must be built against the patched headers, openmm-opt included. A plugin built against
stock OpenMM can crash in a patched one.
