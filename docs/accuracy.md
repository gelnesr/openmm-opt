# What changes in the results

[← back to the README](../README.md)

In short: forces match OpenMM's PME to within the Ewald error tolerance you set, the same contract OpenMM's PME has,
but results are not bitwise identical to stock OpenMM. If you need OpenMM's own PME sum, one setting gives it to you.

## Electrostatics are prolate by default, not PME

openmm-opt computes OpenMM's `NonbondedForce` with prolate electrostatics: Ewald summation with prolate spheroidal
windows (arXiv:2505.09727) in place of PME.

- Forces match OpenMM's PME to within the Ewald error tolerance you set.
- Results are not bitwise identical to stock OpenMM.
- Energies follow OpenMM's convention for a system with a net charge: like OpenMM's PME, the reported energy leaves
  out the neutralising background term at the Ewald parameter OpenMM would use. So it matches stock at the same
  settings, and, as in stock, it shifts with the tolerance (e.g. ~6 kJ/mol between 5e-4 and 1e-6 for a protein with a
  net charge of -11). Forces are unaffected.

## PME, if you need OpenMM's own sum

`openmm_opt.set_electrostatics('pme')` before making the Context (or `OPENMM_OPT_ELECTROSTATICS=pme` in the
environment) computes OpenMM's PME instead of the prolate split: the alpha and mesh OpenMM's CUDA platform would
choose (or those you set with `setPMEParameters`), its order-5 B-spline window and influence function, and its single
cutoff.

- Forces then agree with stock at the same settings to rounding, not to the tolerance. In double precision
  openmm-opt's Coulomb forces are 2.7e-9 to 4.1e-9 relative RMS from OpenMM's Reference platform on DHFR to STMV,
  against stock CUDA's 2.5e-8 to 1.2e-7.
- It costs speed: on an A100 with OpenMM 8.2, 1.4–2.4× stock instead of 2.4–3.3×, because the whole Coulomb sum runs
  in the pair kernel to your cutoff.
- It does not combine with LJPME.

`openmm_opt.set_electrostatics('prolate')` switches back; `get_electrostatics()` says which is on.

## Smooth at the cutoff

The split between the pair kernel and the mesh is built so that both a pair's energy and its force go continuously to
zero at the cutoff. The force's jump there is ~1e-8 of qq/rc²; OpenMM's PME at its default tolerance jumps by 3.2e-3
in force and 2.0e-4 in energy. This helps energy conservation in long runs, and costs ~4% in force error (still under
the tolerance).

## Coulomb's real space is shorter than your cutoff

At a cutoff of 0.9 nm or more and the default tolerance, electrostatics are split at 0.7 nm between the pair kernel
and a finer mesh. Lennard-Jones still runs to your cutoff. The Coulomb sum is the same; only where it is split
changes.

This is both faster and more accurate than splitting at the cutoff. On an A100, the relative RMS force error is:

| system | split at 0.7 nm | split at the cutoff | stock PME at 5e-4 |
|---|---|---|---|
| DHFR | 2.75e-4 | 3.35e-4 | 5.71e-4 |
| ApoA1 | 2.22e-4 | 2.78e-4 | 4.93e-4 |

It is off for LJPME, double precision and reaction field.

## Pair-list timing

openmm-opt's integrator tunes its pair-list settings by timing the first graphs of a run (with or without a
barostat), so the last digits of the forces can differ from run to run. For repeatable runs pass
`openmm_opt.LangevinMiddleIntegrator(..., tune_list=False)`. In the step-hook build, the CUDA platform's
`DeterministicForces` property turns the tuning off.
